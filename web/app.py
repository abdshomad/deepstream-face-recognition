import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from web.analytics import SightingsAnalyticsDB
from web.candidates import UnknownCandidateClusterer
from web.engine import FaceRecognitionEngine
from web.recognizers import RECOGNIZERS
from web.stream import (
    LiveStreamManager,
    MultiStreamManager,
    is_youtube_playlist_url,
    is_youtube_url,
    resolve_youtube_source,
    resolve_youtube_url,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

APP_NAME = os.getenv("APP_NAME", "deepstream-face-recognition")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "4060"))
DOCKER_IMAGE = os.getenv(
    "DOCKER_IMAGE", "hiennguyen9874/deepstream-face-recognition:deepstream-6.0.1"
)
CONTAINER_NAME = os.getenv("CONTAINER_NAME", "deepstream-face-rec-worker")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.40"))

START_TIME = time.time()

UPLOAD_ENROLL_DIR = PROJECT_ROOT / "outputs" / "uploads" / "enroll"
UPLOAD_RECOGNIZE_DIR = PROJECT_ROOT / "outputs" / "uploads" / "recognize"
RECOGNIZED_DIR = PROJECT_ROOT / "outputs" / "recognized"
VIDEOS_IN_DIR = PROJECT_ROOT / "samples" / "videos"
VIDEOS_OUT_DIR = PROJECT_ROOT / "outputs" / "videos"

for d in [
    UPLOAD_ENROLL_DIR,
    UPLOAD_RECOGNIZE_DIR,
    RECOGNIZED_DIR,
    VIDEOS_IN_DIR,
    VIDEOS_OUT_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)

engine = FaceRecognitionEngine(PROJECT_ROOT)
if not engine.legacy_candidates_copied:
    UnknownCandidateClusterer.copy_legacy_once(PROJECT_ROOT)
    engine.mark_legacy_candidates_copied()
candidate_clusterer = UnknownCandidateClusterer(
    PROJECT_ROOT,
    cluster_threshold=0.45,
    model_id=engine.recognizer_id,
)


def _active_threshold(value: Optional[float]) -> float:
    if value is None:
        return float(engine.threshold)
    return max(0.0, min(1.0, float(value)))


def _candidate_flags() -> dict:
    return {
        model_id: 1 if candidate_clusterer.files_ready(model_id) else 0
        for model_id in RECOGNIZERS
    }


def _apply_threshold_to_streams(saved: float):
    for slot in multi_stream_mgr.slots:
        slot.update_config(threshold=saved)
    with multi_stream_mgr.lock:
        multi_stream_mgr._cycle_config["threshold"] = saved


def _run_recognizer_switch(model_id: str):
    try:
        already = (
            model_id == engine.recognizer_id
            and engine.gallery_file_ready(model_id)
            and candidate_clusterer.files_ready(model_id)
        )
        if already:
            engine._set_switch(phase="Already active")
            return
        engine.pause_inference()
        try:
            prepared = engine.prepare_recognizer(model_id)
            skipped = list(prepared.get("skipped") or [])
            if not candidate_clusterer.files_ready(model_id):

                def _sample_progress(done: int, total: int):
                    engine._set_switch(
                        samples_done=done,
                        samples_total=total,
                        phase=f"Re-embedding candidate samples {done}/{total}",
                    )

                dropped = candidate_clusterer.rebuild_files(
                    model_id,
                    lambda image: engine.embed_largest_face(
                        prepared["session"], prepared["input_name"], image, model_id=model_id
                    ),
                    _sample_progress,
                )
                skipped.extend(dropped)
                engine._set_switch(skipped=skipped)
            with engine.lock:
                engine.commit_recognizer(prepared)
            candidate_clusterer.activate(model_id)
            multi_stream_mgr.on_recognizer_switched(engine.threshold)
        finally:
            engine.resume_inference()
    except Exception as exc:
        engine._set_switch(error=str(exc), phase="Switch failed")
    finally:
        engine.finish_switch()


analytics_db = SightingsAnalyticsDB(PROJECT_ROOT)
multi_stream_mgr = MultiStreamManager(
    engine,
    PROJECT_ROOT,
    candidate_clusterer=candidate_clusterer,
    analytics_db=analytics_db,
)
stream_mgr = multi_stream_mgr.slots[0]
multi_stream_mgr.schedule_gallery_claim()

app = FastAPI(title="DeepStream Face Recognition Service", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(PROJECT_ROOT / "outputs")), name="outputs")
app.mount("/docs-img", StaticFiles(directory=str(PROJECT_ROOT / "docs")), name="docs-img")

JOBS = {}
JOBS_LOCK = threading.Lock()


def is_container_running() -> bool:
    try:
        res = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER_NAME],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return res.returncode == 0 and res.stdout.strip() == "true"
    except Exception:
        return False


@app.get("/")
async def serve_index():
    return FileResponse(PROJECT_ROOT / "web" / "static" / "index.html")


@app.get("/api/health")
async def health():
    eng_ready = engine.is_ready()
    det_label = "SCRFD-10G" if engine.active_detector == "scrfd_10g" else "YOLOv7-Face"
    return {
        "status": "ok",
        "app_name": APP_NAME,
        "port": PORT,
        "pid": os.getpid(),
        "uptime_sec": round(time.time() - START_TIME, 1),
        "container_name": CONTAINER_NAME,
        "container_running": is_container_running(),
        "docker_image": DOCKER_IMAGE,
        "inference_backend": (
            f"ONNXRuntime {engine.active_provider} ({det_label} + {engine.recognizer_label})"
        ),
        "detector": engine.active_detector,
        "recognizer": engine.recognizer_id,
        "active_provider": engine.active_provider,
        "flip_tta": engine.flip_tta,
        "match_margin": engine.match_margin,
        "asnorm_enabled": engine.asnorm_enabled,
        "engines": {
            "primary_engine": engine.det_sess is not None,
            "secondary_engine": engine.rec_sess is not None,
            "deepstream_binary": eng_ready,
        },
        "ready": eng_ready,
        "enrolled_vectors": len(engine.labels),
        "enrolled_people": len(set(engine.labels)),
    }


@app.get("/api/recognizer")
async def get_recognizer():
    return engine.recognizer_status(_candidate_flags())


@app.post("/api/recognizer/select")
async def select_recognizer(payload: dict = Body(...)):
    model_id = str(payload.get("model_id") or "").strip()
    try:
        engine.begin_switch(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    threading.Thread(target=_run_recognizer_switch, args=(model_id,), daemon=True).start()
    return {"status": "started", "model_id": model_id}


@app.patch("/api/recognizer/threshold")
async def set_recognizer_threshold(payload: dict = Body(...)):
    try:
        value = float(payload.get("threshold"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="threshold is required")
    saved = engine.set_threshold(value)
    _apply_threshold_to_streams(saved)
    return {"threshold": saved, "model_id": engine.recognizer_id, "label": engine.recognizer_label}


@app.get("/api/poi-libraries")
async def list_poi_libraries():
    return {"libraries": engine.list_poi_libraries()}


@app.post("/api/poi-libraries")
async def create_poi_library(payload: dict = Body(...)):
    try:
        lib = engine.create_poi_library(
            name=str(payload.get("name") or ""),
            is_poi=bool(payload.get("is_poi", True)),
            priority=int(payload.get("priority", 1)),
            members=payload.get("members") or [],
            notes=str(payload.get("notes") or ""),
        )
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "created", "library": lib}


@app.put("/api/poi-libraries/{lib_id}")
async def update_poi_library(lib_id: str, payload: dict = Body(...)):
    try:
        lib = engine.update_poi_library(
            lib_id=lib_id,
            name=payload.get("name"),
            is_poi=payload.get("is_poi"),
            priority=payload.get("priority"),
            members=payload.get("members"),
            notes=payload.get("notes"),
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "updated", "library": lib}


@app.delete("/api/poi-libraries/{lib_id}")
async def delete_poi_library(lib_id: str):
    try:
        res = engine.delete_poi_library(lib_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"status": "deleted", **res}


@app.put("/api/faces/{name}/poi-libraries")
async def set_person_poi_libraries(name: str, payload: dict = Body(...)):
    lib_ids = payload.get("library_ids") or []
    if not isinstance(lib_ids, list):
        raise HTTPException(status_code=400, detail="library_ids must be a list")
    poi = engine.set_person_poi_libraries(name, lib_ids)
    return {"status": "updated", "name": name, "poi": poi}


@app.get("/api/faces")
async def list_faces():
    people = engine.get_people_details()
    return {
        "total_vectors": len(engine.labels),
        "total_people": len(people),
        "people": people,
    }


@app.post("/api/faces/enroll")
async def enroll_faces(
    name: str = Form(...),
    id_number: str = Form(""),
    department: str = Form(""),
    library_group: str = Form(""),
    notes: str = Form(""),
    files: List[UploadFile] = File(...),
):
    clean_name = re.sub(r"[^a-zA-Z0-9_\- ]+", "", name).strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Invalid person name")
    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required")

    saved_paths: List[Path] = []
    for f in files:
        ext = Path(f.filename or "face.jpg").suffix or ".jpg"
        fname = f"{clean_name.replace(' ', '_')}_{uuid.uuid4().hex[:8]}{ext}"
        dest = UPLOAD_ENROLL_DIR / fname
        dest.write_bytes(await f.read())
        saved_paths.append(dest)

    lg = library_group.strip() or multi_stream_mgr.get_active_preset_name()
    try:
        res = engine.enroll_images(
            clean_name,
            saved_paths,
            id_number=id_number,
            department=department,
            library_group=lg,
            notes=notes,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    multi_stream_mgr.on_face_enrolled()
    multi_stream_mgr.schedule_gallery_claim()
    return {
        "status": "enrolled",
        "name": clean_name,
        "files_added": res["added"],
        "skipped": res["skipped"],
        "total_vectors": res["total_vectors"],
        "log": f"Enrolled {res['added']} face vector(s) for '{clean_name}'. Total vectors: {res['total_vectors']}.",
    }


@app.put("/api/faces/{name}")
async def update_face(
    name: str,
    new_name: Optional[str] = Form(None),
    id_number: Optional[str] = Form(None),
    department: Optional[str] = Form(None),
    library_group: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
):
    clean_new_name = None
    if new_name is not None:
        clean_new_name = re.sub(r"[^a-zA-Z0-9_\- ]+", "", new_name).strip()
        if not clean_new_name or clean_new_name.lower() == "unknown":
            raise HTTPException(status_code=400, detail="Invalid person name")
    try:
        meta = engine.update_person_details(
            name=name,
            new_name=clean_new_name,
            id_number=id_number,
            department=department,
            library_group=library_group,
            notes=notes,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    renamed = bool(clean_new_name and clean_new_name != name)
    if renamed:
        multi_stream_mgr.on_person_renamed(name, clean_new_name)
        analytics_db.rename_person(name, clean_new_name)
    return {"status": "updated", "renamed": renamed, "old_name": name, "person": meta}


@app.delete("/api/faces/{name}")
async def delete_face(name: str):
    try:
        res = engine.delete_person(name)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    multi_stream_mgr.on_faces_changed()
    analytics_db.delete_person(name)
    multi_stream_mgr.schedule_gallery_claim()
    return res


@app.post("/api/faces/{name}/samples/remove")
async def remove_face_samples(name: str, payload: dict = Body(...)):
    indices = payload.get("indices", [])
    if not isinstance(indices, list) or not indices:
        raise HTTPException(status_code=400, detail="Provide a non-empty list of sample indices")
    try:
        res = engine.remove_person_samples(name, indices)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    multi_stream_mgr.on_faces_changed()
    multi_stream_mgr.schedule_gallery_claim()
    return res


@app.post("/api/faces/{name}/primary-photo")
async def set_primary_photo(name: str, payload: dict = Body(...)):
    if "index" not in payload:
        raise HTTPException(status_code=400, detail="Provide photo index")
    try:
        res = engine.set_primary_photo(name, int(payload["index"]))
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return res


@app.post("/api/faces/{source_name}/merge")
async def merge_face_profiles(source_name: str, payload: dict = Body(...)):
    target_name = str(payload.get("target_name") or "").strip()
    if not target_name:
        raise HTTPException(status_code=400, detail="Provide target_name")
    try:
        res = engine.merge_people(source_name, target_name)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    multi_stream_mgr.on_faces_changed()
    analytics_db.rename_person(source_name, target_name)
    multi_stream_mgr.schedule_gallery_claim()
    return res


@app.post("/api/faces/top-matches")
async def get_top_face_matches(
    capture_url: str = Form(""),
    candidate_id: str = Form(""),
    exclude_name: str = Form(""),
    top_k: int = Form(5),
):
    feat = None
    cid = candidate_id.strip()
    if cid:
        feat = candidate_clusterer.get_candidate_centroid(cid)

    clean_url = capture_url.strip()
    if feat is None and clean_url:
        feat = multi_stream_mgr.get_capture_embedding(clean_url)
        if feat is None and clean_url.startswith("/outputs/"):
            img_path = (PROJECT_ROOT / clean_url.lstrip("/")).resolve()
            outputs_root = (PROJECT_ROOT / "outputs").resolve()
            if str(img_path).startswith(str(outputs_root)) and img_path.exists():
                feat = engine.extract_embedding_from_image(img_path)

    if feat is None:
        return {"matches": []}

    k = int(top_k)
    k = 0 if k <= 0 else min(200, k)
    matches = engine.top_matches_for_embedding(
        feat,
        top_k=k,
        exclude_name=exclude_name.strip(),
    )
    return {"matches": matches}


@app.post("/api/faces/enroll-capture")
async def enroll_from_capture(
    capture_url: str = Form(...),
    alarm_id: str = Form(""),
    mode: str = Form("existing"),
    existing_name: str = Form(""),
    name: str = Form(""),
    id_number: str = Form(""),
    department: str = Form(""),
    library_group: str = Form(""),
    notes: str = Form(""),
):
    if mode == "existing":
        target_name = existing_name.strip()
        if not target_name:
            raise HTTPException(status_code=400, detail="Select an existing enrolled person")
    else:
        target_name = re.sub(r"[^a-zA-Z0-9_\- ]+", "", name).strip()
        if not target_name:
            raise HTTPException(status_code=400, detail="Invalid person name")

    clean_url = capture_url.strip()
    if not clean_url.startswith("/outputs/"):
        raise HTTPException(status_code=400, detail="Invalid capture_url")

    feat = multi_stream_mgr.get_capture_embedding(clean_url)
    lg = (library_group.strip() or multi_stream_mgr.get_active_preset_name()) if mode == "new" else ""
    try:
        if feat is not None:
            res = engine.enroll_embeddings(
                name=target_name,
                embeddings=[feat],
                photo_urls=[clean_url],
                id_number=id_number if mode == "new" else "",
                department=department if mode == "new" else "",
                library_group=lg,
                notes=notes if mode == "new" else "",
            )
            vectors_added = res["added"]
            total_vectors = res["total_vectors"]
        else:
            img_path = (PROJECT_ROOT / clean_url.lstrip("/")).resolve()
            outputs_root = (PROJECT_ROOT / "outputs").resolve()
            if not str(img_path).startswith(str(outputs_root)) or not img_path.exists():
                raise HTTPException(status_code=404, detail="Capture image not found")
            res = engine.enroll_images(
                name=target_name,
                image_paths=[img_path],
                id_number=id_number if mode == "new" else "",
                department=department if mode == "new" else "",
                library_group=lg,
                notes=notes if mode == "new" else "",
            )
            vectors_added = res["added"]
            total_vectors = res["total_vectors"]
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    removed_alarms = multi_stream_mgr.remove_alarms_by_capture(clean_url, alarm_id.strip() or None)
    multi_stream_mgr.on_face_enrolled()
    multi_stream_mgr.schedule_gallery_claim()
    return {
        "status": "enrolled",
        "mode": mode,
        "name": target_name,
        "vectors_added": vectors_added,
        "total_vectors": total_vectors,
        "removed_alarms": removed_alarms,
    }


@app.delete("/api/faces")
async def clear_faces():
    engine.clear_db()
    multi_stream_mgr.on_faces_changed()
    multi_stream_mgr.schedule_gallery_claim()
    return {
        "status": "cleared",
        "removed": [f"face_db_{mid}.npz" for mid in RECOGNIZERS] + ["labels.txt", "face_metadata.json"],
    }


@app.post("/api/recognize/image")
async def recognize_image(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(None),
):
    thresh = _active_threshold(threshold)
    ext = Path(file.filename or "query.jpg").suffix or ".jpg"
    uid = uuid.uuid4().hex[:10]
    in_path = UPLOAD_RECOGNIZE_DIR / f"in_{uid}{ext}"
    out_path = RECOGNIZED_DIR / f"out_{uid}.jpg"

    in_path.write_bytes(await file.read())

    try:
        payload = engine.recognize_image(in_path, out_path, threshold=thresh)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    payload["annotated_url"] = f"/outputs/recognized/out_{uid}.jpg"
    payload["threshold"] = thresh
    return payload


@app.get("/api/videos")
async def list_videos():
    inputs = sorted(
        [p.name for p in VIDEOS_IN_DIR.iterdir() if p.is_file() and not p.name.startswith(".")]
    )
    outputs = sorted(
        [
            {
                "name": p.name,
                "url": f"/outputs/videos/{p.name}",
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "mtime": p.stat().st_mtime,
            }
            for p in VIDEOS_OUT_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in {".mp4", ".mkv", ".avi"}
        ],
        key=lambda x: x["mtime"],
        reverse=True,
    )
    return {"inputs": inputs, "outputs": outputs}


def _run_pipeline_job(job_id: str, source: str, out_path: Path, max_frames: int):
    with JOBS_LOCK:
        JOBS[job_id]["status"] = "running"
        JOBS[job_id]["started_at"] = time.time()

    def _progress(msg: str):
        with JOBS_LOCK:
            JOBS[job_id]["log"] = (JOBS[job_id]["log"] + "\n" + msg).strip()[-3000:]

    try:
        stats = engine.process_video(
            source=source,
            output_path=out_path,
            threshold=float(engine.threshold),
            max_frames=max_frames,
            progress_cb=_progress,
        )
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["finished_at"] = time.time()
            JOBS[job_id]["output_url"] = f"/outputs/videos/{out_path.name}"
            JOBS[job_id]["stats"] = stats
            JOBS[job_id]["log"] = (
                JOBS[job_id]["log"]
                + f"\nDone: {stats['frames_processed']} frames, {stats['total_detections']} detections, matched={stats['matched_people']}"
            ).strip()
    except Exception as e:
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["log"] = str(e)
            JOBS[job_id]["finished_at"] = time.time()


@app.post("/api/pipeline/run")
async def run_pipeline(
    video_name: Optional[str] = Form(None),
    rtsp_url: Optional[str] = Form(None),
    youtube_url: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    max_frames: int = Form(150),
):
    job_id = uuid.uuid4().hex[:8]
    source = None
    base_name = f"job_{job_id}"

    if file is not None and file.filename:
        ext = Path(file.filename).suffix or ".mp4"
        safe_stem = re.sub(r"[^a-zA-Z0-9_\-]+", "_", Path(file.filename).stem)
        dest = VIDEOS_IN_DIR / f"{safe_stem}_{job_id}{ext}"
        dest.write_bytes(await file.read())
        source = str(dest)
        base_name = f"{safe_stem}_{job_id}"
    elif youtube_url and youtube_url.strip():
        try:
            source, _, _ = resolve_youtube_url(youtube_url.strip())
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"YouTube resolve failed: {e}")
        base_name = f"youtube_{job_id}"
    elif rtsp_url and rtsp_url.strip():
        raw_url = rtsp_url.strip()
        if is_youtube_url(raw_url):
            try:
                source, _, _ = resolve_youtube_url(raw_url)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"YouTube resolve failed: {e}")
            base_name = f"youtube_{job_id}"
        else:
            source = raw_url
            base_name = f"rtsp_{job_id}"
    elif video_name:
        vpath = VIDEOS_IN_DIR / Path(video_name).name
        if not vpath.exists():
            raise HTTPException(status_code=404, detail=f"Video not found: {video_name}")
        source = str(vpath)
        base_name = f"{vpath.stem}_{job_id}"
    else:
        raise HTTPException(status_code=400, detail="Provide video_name, rtsp_url, youtube_url, or file")

    out_path = VIDEOS_OUT_DIR / f"{base_name}.mp4"
    job_info = {
        "job_id": job_id,
        "source": source,
        "status": "queued",
        "output_url": None,
        "created_at": time.time(),
        "started_at": None,
        "finished_at": None,
        "log": "",
    }
    with JOBS_LOCK:
        JOBS[job_id] = job_info

    t = threading.Thread(
        target=_run_pipeline_job, args=(job_id, source, out_path, max_frames), daemon=True
    )
    t.start()
    return job_info


@app.get("/api/pipeline/jobs")
async def list_jobs():
    with JOBS_LOCK:
        items = sorted(JOBS.values(), key=lambda x: x["created_at"], reverse=True)
    return {"jobs": items}


@app.post("/api/stream/start")
async def start_live_stream(
    video_name: Optional[str] = Form(None),
    rtsp_url: Optional[str] = Form(None),
    youtube_url: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    threshold: Optional[float] = Form(None),
    loop: bool = Form(True),
    tracker_type: str = Form("bytetrack"),
    sticky_identity: bool = Form(True),
):
    thresh = _active_threshold(threshold)
    source = None
    label = ""
    is_live_stream = False
    playlist = None
    playlist_title = ""

    if file is not None and file.filename:
        ext = Path(file.filename).suffix or ".mp4"
        safe_stem = re.sub(r"[^a-zA-Z0-9_\-]+", "_", Path(file.filename).stem)
        dest = VIDEOS_IN_DIR / f"live_{safe_stem}_{uuid.uuid4().hex[:6]}{ext}"
        dest.write_bytes(await file.read())
        source = str(dest)
        label = dest.name
    elif youtube_url and youtube_url.strip():
        try:
            playlist, playlist_title = resolve_youtube_source(youtube_url.strip())
            source = playlist[0].get("direct_url") or playlist[0]["url"]
            label = playlist_title
            is_live_stream = bool(playlist[0].get("is_live", False))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"YouTube resolve failed: {e}")
    elif rtsp_url and rtsp_url.strip():
        raw_url = rtsp_url.strip()
        if is_youtube_url(raw_url):
            try:
                playlist, playlist_title = resolve_youtube_source(raw_url)
                source = playlist[0].get("direct_url") or playlist[0]["url"]
                label = playlist_title
                is_live_stream = bool(playlist[0].get("is_live", False))
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"YouTube resolve failed: {e}")
        else:
            source = raw_url
            label = source
    elif video_name and video_name.strip():
        vpath = VIDEOS_IN_DIR / Path(video_name).name
        if not vpath.exists():
            raise HTTPException(status_code=404, detail=f"Video not found: {video_name}")
        source = str(vpath)
        label = vpath.name
    else:
        raise HTTPException(
            status_code=400, detail="Provide video_name, rtsp_url, youtube_url, or file"
        )

    stream_mgr.start(
        source=source,
        source_label=label,
        threshold=thresh,
        loop=loop,
        tracker_type=tracker_type,
        sticky_identity=sticky_identity,
        is_live_stream=is_live_stream,
        playlist=playlist,
        playlist_title=playlist_title,
    )
    return {
        "status": "started",
        "source": label,
        "playlist_total": len(playlist) if playlist else 1,
        "is_live": is_live_stream,
        "threshold": thresh,
        "loop": loop,
        "tracker_type": tracker_type,
        "sticky_identity": sticky_identity,
    }


@app.post("/api/stream/next")
async def next_stream_item():
    return stream_mgr.skip(1)


@app.post("/api/stream/prev")
async def prev_stream_item():
    return stream_mgr.skip(-1)


@app.post("/api/stream/stop")
async def stop_live_stream():
    stream_mgr.stop()
    return {"status": "stopped"}


@app.post("/api/stream/config")
@app.patch("/api/stream/config")
async def update_live_stream_config(
    threshold: Optional[float] = Form(None),
    loop: Optional[bool] = Form(None),
    tracker_type: Optional[str] = Form(None),
    sticky_identity: Optional[bool] = Form(None),
):
    saved = None
    if threshold is not None:
        saved = engine.set_threshold(threshold)
        _apply_threshold_to_streams(saved)
    cfg = stream_mgr.update_config(
        threshold=None,
        loop=loop,
        tracker_type=tracker_type,
        sticky_identity=sticky_identity,
    )
    if saved is not None:
        cfg["threshold"] = saved
    return cfg


@app.get("/api/stream/status")
async def live_stream_status():
    return stream_mgr.get_status()


@app.get("/api/stream/mjpeg")
async def live_stream_mjpeg():
    return StreamingResponse(
        stream_mgr.mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/streams/start-all")
async def start_all_streams(
    threshold: Optional[float] = Form(None),
    loop: bool = Form(True),
    tracker_type: str = Form("bytetrack"),
    sticky_identity: bool = Form(True),
    force_restart: bool = Form(False),
):
    thresh = _active_threshold(threshold)
    return multi_stream_mgr.start_all(
        threshold=thresh,
        loop=loop,
        tracker_type=tracker_type,
        sticky_identity=sticky_identity,
        force_restart=force_restart,
    )


@app.post("/api/streams/stop-all")
async def stop_all_streams():
    return multi_stream_mgr.stop_all()


@app.get("/api/streams/presets")
async def list_stream_presets():
    return {
        "active_preset": multi_stream_mgr.active_preset_id,
        "presets": multi_stream_mgr.list_presets(include_sources=True),
        "yt_cache": multi_stream_mgr.yt_cache.get_stats(),
    }


@app.post("/api/streams/presets/resolve-playlist")
async def resolve_preset_playlist(payload: dict = Body(...)):
    import asyncio

    raw_url = str(payload.get("playlist_url") or "").strip()
    max_items = max(4, min(100, int(payload.get("max_items") or 20)))
    if not raw_url or not is_youtube_playlist_url(raw_url):
        raise HTTPException(
            status_code=400,
            detail="Please provide a valid YouTube playlist URL (must include list=... or /playlist)",
        )
    try:
        entries, source_title = await asyncio.to_thread(
            resolve_youtube_source, raw_url, max_items
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to resolve YouTube playlist: {e}")

    items = [
        {"url": e["url"], "label": str(e.get("title") or "").strip()}
        for e in (entries or [])
        if e.get("url")
    ]
    if len(items) < 4:
        raise HTTPException(
            status_code=400,
            detail=f"Playlist only has {len(items)} playable video(s); at least 4 are required",
        )
    pl_name = source_title
    if pl_name.startswith("Playlist: "):
        pl_name = pl_name[len("Playlist: "):].strip()
    pl_name = re.sub(r"[^a-zA-Z0-9_\- &]+", " ", pl_name).strip()
    pl_name = re.sub(r"\s+", " ", pl_name) or "YouTube Playlist"
    return {
        "name": pl_name,
        "count": len(items),
        "items": items,
    }


@app.post("/api/streams/presets")
async def create_stream_preset(payload: dict = Body(...)):
    import asyncio

    name = str(payload.get("name") or "").strip()
    preset_type = str(payload.get("type") or "manual").strip()
    playlist_url = str(payload.get("playlist_url") or "").strip()
    max_items = int(payload.get("max_items") or 50)
    location_name = str(payload.get("location_name") or "").strip()
    lat = payload.get("lat")
    lng = payload.get("lng")
    urls = payload.get("urls") or []
    labels = payload.get("labels")
    locations = payload.get("locations")
    if preset_type != "youtube_playlist" and not isinstance(urls, list):
        raise HTTPException(status_code=400, detail="urls must be a list of at least 4 URLs")
    try:
        preset = await asyncio.to_thread(
            multi_stream_mgr.create_preset,
            name=name,
            urls=urls,
            labels=labels,
            locations=locations,
            preset_type=preset_type,
            playlist_url=playlist_url,
            max_items=max_items,
            location_name=location_name,
            lat=lat,
            lng=lng,
        )
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "created", "preset": preset}


@app.put("/api/streams/presets/{preset_id}")
async def update_stream_preset(preset_id: str, payload: dict = Body(...)):
    import asyncio

    name = str(payload.get("name") or "").strip()
    preset_type = str(payload.get("type") or "manual").strip()
    playlist_url = str(payload.get("playlist_url") or "").strip()
    max_items = int(payload.get("max_items") or 50)
    location_name = str(payload.get("location_name") or "").strip()
    lat = payload.get("lat")
    lng = payload.get("lng")
    urls = payload.get("urls") or []
    labels = payload.get("labels")
    locations = payload.get("locations")
    mode = str(payload.get("mode") or "1x1").strip()
    thresh = _active_threshold(payload.get("threshold"))
    tracker_type = str(payload.get("tracker_type") or "bytetrack")
    sticky_identity = bool(payload.get("sticky_identity", True))
    if preset_type != "youtube_playlist" and not isinstance(urls, list):
        raise HTTPException(status_code=400, detail="urls must be a list of at least 4 URLs")
    try:
        preset = await asyncio.to_thread(
            multi_stream_mgr.update_preset,
            preset_id=preset_id,
            name=name,
            urls=urls,
            labels=labels,
            locations=locations,
            preset_type=preset_type,
            playlist_url=playlist_url,
            max_items=max_items,
            location_name=location_name,
            lat=lat,
            lng=lng,
            mode=mode,
            threshold=thresh,
            tracker_type=tracker_type,
            sticky_identity=sticky_identity,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "updated", "preset": preset}


@app.delete("/api/streams/presets/{preset_id}")
async def delete_stream_preset(preset_id: str, mode: str = "1x1"):
    import asyncio

    try:
        res = await asyncio.to_thread(multi_stream_mgr.delete_preset, preset_id=preset_id, mode=mode)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "deleted", **res}


@app.post("/api/streams/preset")
async def select_stream_preset(
    preset_id: str = Form(...),
    mode: str = Form("1x1"),
    threshold: Optional[float] = Form(None),
    tracker_type: str = Form("bytetrack"),
    sticky_identity: bool = Form(True),
):
    import asyncio

    thresh = _active_threshold(threshold)
    try:
        return await asyncio.to_thread(
            multi_stream_mgr.select_preset,
            preset_id=preset_id,
            mode=mode,
            threshold=thresh,
            tracker_type=tracker_type,
            sticky_identity=sticky_identity,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/streams/cycle/start")
async def start_stream_cycle(
    slot_id: int = Form(0),
    threshold: Optional[float] = Form(None),
    tracker_type: str = Form("bytetrack"),
    sticky_identity: bool = Form(True),
):
    if slot_id < 0 or slot_id >= len(multi_stream_mgr.slots):
        raise HTTPException(status_code=404, detail=f"Invalid slot_id: {slot_id}")
    thresh = _active_threshold(threshold)
    return multi_stream_mgr.start_cycle(
        slot_id=slot_id,
        threshold=thresh,
        tracker_type=tracker_type,
        sticky_identity=sticky_identity,
    )


@app.post("/api/streams/cycle/stop")
async def stop_stream_cycle():
    return multi_stream_mgr.stop_cycle()


@app.post("/api/streams/{slot_id}/start")
async def start_slot_stream(
    slot_id: int,
    source: Optional[str] = Form(None),
    source_label: Optional[str] = Form(None),
    threshold: Optional[float] = Form(None),
    loop: bool = Form(True),
    tracker_type: str = Form("bytetrack"),
    sticky_identity: bool = Form(True),
    auto_cycle: Optional[bool] = Form(None),
):
    if slot_id < 0 or slot_id >= len(multi_stream_mgr.slots):
        raise HTTPException(status_code=404, detail=f"Invalid slot_id: {slot_id}")
    thresh = _active_threshold(threshold)
    return multi_stream_mgr.start_slot(
        slot_id=slot_id,
        source=source,
        source_label=source_label,
        threshold=thresh,
        loop=loop,
        tracker_type=tracker_type,
        sticky_identity=sticky_identity,
        auto_cycle=auto_cycle,
    )


@app.post("/api/streams/{slot_id}/stop")
async def stop_slot_stream(slot_id: int):
    if slot_id < 0 or slot_id >= len(multi_stream_mgr.slots):
        raise HTTPException(status_code=404, detail=f"Invalid slot_id: {slot_id}")
    return multi_stream_mgr.stop_slot(slot_id)


@app.get("/api/streams/status")
async def multi_streams_status():
    return multi_stream_mgr.get_status()


@app.get("/api/cache/recognition")
async def get_recognition_cache_stats():
    return multi_stream_mgr.rec_cache.get_stats()


@app.delete("/api/cache/recognition")
async def clear_recognition_cache():
    return multi_stream_mgr.rec_cache.clear()


@app.post("/api/streams/overlay")
async def update_streams_overlay(payload: dict = Body(...)):
    return multi_stream_mgr.set_overlay_config(
        bbox_style=payload.get("bbox_style"),
        name_mode=payload.get("name_mode"),
        show_conf=payload.get("show_conf"),
        bbox_transparent=payload.get("bbox_transparent"),
        bbox_transparency=payload.get("bbox_transparency"),
        bbox_thickness=payload.get("bbox_thickness"),
    )


@app.get("/api/streams/{slot_id}/mjpeg")
async def slot_stream_mjpeg(slot_id: int):
    if slot_id < 0 or slot_id >= len(multi_stream_mgr.slots):
        raise HTTPException(status_code=404, detail=f"Invalid slot_id: {slot_id}")
    return StreamingResponse(
        multi_stream_mgr.mjpeg_generator(slot_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/alarms/{alarm_id}/status")
async def update_alarm_status(alarm_id: str, status: str = Form(...)):
    updated = multi_stream_mgr.set_alarm_status(alarm_id, status)
    if updated is None:
        return {"status": "ok", "alarm_id": alarm_id, "new_status": status, "persisted": False}
    return {"status": "ok", "alarm": updated, "persisted": True}


@app.post("/api/alarms/{alarm_id}/action")
async def apply_alarm_action(alarm_id: str, action: str = Form(...)):
    updated = multi_stream_mgr.apply_alarm_action(alarm_id, action)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Alarm not found or invalid action: {alarm_id}")
    return {"status": "ok", "alarm": updated}


@app.post("/api/alarms/{alarm_id}/reassign")
async def reassign_alarm(
    alarm_id: str,
    capture_url: str = Form(...),
    mode: str = Form("existing"),
    existing_name: str = Form(""),
    name: str = Form(""),
    id_number: str = Form(""),
    department: str = Form(""),
    library_group: str = Form(""),
    notes: str = Form(""),
):
    if mode == "existing":
        target_name = existing_name.strip()
        if not target_name:
            raise HTTPException(status_code=400, detail="Select an existing enrolled person")
    else:
        target_name = re.sub(r"[^a-zA-Z0-9_\- ]+", "", name).strip()
        if not target_name:
            raise HTTPException(status_code=400, detail="Invalid person name")

    clean_url = capture_url.strip()
    if not clean_url.startswith("/outputs/"):
        raise HTTPException(status_code=400, detail="Invalid capture_url")

    feat = multi_stream_mgr.get_capture_embedding(clean_url)
    lg = (library_group.strip() or multi_stream_mgr.get_active_preset_name()) if mode == "new" else ""
    try:
        if feat is not None:
            res = engine.enroll_embeddings(
                name=target_name,
                embeddings=[feat],
                photo_urls=[clean_url],
                id_number=id_number if mode == "new" else "",
                department=department if mode == "new" else "",
                library_group=lg,
                notes=notes if mode == "new" else "",
            )
            vectors_added = res["added"]
            total_vectors = res["total_vectors"]
        else:
            img_path = (PROJECT_ROOT / clean_url.lstrip("/")).resolve()
            outputs_root = (PROJECT_ROOT / "outputs").resolve()
            if not str(img_path).startswith(str(outputs_root)) or not img_path.exists():
                raise HTTPException(status_code=404, detail="Capture image not found")
            res = engine.enroll_images(
                name=target_name,
                image_paths=[img_path],
                id_number=id_number if mode == "new" else "",
                department=department if mode == "new" else "",
                library_group=lg,
                notes=notes if mode == "new" else "",
            )
            vectors_added = res["added"]
            total_vectors = res["total_vectors"]
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    meta = engine.metadata.get(target_name, {})
    person_meta = {
        "id_number": meta.get("id_number", ""),
        "department": meta.get("department", ""),
        "notes": meta.get("notes", ""),
        "thumb_url": engine.get_primary_thumb_url(target_name),
    }
    updated = multi_stream_mgr.reassign_alarm(alarm_id, target_name, person_meta)
    multi_stream_mgr.on_faces_changed()
    multi_stream_mgr.schedule_gallery_claim()
    return {
        "status": "ok",
        "mode": mode,
        "name": target_name,
        "vectors_added": vectors_added,
        "total_vectors": total_vectors,
        "alarm": updated,
    }


@app.get("/api/candidates")
async def list_candidates():
    return candidate_clusterer.list_candidates()


@app.get("/api/candidates/graph")
async def candidates_graph(
    threshold: float = 0.45,
    library_group: str = "ALL",
    include_known: bool = True,
    max_unknown_nodes: int = 220,
):
    known = engine.get_person_centroids(library_group=library_group) if include_known else []
    return candidate_clusterer.build_graph(
        known_persons=known,
        threshold=threshold,
        library_group=library_group,
        max_unknown_nodes=max(20, min(500, int(max_unknown_nodes))),
    )


@app.post("/api/candidates/move-sample")
async def move_candidate_sample(
    source_cluster_id: str = Form(...),
    sample_id: str = Form(...),
    target_cluster_id: str = Form(...),
):
    try:
        return candidate_clusterer.move_sample(
            source_cluster_id=source_cluster_id.strip(),
            sample_id=sample_id.strip(),
            target_cluster_id=target_cluster_id.strip(),
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/candidates/enroll-sample")
async def enroll_candidate_sample(
    source_cluster_id: str = Form(...),
    sample_id: str = Form(...),
    target_name: str = Form(...),
):
    clean_target = target_name.strip()
    if not clean_target:
        raise HTTPException(status_code=400, detail="Provide target_name")
    popped = candidate_clusterer.pop_sample(source_cluster_id.strip(), sample_id.strip())
    if popped is None:
        raise HTTPException(status_code=404, detail="Unknown sample not found")
    sample = popped["sample"]
    emb = popped["embedding"]
    try:
        res = engine.enroll_embeddings(
            name=clean_target,
            embeddings=[emb],
            photo_urls=[sample.get("url", "")],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    candidate_clusterer._unlink_cand_image(sample.get("url", ""))
    multi_stream_mgr.on_face_enrolled()
    multi_stream_mgr.schedule_gallery_claim()
    return {
        "status": "enrolled",
        "name": clean_target,
        "vectors_added": res["added"],
        "total_vectors": res["total_vectors"],
        "source_removed": popped["cluster_removed"],
    }


@app.post("/api/candidates/recluster")
async def recluster_candidates(threshold: float = Form(...)):
    return candidate_clusterer.recluster(threshold)


@app.post("/api/candidates/{cid}/enroll")
async def enroll_candidate(
    cid: str,
    mode: str = Form("new"),
    name: str = Form(""),
    existing_name: str = Form(""),
    id_number: str = Form(""),
    department: str = Form(""),
    library_group: str = Form(""),
    notes: str = Form(""),
):
    if mode == "existing":
        target_name = existing_name.strip()
        if not target_name:
            raise HTTPException(status_code=400, detail="Select an existing enrolled person")
    else:
        target_name = re.sub(r"[^a-zA-Z0-9_\- ]+", "", name).strip()
        if not target_name:
            raise HTTPException(status_code=400, detail="Invalid person name")

    cand = candidate_clusterer.pop_candidate(cid)
    if cand is None:
        raise HTTPException(status_code=404, detail=f"Candidate not found: {cid}")

    lg = (
        library_group.strip()
        or cand.get("library_group")
        or multi_stream_mgr.get_active_preset_name()
    ) if mode == "new" else ""
    try:
        photo_urls = [s.get("url", "") for s in cand["samples"]]
        res = engine.enroll_embeddings(
            name=target_name,
            embeddings=cand["embeddings"],
            photo_urls=photo_urls,
            id_number=id_number if mode == "new" else "",
            department=department if mode == "new" else "",
            library_group=lg,
            notes=notes if mode == "new" else "",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Clean up candidate crop files now that thumbnails are copied into outputs/thumbnails
    for s in cand["samples"]:
        candidate_clusterer._unlink_cand_image(s.get("url", ""))

    multi_stream_mgr.on_face_enrolled()
    multi_stream_mgr.schedule_gallery_claim()
    return {
        "status": "enrolled",
        "mode": mode,
        "name": target_name,
        "vectors_added": res["added"],
        "total_vectors": res["total_vectors"],
    }


@app.delete("/api/candidates/{cid}")
async def dismiss_candidate(cid: str):
    ok = candidate_clusterer.dismiss_candidate(cid)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Candidate not found: {cid}")
    return {"status": "dismissed", "id": cid}


@app.delete("/api/candidates")
async def clear_candidates():
    removed = candidate_clusterer.clear_all()
    return {"status": "cleared", "removed_candidates": removed}


@app.get("/api/analytics/summary")
async def analytics_summary():
    return {
        **analytics_db.get_summary(),
        "cctvs": multi_stream_mgr.list_cctv_locations(),
    }


@app.get("/api/analytics/cctvs")
async def list_analytics_cctvs():
    return {"cctvs": multi_stream_mgr.list_cctv_locations()}


@app.put("/api/analytics/cctvs")
async def update_analytics_cctv(payload: dict = Body(...)):
    try:
        updated = multi_stream_mgr.update_cctv_location(
            preset_id=str(payload.get("preset_id") or ""),
            source_idx=int(payload.get("source_idx", 0)),
            location_name=str(payload.get("location_name") or ""),
            lat=float(payload["lat"]),
            lng=float(payload["lng"]),
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except (IndexError, ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "updated", "cctv": updated}


@app.get("/api/analytics/timeline")
async def analytics_person_timeline(
    person_name: str,
    timeframe: str = "lifetime",
    start_ts: Optional[float] = None,
    end_ts: Optional[float] = None,
    limit: int = 1000,
):
    return analytics_db.get_person_timeline(
        person_name=person_name.strip(),
        timeframe=timeframe,
        start_ts=start_ts,
        end_ts=end_ts,
        limit=limit,
    )


@app.get("/api/analytics/person-dossier")
async def analytics_person_dossier(
    person_name: str,
    timeframe: str = "lifetime",
    granularity: str = "day",
    start_ts: Optional[float] = None,
    end_ts: Optional[float] = None,
):
    people = engine.get_people_details()
    thumbs = {p["name"]: (p.get("thumb_url") or "") for p in people}
    return analytics_db.get_person_dossier(
        person_name=person_name.strip(),
        timeframe=timeframe,
        granularity=granularity,
        start_ts=start_ts,
        end_ts=end_ts,
        person_thumbs=thumbs,
    )


@app.get("/api/analytics/companions")
async def analytics_companions(
    timeframe: str = "lifetime",
    window_sec: float = 30.0,
    top_x: int = 10,
    focus_person: str = "",
    start_ts: Optional[float] = None,
    end_ts: Optional[float] = None,
):
    people = engine.get_people_details()
    thumbs = {p["name"]: (p.get("thumb_url") or "") for p in people}
    return analytics_db.get_companion_analysis(
        timeframe=timeframe,
        window_sec=window_sec,
        top_x=top_x,
        focus_person=focus_person,
        start_ts=start_ts,
        end_ts=end_ts,
        person_thumbs=thumbs,
    )


@app.post("/api/analytics/co-search")
async def analytics_co_search(payload: dict = Body(...)):
    persons = payload.get("persons") or []
    if not isinstance(persons, list) or not persons:
        raise HTTPException(status_code=400, detail="Select 1 to 4 people to search")
    return analytics_db.search_co_appearances(
        persons=persons,
        timeframe=str(payload.get("timeframe") or "lifetime"),
        window_sec=float(payload.get("window_sec") or 30.0),
        camera=str(payload.get("camera") or ""),
        start_ts=payload.get("start_ts"),
        end_ts=payload.get("end_ts"),
        limit=int(payload.get("limit") or 200),
    )


@app.post("/api/analytics/seed-demo")
async def analytics_seed_demo():
    people = engine.get_people_details()
    names = [p["name"] for p in people]
    thumbs = {p["name"]: (p.get("thumb_url") or "") for p in people}
    cctvs = [c for c in multi_stream_mgr.list_cctv_locations() if c.get("is_active_preset")]
    try:
        res = analytics_db.seed_demo_history(names, cctvs, person_thumbs=thumbs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "seeded", **res}


@app.delete("/api/analytics/demo")
async def analytics_clear_demo():
    return {"status": "cleared", **analytics_db.clear_demo_history()}


@app.post("/api/service/restart")
async def restart_service():
    """Restart the PM2-managed service cleanly; the browser polls /api/health and reloads."""
    pm2_bin = shutil.which("pm2") or "/home/aiserver/.local/bin/pm2"

    def _do_restart():
        time.sleep(0.5)
        try:
            if os.path.exists(pm2_bin):
                subprocess.Popen(
                    [pm2_bin, "restart", APP_NAME],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                os._exit(0)
        except Exception:
            os._exit(0)

    threading.Thread(target=_do_restart, daemon=True).start()
    return JSONResponse({"status": "restarting", "app_name": APP_NAME, "port": PORT})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("web.app:app", host=HOST, port=PORT, reload=False)
