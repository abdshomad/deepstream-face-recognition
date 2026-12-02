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
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from web.engine import FaceRecognitionEngine
from web.stream import LiveStreamManager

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
stream_mgr = LiveStreamManager(engine)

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
    return {
        "status": "ok",
        "app_name": APP_NAME,
        "port": PORT,
        "pid": os.getpid(),
        "uptime_sec": round(time.time() - START_TIME, 1),
        "container_name": CONTAINER_NAME,
        "container_running": is_container_running(),
        "docker_image": DOCKER_IMAGE,
        "inference_backend": "ONNXRuntime (YOLOv7-Face + WebFace-R50)",
        "engines": {
            "primary_engine": engine.det_sess is not None,
            "secondary_engine": engine.rec_sess is not None,
            "deepstream_binary": eng_ready,
        },
        "ready": eng_ready,
        "enrolled_vectors": len(engine.labels),
        "enrolled_people": len(set(engine.labels)),
    }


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

    try:
        res = engine.enroll_images(
            clean_name,
            saved_paths,
            id_number=id_number,
            department=department,
            notes=notes,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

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
    id_number: Optional[str] = Form(None),
    department: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
):
    try:
        meta = engine.update_person_details(
            name=name, id_number=id_number, department=department, notes=notes
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"status": "updated", "person": meta}


@app.delete("/api/faces/{name}")
async def delete_face(name: str):
    try:
        res = engine.delete_person(name)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return res


@app.delete("/api/faces")
async def clear_faces():
    engine.clear_db()
    return {"status": "cleared", "removed": ["face_db.npz", "labels.txt", "face_metadata.json"]}


@app.post("/api/recognize/image")
async def recognize_image(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(None),
):
    thresh = SIMILARITY_THRESHOLD if threshold is None else float(threshold)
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
            threshold=SIMILARITY_THRESHOLD,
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
    elif video_name:
        vpath = VIDEOS_IN_DIR / Path(video_name).name
        if not vpath.exists():
            raise HTTPException(status_code=404, detail=f"Video not found: {video_name}")
        source = str(vpath)
        base_name = f"{vpath.stem}_{job_id}"
    elif rtsp_url:
        source = rtsp_url.strip()
        base_name = f"rtsp_{job_id}"
    else:
        raise HTTPException(status_code=400, detail="Provide video_name, rtsp_url, or file")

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
    file: Optional[UploadFile] = File(None),
    threshold: Optional[float] = Form(None),
    loop: bool = Form(True),
    tracker_type: str = Form("bytetrack"),
    sticky_identity: bool = Form(True),
):
    thresh = SIMILARITY_THRESHOLD if threshold is None else float(threshold)
    source = None
    label = ""

    if file is not None and file.filename:
        ext = Path(file.filename).suffix or ".mp4"
        safe_stem = re.sub(r"[^a-zA-Z0-9_\-]+", "_", Path(file.filename).stem)
        dest = VIDEOS_IN_DIR / f"live_{safe_stem}_{uuid.uuid4().hex[:6]}{ext}"
        dest.write_bytes(await file.read())
        source = str(dest)
        label = dest.name
    elif rtsp_url and rtsp_url.strip():
        source = rtsp_url.strip()
        label = source
    elif video_name and video_name.strip():
        vpath = VIDEOS_IN_DIR / Path(video_name).name
        if not vpath.exists():
            raise HTTPException(status_code=404, detail=f"Video not found: {video_name}")
        source = str(vpath)
        label = vpath.name
    else:
        raise HTTPException(status_code=400, detail="Provide video_name, rtsp_url, or file")

    stream_mgr.start(
        source=source,
        source_label=label,
        threshold=thresh,
        loop=loop,
        tracker_type=tracker_type,
        sticky_identity=sticky_identity,
    )
    return {
        "status": "started",
        "source": label,
        "threshold": thresh,
        "loop": loop,
        "tracker_type": tracker_type,
        "sticky_identity": sticky_identity,
    }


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
    return stream_mgr.update_config(
        threshold=threshold,
        loop=loop,
        tracker_type=tracker_type,
        sticky_identity=sticky_identity,
    )


@app.get("/api/stream/status")
async def live_stream_status():
    return stream_mgr.get_status()


@app.get("/api/stream/mjpeg")
async def live_stream_mjpeg():
    return StreamingResponse(
        stream_mgr.mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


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
