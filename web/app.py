"""FastAPI web service for 2-Stage PPE Violation Detection (YOLO26, Pose, RF-DETR, 6 PPE Classifiers)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from web.engine import PersonDetectionEngine
from web.ppe import PPEClassifierEngine, PPEConfig
from web.stream import (
    DetectionResultCache,
    MultiStreamManager,
    YouTubeVideoCache,
    is_youtube_playlist_url,
    resolve_youtube_source,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

APP_NAME = os.getenv("APP_NAME", "deepstream-face-recognition")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "4060"))
START_TIME = time.time()

VIDEOS_DIR = PROJECT_ROOT / "samples" / "videos"
UPLOADS_DIR = PROJECT_ROOT / "outputs" / "uploads" / "videos"
YT_CACHE_DIR = PROJECT_ROOT / "outputs" / "yt_cache"
CAPTURES_DIR = PROJECT_ROOT / "outputs" / "ppe_captures"
EVENTS_JSONL = PROJECT_ROOT / "outputs" / "ppe_violations.jsonl"
for d in (VIDEOS_DIR, UPLOADS_DIR, YT_CACHE_DIR, CAPTURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

engine = PersonDetectionEngine(PROJECT_ROOT)
ppe_engine = PPEClassifierEngine(PROJECT_ROOT)
det_cache = DetectionResultCache(PROJECT_ROOT)
yt_cache = YouTubeVideoCache(PROJECT_ROOT)
multi_stream_mgr = MultiStreamManager(
    engine=engine, det_cache=det_cache, yt_cache=yt_cache, ppe_engine=ppe_engine
)
stream_mgr = multi_stream_mgr.slots[0]

app = FastAPI(title="2-Stage PPE Violation Detection", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/outputs", StaticFiles(directory=str(PROJECT_ROOT / "outputs")), name="outputs")


def _probe_video(path: Path) -> Optional[dict]:
    if not path.is_file() or path.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        return None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return {
        "name": path.name,
        "path": str(path.resolve()),
        "rel_path": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "frames": frames,
        "duration_sec": round(frames / fps, 1) if fps > 0 and frames > 0 else 0.0,
    }


@app.get("/")
async def serve_index():
    return FileResponse(PROJECT_ROOT / "web" / "static" / "index.html")


@app.get("/api/health")
async def health():
    models = engine.available_models_info()
    ppe_models = ppe_engine.info()
    ppe_cfg = multi_stream_mgr.slots[0].ppe_config.to_dict() if multi_stream_mgr.slots else PPEConfig.from_env().to_dict()
    if multi_stream_mgr.slots:
        ppe_cfg["hud_style"] = multi_stream_mgr.slots[0].hud_style
    return {
        "status": "ok",
        "app_name": APP_NAME,
        "port": PORT,
        "pid": os.getpid(),
        "uptime_sec": round(time.time() - START_TIME, 1),
        "profile": engine.profile,
        "active_backend": engine.active_backend,
        "ppe_backend": ppe_engine.active_backend,
        "gpu_name": engine.gpu_name,
        "default_model": engine.default_model,
        "loaded_models": engine.loaded_model_names(),
        "models": models,
        "ppe_models": ppe_models,
        "ppe_config": ppe_cfg,
        "cache_stats": det_cache.get_stats(),
        "ready": engine.is_ready() and ppe_engine.is_ready(),
    }


@app.get("/api/models")
async def list_models():
    return {
        "profile": engine.profile,
        "active_backend": engine.active_backend,
        "ppe_backend": ppe_engine.active_backend,
        "gpu_name": engine.gpu_name,
        "models": engine.available_models_info(),
        "ppe_models": ppe_engine.info(),
        "loaded_models": engine.loaded_model_names(),
    }


@app.get("/api/videos")
async def list_videos():
    items = []
    for folder in (VIDEOS_DIR, UPLOADS_DIR, YT_CACHE_DIR):
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if ".downloading." in p.name:
                continue
            info = _probe_video(p)
            if info:
                info["group"] = (
                    "samples"
                    if folder == VIDEOS_DIR
                    else ("uploads" if folder == UPLOADS_DIR else "yt_cache")
                )
                items.append(info)
    return {"videos": items}


@app.post("/api/videos/upload")
async def upload_video(file: UploadFile = File(...)):
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(file.filename or "clip.mp4").name)
    if not safe_name.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
        raise HTTPException(status_code=400, detail="Unsupported video file format")
    dest = UPLOADS_DIR / safe_name
    content = await file.read()
    dest.write_bytes(content)
    info = _probe_video(dest)
    if not info:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file could not be opened as video")
    info["group"] = "uploads"
    return {"status": "uploaded", "video": info}


# -- Single-slot backward-compatible stream endpoints ----------------------


@app.post("/api/stream/start")
async def stream_start(payload: dict = Body(...)):
    source = str(payload.get("source") or "").strip()
    if not source:
        raise HTTPException(status_code=400, detail="source is required")
    try:
        return multi_stream_mgr.start_slot(
            slot_id=0,
            source=source,
            source_label=str(payload.get("source_label") or ""),
            model_name=payload.get("model_name"),
            pose_enabled=payload.get("pose_enabled"),
            tracker_enabled=payload.get("tracker_enabled"),
            tracker_type=payload.get("tracker_type"),
            conf_threshold=payload.get("conf_threshold"),
            loop=bool(payload.get("loop", True)),
            enabled_ppe=payload.get("enabled_ppe"),
            show_skeleton=payload.get("show_skeleton"),
            hud_style=payload.get("hud_style"),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/stream/stop")
async def stream_stop():
    return multi_stream_mgr.stop_slot(0)


@app.patch("/api/stream/config")
async def stream_config(payload: dict = Body(...)):
    return stream_mgr.update_config(
        model_name=payload.get("model_name"),
        pose_enabled=payload.get("pose_enabled"),
        tracker_enabled=payload.get("tracker_enabled"),
        tracker_type=payload.get("tracker_type"),
        conf_threshold=payload.get("conf_threshold"),
        loop=payload.get("loop"),
        enabled_ppe=payload.get("enabled_ppe"),
        show_skeleton=payload.get("show_skeleton"),
        hud_style=payload.get("hud_style"),
    )


@app.get("/api/stream/status")
async def stream_status():
    return stream_mgr.get_status()


@app.get("/api/stream/mjpeg")
async def stream_mjpeg():
    return StreamingResponse(
        stream_mgr.mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# -- Multi-stream (2x2 Grid + Presets + Tracked Persons) endpoints ---------


@app.get("/api/streams/status")
async def streams_status():
    return multi_stream_mgr.get_all_status()


@app.post("/api/streams/start-all")
async def streams_start_all(payload: dict = Body(default={})):
    return multi_stream_mgr.start_all(loop=bool(payload.get("loop", True)))


@app.post("/api/streams/stop-all")
async def streams_stop_all():
    return multi_stream_mgr.stop_all()


@app.patch("/api/streams/config")
async def streams_config(payload: dict = Body(...)):
    return multi_stream_mgr.update_global_config(
        model_name=payload.get("model_name"),
        pose_enabled=payload.get("pose_enabled"),
        tracker_enabled=payload.get("tracker_enabled"),
        tracker_type=payload.get("tracker_type"),
        conf_threshold=payload.get("conf_threshold"),
        enabled_ppe=payload.get("enabled_ppe"),
        show_skeleton=payload.get("show_skeleton"),
        hud_style=payload.get("hud_style"),
    )


@app.post("/api/streams/{slot_id}/start")
async def streams_slot_start(slot_id: int, payload: dict = Body(default={})):
    if slot_id < 0 or slot_id >= len(multi_stream_mgr.slots):
        raise HTTPException(status_code=404, detail="Invalid slot_id")
    try:
        return multi_stream_mgr.start_slot(
            slot_id=slot_id,
            source=payload.get("source"),
            source_label=payload.get("source_label"),
            model_name=payload.get("model_name"),
            pose_enabled=payload.get("pose_enabled"),
            tracker_enabled=payload.get("tracker_enabled"),
            tracker_type=payload.get("tracker_type"),
            conf_threshold=payload.get("conf_threshold"),
            loop=bool(payload.get("loop", True)),
            enabled_ppe=payload.get("enabled_ppe"),
            show_skeleton=payload.get("show_skeleton"),
            hud_style=payload.get("hud_style"),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/streams/{slot_id}/stop")
async def streams_slot_stop(slot_id: int):
    if slot_id < 0 or slot_id >= len(multi_stream_mgr.slots):
        raise HTTPException(status_code=404, detail="Invalid slot_id")
    return multi_stream_mgr.stop_slot(slot_id)


@app.post("/api/streams/{slot_id}/next")
async def streams_slot_next(slot_id: int):
    if slot_id < 0 or slot_id >= len(multi_stream_mgr.slots):
        raise HTTPException(status_code=404, detail="Invalid slot_id")
    return multi_stream_mgr.slots[slot_id].skip(1)


@app.post("/api/streams/{slot_id}/prev")
async def streams_slot_prev(slot_id: int):
    if slot_id < 0 or slot_id >= len(multi_stream_mgr.slots):
        raise HTTPException(status_code=404, detail="Invalid slot_id")
    return multi_stream_mgr.slots[slot_id].skip(-1)


@app.get("/api/streams/{slot_id}/mjpeg")
async def streams_slot_mjpeg(slot_id: int):
    if slot_id < 0 or slot_id >= len(multi_stream_mgr.slots):
        raise HTTPException(status_code=404, detail="Invalid slot_id")
    return StreamingResponse(
        multi_stream_mgr.slots[slot_id].mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/streams/presets")
async def streams_list_presets():
    return multi_stream_mgr.list_presets()


@app.post("/api/streams/preset")
async def streams_select_preset(payload: dict = Body(...)):
    pid = str(payload.get("preset_id") or "").strip()
    try:
        return multi_stream_mgr.select_preset(pid, auto_start=bool(payload.get("auto_start", False)))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/streams/presets")
async def streams_create_preset(payload: dict = Body(...)):
    try:
        return multi_stream_mgr.create_preset(
            name=str(payload.get("name") or ""),
            sources=payload.get("sources") or [],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/streams/presets/resolve-playlist")
async def streams_resolve_playlist(payload: dict = Body(...)):
    url = str(payload.get("url") or "").strip()
    if not url or not is_youtube_playlist_url(url):
        raise HTTPException(status_code=400, detail="Valid YouTube playlist URL is required")
    entries, title = resolve_youtube_source(url, max_items=int(payload.get("max_items") or 50))
    return {"title": title, "entries": entries}


@app.delete("/api/streams/presets/{preset_id}")
async def streams_delete_preset(preset_id: str):
    try:
        return multi_stream_mgr.delete_preset(preset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/streams/cycle/start")
async def streams_cycle_start():
    return multi_stream_mgr.start_auto_cycle()


@app.post("/api/streams/cycle/stop")
async def streams_cycle_stop():
    return multi_stream_mgr.stop_auto_cycle()


@app.post("/api/streams/clear-history")
async def streams_clear_history():
    return multi_stream_mgr.clear_history()


@app.post("/api/streams/preprocess")
async def streams_preprocess(payload: dict = Body(default={})):
    return multi_stream_mgr.preprocess_active_preset(force=bool(payload.get("force", False)))


@app.get("/api/streams/preprocess/status")
async def streams_preprocess_status():
    return multi_stream_mgr.get_preprocess_status()


# -- Detection Cache endpoints ---------------------------------------------


@app.get("/api/cache/detection")
async def get_detection_cache():
    return det_cache.get_stats()


@app.delete("/api/cache/detection")
async def clear_detection_cache():
    return det_cache.clear()


# -- PPE Violation Event Log endpoints -------------------------------------


@app.get("/api/ppe/events")
async def get_ppe_events(limit: int = Query(200, ge=1, le=2000)):
    if not EVENTS_JSONL.exists():
        return {"events": [], "total": 0}
    rows = []
    try:
        with EVENTS_JSONL.open("r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        for ln in reversed(lines[-limit:]):
            s = ln.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except Exception:
                pass
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"events": rows, "total": len(lines) if "lines" in locals() else len(rows)}


@app.delete("/api/ppe/events")
async def clear_ppe_events():
    if EVENTS_JSONL.exists():
        EVENTS_JSONL.unlink(missing_ok=True)
    return {"status": "cleared"}


@app.post("/api/service/restart")
async def restart_service():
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
        except Exception:
            pass

    threading.Thread(target=_do_restart, daemon=True).start()
    return {"status": "restarting"}
