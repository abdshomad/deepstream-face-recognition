"""Video streaming, YouTube VOD caching, DetectionResultCache, per-track snapshots, and MultiStreamManager."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from web.engine import PersonDetectionEngine, draw_detections, render_pose_canvas
from web.ppe import (
    PPE_KEYS,
    PPEClassifierEngine,
    PPEConfig,
    PPEStreamEvaluator,
    compose_part_crop,
    draw_ppe_hud_overlay,
    draw_ppe_minimal_overlay,
    emit_preprocessed_violation_event,
    extract_region_crops,
    preprocess_video_ppe,
    recompute_track_summary_for_rules,
    sanitize_enabled_ppe,
)
from web.tracker import PersonTracker

log = logging.getLogger(__name__)


def is_youtube_url(url: str) -> bool:
    u = (url or "").strip().lower()
    return any(host in u for host in ("youtube.com/", "youtu.be/", "youtube-nocookie.com/"))


def is_youtube_playlist_url(url: str) -> bool:
    u = (url or "").strip().lower()
    return is_youtube_url(u) and ("list=" in u or "/playlist" in u)


def extract_youtube_video_id(url: str) -> Optional[str]:
    u = (url or "").strip()
    if not u:
        return None
    for pat in (
        r"[?&]v=([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"youtube\.com/shorts/([A-Za-z0-9_-]{11})",
        r"youtube\.com/embed/([A-Za-z0-9_-]{11})",
    ):
        m = re.search(pat, u)
        if m:
            return m.group(1)
    return None


def _yt_base_opts() -> dict:
    node_bin = shutil.which("node") or "/home/aiserver/.local/bin/node"
    return {
        "quiet": True,
        "no_warnings": True,
        "js_runtimes": {"node": {"path": node_bin}},
        "remote_components": ["ejs:github"],
    }


def resolve_youtube_url(url: str) -> tuple[str, str, bool]:
    import yt_dlp

    ydl_opts = {
        **_yt_base_opts(),
        "format": (
            "best[ext=mp4][vcodec^=avc1][height<=720]/"
            "best[vcodec!^=av01][height<=720]/"
            "bestvideo[ext=mp4][vcodec^=avc1][height<=720]/"
            "bestvideo[vcodec!^=av01][height<=720]/"
            "best[vcodec!^=av01]"
        ),
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url.strip(), download=False)
        if not info:
            raise RuntimeError("yt-dlp returned no stream info for this YouTube URL")
        direct_url = info.get("url")
        if not direct_url and info.get("formats"):
            video_fmts = [
                f for f in info["formats"] if f.get("vcodec") not in (None, "none") and f.get("url")
            ]
            if video_fmts:
                direct_url = video_fmts[-1]["url"]
        if not direct_url:
            raise RuntimeError("Could not extract a playable video stream URL from YouTube")
        title = info.get("title") or url.strip()
        is_live = bool(info.get("is_live"))
        return direct_url, f"YouTube: {title}", is_live


def resolve_youtube_source(url: str, max_items: int = 50) -> tuple[List[dict], str]:
    """Resolve a YouTube single video OR playlist URL into playable entries."""
    import yt_dlp

    clean_url = url.strip()
    if is_youtube_playlist_url(clean_url):
        flat_opts = {
            **_yt_base_opts(),
            "extract_flat": "in_playlist",
            "playlistend": max_items,
            "ignoreerrors": True,
        }
        with yt_dlp.YoutubeDL(flat_opts) as ydl:
            info = ydl.extract_info(clean_url, download=False)
        if info and info.get("entries"):
            entries = []
            seen_vids = set()
            for e in info["entries"]:
                if not e:
                    continue
                raw_title = (e.get("title") or "").strip()
                avail = str(e.get("availability") or "").strip().lower()
                if not raw_title or raw_title.lower() in ("[private video]", "[deleted video]") or avail in ("private", "needs_auth"):
                    continue
                vid_url = e.get("url") or e.get("webpage_url")
                if not vid_url:
                    continue
                if not vid_url.startswith("http"):
                    vid_url = f"https://www.youtube.com/watch?v={vid_url}"
                vid_key = extract_youtube_video_id(vid_url) or vid_url
                if vid_key in seen_vids:
                    continue
                seen_vids.add(vid_key)
                entries.append(
                    {
                        "url": vid_url,
                        "title": raw_title,
                        "is_youtube": True,
                    }
                )
            if entries:
                pl_title = info.get("title") or "YouTube Playlist"
                return entries, f"Playlist: {pl_title}"

    direct_url, label, is_live = resolve_youtube_url(clean_url)
    return (
        [
            {
                "url": clean_url,
                "direct_url": direct_url,
                "title": label,
                "is_live": is_live,
                "is_youtube": True,
            }
        ],
        label,
    )


class YouTubeVideoCache:
    """Downloads YouTube VODs to outputs/yt_cache/<video_id>.mp4 for fast local playback."""

    def __init__(self, project_root: Path):
        self.cache_dir = project_root / "outputs" / "yt_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._dl_locks: Dict[str, threading.Lock] = {}
        self._queue: queue.Queue = queue.Queue()
        self._pending_ids: set = set()
        self._active_id: Optional[str] = None
        self._failed_ids: Dict[str, float] = {}
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def _get_dl_lock(self, vid: str) -> threading.Lock:
        with self.lock:
            lk = self._dl_locks.get(vid)
            if lk is None:
                lk = threading.Lock()
                self._dl_locks[vid] = lk
            return lk

    def get_cached_path(self, url: str) -> Optional[str]:
        vid = extract_youtube_video_id(url)
        if not vid:
            return None
        p = self.cache_dir / f"{vid}.mp4"
        try:
            if p.exists() and p.stat().st_size > 16384:
                return str(p)
        except Exception:
            pass
        return None

    def download_sync(self, url: str) -> Optional[str]:
        cached = self.get_cached_path(url)
        if cached:
            return cached
        vid = extract_youtube_video_id(url)
        if not vid:
            return None
        dl_lock = self._get_dl_lock(vid)
        with dl_lock:
            cached = self.get_cached_path(url)
            if cached:
                return cached
            try:
                self._download_one(vid, url.strip())
            except Exception as exc:
                log.warning("YouTube download_sync failed for %s: %s", vid, exc)
                with self.lock:
                    self._failed_ids[vid] = time.time()
                return None
            return self.get_cached_path(url)

    def enqueue(self, urls: List[str]) -> int:
        added = 0
        now = time.time()
        with self.lock:
            for u in urls or []:
                if not is_youtube_url(u):
                    continue
                vid = extract_youtube_video_id(u)
                if not vid:
                    continue
                p = self.cache_dir / f"{vid}.mp4"
                if p.exists() and p.stat().st_size > 16384:
                    continue
                if vid in self._pending_ids or vid == self._active_id:
                    continue
                if (now - self._failed_ids.get(vid, 0.0)) < 600.0:
                    continue
                self._pending_ids.add(vid)
                self._queue.put((vid, u.strip()))
                added += 1
        return added

    def _loop(self):
        while True:
            try:
                vid, url = self._queue.get()
            except Exception:
                time.sleep(0.5)
                continue
            with self.lock:
                self._pending_ids.discard(vid)
                self._active_id = vid
            try:
                dl_lock = self._get_dl_lock(vid)
                with dl_lock:
                    self._download_one(vid, url)
            except Exception:
                with self.lock:
                    self._failed_ids[vid] = time.time()
            finally:
                with self.lock:
                    if self._active_id == vid:
                        self._active_id = None

    def _download_one(self, vid: str, url: str):
        final_path = self.cache_dir / f"{vid}.mp4"
        if final_path.exists() and final_path.stat().st_size > 16384:
            return
        import yt_dlp

        tmp_base = self.cache_dir / f"{vid}.downloading"
        ydl_opts = {
            **_yt_base_opts(),
            "format": (
                "best[ext=mp4][vcodec^=avc1][height<=720]/"
                "best[ext=mp4][height<=720]/"
                "best[vcodec!^=av01][height<=720]/"
                "best[ext=mp4]/best"
            ),
            "noplaylist": True,
            "outtmpl": str(tmp_base) + ".%(ext)s",
            "retries": 2,
            "fragment_retries": 2,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if not info or info.get("is_live"):
                return
            ydl.download([url])

        for cand in sorted(self.cache_dir.glob(f"{vid}.downloading.*")):
            if cand.suffix == ".part":
                continue
            if cand.is_file() and cand.stat().st_size > 16384:
                cand.replace(final_path)
                break
        for leftover in self.cache_dir.glob(f"{vid}.downloading.*"):
            try:
                leftover.unlink(missing_ok=True)
            except Exception:
                pass


class DetectionResultCache:
    """Per-model compressed VOD detection cache at outputs/det_cache/<video_key>_<model_fingerprint>.json.gz."""

    def __init__(self, project_root: Path):
        self.cache_dir = project_root / "outputs" / "det_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = os.getenv("DET_CACHE_ENABLED", "true").strip().lower() not in (
            "0", "false", "no", "off"
        )
        self.lock = threading.Lock()

    @staticmethod
    def make_model_fingerprint(
        model_name: str,
        pose_enabled: bool,
        tracker_enabled: bool,
        tracker_type: str,
        conf_threshold: float,
        runtime_backend: str,
    ) -> str:
        raw = (
            f"m={model_name}|pose={int(bool(pose_enabled))}|"
            f"trk={int(bool(tracker_enabled))}|tt={tracker_type if tracker_enabled else 'none'}|"
            f"conf={float(conf_threshold):.3f}|be={runtime_backend}"
        )
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", model_name).strip("-")
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
        return f"{slug}_{digest}"

    @staticmethod
    def make_video_key(source_or_item: Any) -> Optional[str]:
        if isinstance(source_or_item, dict):
            if source_or_item.get("is_live"):
                return None
            if source_or_item.get("is_youtube"):
                vid = extract_youtube_video_id(source_or_item.get("url", ""))
                return f"yt_{vid}" if vid else None
            src = (source_or_item.get("direct_url") or source_or_item.get("url") or "").strip()
        else:
            src = str(source_or_item or "").strip()
            if is_youtube_url(src):
                vid = extract_youtube_video_id(src)
                return f"yt_{vid}" if vid else None

        if not src or src.lower().startswith(("rtsp://", "http://", "https://")):
            return None
        p = Path(src)
        try:
            if p.exists() and p.is_file():
                st = p.stat()
                sig = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"
                return f"file_{hashlib.sha1(sig.encode('utf-8')).hexdigest()[:16]}"
        except Exception:
            pass
        return None

    def path_for(self, video_key: str, model_fingerprint: str) -> Path:
        safe_v = re.sub(r"[^A-Za-z0-9_.-]+", "_", video_key)
        safe_m = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_fingerprint)
        return self.cache_dir / f"{safe_v}_{safe_m}.json.gz"

    def load(self, video_key: Optional[str], model_fingerprint: str) -> Optional[dict]:
        if not self.enabled or not video_key or not model_fingerprint:
            return None
        dest = self.path_for(video_key, model_fingerprint)
        if not dest.exists():
            return None
        try:
            with gzip.open(dest, "rt", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("model_fingerprint") != model_fingerprint:
                return None
            raw_frames = data.get("frames")
            if not isinstance(raw_frames, dict) or not raw_frames:
                return None
            data["frames"] = {int(k): v for k, v in raw_frames.items()}
            return data
        except Exception:
            return None

    def save(
        self,
        video_key: Optional[str],
        model_fingerprint: str,
        frames: Dict[int, dict],
        meta: Optional[dict] = None,
    ) -> bool:
        if not self.enabled or not video_key or not model_fingerprint or not frames:
            return False
        dest = self.path_for(video_key, model_fingerprint)
        payload = {
            "version": 1,
            "video_key": video_key,
            "model_fingerprint": model_fingerprint,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "frame_count": len(frames),
            "meta": meta or {},
            "frames": {str(k): v for k, v in sorted(frames.items())},
        }
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with self.lock:
                with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=5) as f:
                    json.dump(payload, f, separators=(",", ":"))
                os.replace(tmp, dest)
            return True
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            return False

    def get_stats(self) -> dict:
        files = []
        total_bytes = 0
        try:
            for p in sorted(self.cache_dir.glob("*.json.gz")):
                sz = p.stat().st_size
                total_bytes += sz
                files.append({"file": p.name, "size_bytes": sz})
        except Exception:
            pass
        return {
            "enabled": self.enabled,
            "cache_dir": str(self.cache_dir),
            "file_count": len(files),
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 3),
            "files": files,
        }

    def clear(self) -> dict:
        cleared = 0
        freed = 0
        with self.lock:
            for p in list(self.cache_dir.glob("*.json.gz")):
                try:
                    freed += p.stat().st_size
                    p.unlink(missing_ok=True)
                    cleared += 1
                except Exception:
                    pass
        return {"status": "cleared", "cleared_files": cleared, "freed_bytes": freed}


class _LatestFrameGrabber:
    """Decoupled reader thread for live streams (RTSP / YouTube Live) to avoid buffer lag."""

    def __init__(self, cap: cv2.VideoCapture, stop_event: threading.Event):
        self.cap = cap
        self.stop_event = stop_event
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_seq = 0
        self.eof = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self.stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok:
                with self.lock:
                    self.eof = True
                break
            with self.lock:
                self.latest_frame = frame
                self.frame_seq += 1

    def read_latest(self, last_seq: int, timeout: float = 2.0):
        deadline = time.time() + timeout
        while not self.stop_event.is_set():
            with self.lock:
                if self.frame_seq != last_seq and self.latest_frame is not None:
                    return True, self.latest_frame.copy(), self.frame_seq
                if self.eof:
                    return False, None, last_seq
            if time.time() >= deadline:
                return False, None, last_seq
            time.sleep(0.002)
        return False, None, last_seq

    def close(self):
        self.cap.release()


def resize_max_dim(frame: np.ndarray, max_dim: int = 960) -> np.ndarray:
    h, w = frame.shape[:2]
    m = max(h, w)
    if m > max_dim:
        scale = float(max_dim) / float(m)
        return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
    return frame


def _fit_crop_canvas(crop: np.ndarray, size: tuple[int, int] = (160, 220)) -> np.ndarray:
    cw, ch = size
    canvas = np.full((ch, cw, 3), (36, 29, 26), dtype=np.uint8)
    ih, iw = crop.shape[:2]
    if ih <= 0 or iw <= 0:
        return canvas
    scale = min(float(cw) / float(iw), float(ch) / float(ih))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    ox = (cw - nw) // 2
    oy = (ch - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _atomic_imwrite(path: Path, img: np.ndarray, quality: int = 85) -> bool:
    tmp = path.with_name(f".{path.stem}.{threading.get_ident()}.tmp.jpg")
    try:
        ok = cv2.imwrite(str(tmp), img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok and tmp.exists():
            os.replace(tmp, path)
            return True
    except Exception:
        pass
    try:
        tmp.unlink(missing_ok=True)
    except Exception:
        pass
    return False


class LiveStreamManager:
    """Single-slot person detection & pose stream with 960px MJPEG + per-track crop/pose snapshots."""

    def __init__(
        self,
        engine: PersonDetectionEngine,
        det_cache: Optional[DetectionResultCache] = None,
        yt_cache: Optional[YouTubeVideoCache] = None,
        slot_id: int = 0,
        on_person_cb=None,
        on_finish_cb=None,
        ppe_engine: Optional[PPEClassifierEngine] = None,
    ):
        self.engine = engine
        self.ppe_engine = ppe_engine or PPEClassifierEngine(engine.root)
        self.det_cache = det_cache
        self.yt_cache = yt_cache
        self.slot_id = int(slot_id)
        self.on_person_cb = on_person_cb
        self.on_finish_cb = on_finish_cb
        self.on_playback_end_cb = None

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.skip_event = threading.Event()
        self.skip_delta = 0
        self._manual_stop = False
        self._run_id = 0
        self._item_epoch = 0

        self.thread: Optional[threading.Thread] = None
        self.ai_thread: Optional[threading.Thread] = None
        self.io_thread: Optional[threading.Thread] = None

        self.running = False
        self.source = ""
        self.source_label = ""
        self.playlist: List[dict] = []
        self.playlist_index = 0
        self.playlist_title = ""
        self.current_item_title = ""
        self.is_live_stream = False
        self.loop = True

        self.ppe_config = PPEConfig.from_env()
        self.model_name = engine.default_model
        self.pose_enabled = True
        self.show_skeleton = os.getenv("SHOW_SKELETON", "false").strip().lower() in ("1", "true", "yes", "on")
        raw_hud = os.getenv("PPE_HUD_STYLE", "text").strip().lower()
        self.hud_style = "icons" if raw_hud == "icons" else "text"
        self.enabled_ppe: List[str] = list(self.ppe_config.enabled_ppe)
        self.tracker_enabled = os.getenv("TRACKER_ENABLED", "true").strip().lower() not in (
            "0", "false", "no", "off"
        )
        self.tracker_type = os.getenv("TRACKER_TYPE", "bytetrack").strip().lower()
        try:
            self.conf_threshold = max(0.05, min(0.95, float(os.getenv("DEFAULT_CONF", "0.35"))))
        except ValueError:
            self.conf_threshold = 0.35

        self.error = ""
        self.fps = 0.0
        self.ai_fps = 0.0
        self.det_ms = 0.0
        self.pose_ms = 0.0
        self.ppe_ms = 0.0
        self.inference_ms = 0.0
        self.backend = engine.active_backend
        self.ppe_backend = self.ppe_engine.active_backend
        self.frames_processed = 0
        self.ai_frames_processed = 0
        self.person_count = 0
        self.violation_count = 0
        self.unique_tracks: set = set()
        self.cache_hit = False
        self.stage = "idle"
        self.preprocess_pct = 0.0

        self.latest_jpeg: Optional[bytes] = None
        self.frame_seq = 0

        self.ppe_captures_dir = engine.root / "outputs" / "ppe_captures"
        self.ppe_captures_dir.mkdir(parents=True, exist_ok=True)
        self.captures_dir = self.ppe_captures_dir
        self._saved_files: deque = deque(maxlen=1800)
        self._track_records: Dict[tuple, dict] = {}
        self._untracked_seq = 0
        self._last_untracked_ts = 0.0
        self._last_emit_check_ts = 0.0

        self.tracked_persons: deque = deque(maxlen=150)
        self.recent_captures: deque = deque(maxlen=120)
        self.total_persons_today = 0

        self._ppe_eval = PPEStreamEvaluator(self.ppe_engine, engine.root, config=self.ppe_config)
        self._tracker: Optional[PersonTracker] = None
        self._tracker_reset = False
        self._ai_lock = threading.Lock()
        self._ai_wake = threading.Event()
        self._ai_pending_frame = None
        self._ai_pending_seq = 0
        self._ai_pending_vframe_idx = -1
        self._ai_pending_vkey: Optional[str] = None
        self._ai_pending_fp: str = ""
        self._overlay_boxes: List[List[Any]] = []
        self._overlay_kps: List[Any] = []
        self._overlay_ppe: Dict[int, dict] = {}
        self._overlay_ts = 0.0
        self._io_queue: queue.Queue = queue.Queue(maxsize=48)

        self._rec_lock = threading.Lock()
        self._active_vkey: Optional[str] = None
        self._active_fp: str = ""
        self._recording_frames: Dict[int, dict] = {}

    def start(
        self,
        source: str,
        source_label: str = "",
        model_name: Optional[str] = None,
        pose_enabled: Optional[bool] = None,
        tracker_enabled: Optional[bool] = None,
        tracker_type: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        loop: bool = True,
        playlist: Optional[List[dict]] = None,
        playlist_title: str = "",
        is_live_stream: bool = False,
        enabled_ppe: Optional[List[str]] = None,
        show_skeleton: Optional[bool] = None,
        hud_style: Optional[str] = None,
    ) -> dict:
        self.stop()
        items = playlist if playlist else [
            {
                "url": source.strip(),
                "direct_url": None if is_youtube_url(source) else source.strip(),
                "title": source_label.strip() or Path(source.strip()).name or source.strip(),
                "is_live": is_live_stream,
                "is_youtube": is_youtube_url(source),
            }
        ]
        with self.lock:
            self._run_id += 1
            self._item_epoch = 0
            self._manual_stop = False
            self.stop_event.clear()
            self.skip_event.clear()
            self.skip_delta = 0
            self.running = True
            self.source = source.strip()
            self.playlist = list(items)
            self.playlist_index = 0
            self.playlist_title = playlist_title or (source_label if len(items) > 1 else "")
            self.current_item_title = items[0].get("title", source_label)
            self.source_label = self.current_item_title
            self.is_live_stream = bool(is_live_stream)
            if model_name and model_name in self.engine.allowed_models:
                self.model_name = model_name
            self.pose_enabled = True
            if show_skeleton is not None:
                self.show_skeleton = bool(show_skeleton)
            if hud_style in ("text", "icons"):
                self.hud_style = hud_style
            if enabled_ppe is not None:
                self.enabled_ppe = list(sanitize_enabled_ppe(enabled_ppe, self.enabled_ppe))
            if tracker_enabled is not None:
                self.tracker_enabled = bool(tracker_enabled)
            if tracker_type in ("bytetrack", "botsort"):
                self.tracker_type = tracker_type
            if conf_threshold is not None:
                self.conf_threshold = max(0.05, min(0.95, float(conf_threshold)))
            self.loop = bool(loop)
            self.error = ""
            self.fps = 0.0
            self.ai_fps = 0.0
            self.det_ms = 0.0
            self.pose_ms = 0.0
            self.ppe_ms = 0.0
            self.inference_ms = 0.0
            self.backend = self.engine.backend_for_model(self.model_name, True)
            self.ppe_backend = self.ppe_engine.active_backend
            self.frames_processed = 0
            self.ai_frames_processed = 0
            self.person_count = 0
            self.violation_count = 0
            self.unique_tracks = set()
            self.cache_hit = False
            self.stage = "starting"
            self.preprocess_pct = 0.0
            self.latest_jpeg = None
            self.frame_seq = 0
            self._overlay_boxes = []
            self._overlay_kps = []
            self._overlay_ppe = {}
            self._overlay_ts = 0.0
            self._track_records.clear()
            self._ppe_eval.reset()
            self._tracker = PersonTracker(tracker_type=self.tracker_type, enabled=self.tracker_enabled)
            self._tracker_reset = False

        with self._ai_lock:
            self._ai_pending_frame = None
            self._ai_pending_seq = 0
            self._ai_pending_vframe_idx = -1
            self._ai_pending_vkey = None
            self._ai_pending_fp = ""
        with self._rec_lock:
            self._active_vkey = None
            self._active_fp = ""
            self._recording_frames.clear()
        self._ai_wake.clear()
        while not self._io_queue.empty():
            try:
                self._io_queue.get_nowait()
            except Exception:
                break

        self.io_thread = threading.Thread(target=self._io_worker, daemon=True)
        self.ai_thread = threading.Thread(target=self._ai_worker, daemon=True)
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.io_thread.start()
        self.ai_thread.start()
        self.thread.start()
        return self.get_status()

    def stop(self):
        with self.lock:
            self._manual_stop = True
        self.stop_event.set()
        self.skip_event.set()
        self._ai_wake.set()
        cur = threading.current_thread()
        for t in (self.thread, self.ai_thread, self.io_thread):
            if t is not None and t.is_alive() and t is not cur:
                t.join(timeout=2.5)
        with self.lock:
            self.running = False
            self.stage = "idle"
            self.preprocess_pct = 0.0
            self._overlay_boxes = []
            self._overlay_kps = []

    def skip(self, delta: int = 1) -> dict:
        with self.lock:
            if not self.running or len(self.playlist) <= 1:
                return {"skipped": False}
            self.skip_delta = delta
            self.skip_event.set()
            return {"skipped": True, "delta": delta}

    def update_config(
        self,
        model_name: Optional[str] = None,
        pose_enabled: Optional[bool] = None,
        tracker_enabled: Optional[bool] = None,
        tracker_type: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        loop: Optional[bool] = None,
        enabled_ppe: Optional[List[str]] = None,
        show_skeleton: Optional[bool] = None,
        hud_style: Optional[str] = None,
    ) -> dict:
        with self.lock:
            reset_trk = False
            if model_name is not None and model_name in self.engine.allowed_models:
                self.model_name = model_name
            self.pose_enabled = True
            if show_skeleton is not None:
                self.show_skeleton = bool(show_skeleton)
            if hud_style in ("text", "icons"):
                self.hud_style = hud_style
            if hud_style in ("text", "icons"):
                self.hud_style = hud_style
            if enabled_ppe is not None:
                self.enabled_ppe = list(sanitize_enabled_ppe(enabled_ppe, self.enabled_ppe))
            if tracker_enabled is not None and bool(tracker_enabled) != self.tracker_enabled:
                self.tracker_enabled = bool(tracker_enabled)
                reset_trk = True
            if tracker_type in ("bytetrack", "botsort") and tracker_type != self.tracker_type:
                self.tracker_type = tracker_type
                reset_trk = True
            if conf_threshold is not None:
                self.conf_threshold = max(0.05, min(0.95, float(conf_threshold)))
            if loop is not None:
                self.loop = bool(loop)
            self.backend = self.engine.backend_for_model(self.model_name, True)
            if reset_trk and self.running:
                self._tracker = PersonTracker(tracker_type=self.tracker_type, enabled=self.tracker_enabled)
                self._tracker_reset = True
                self._ppe_eval.reset()
        return self.get_status()

    def _current_fingerprint(self) -> str:
        with self.lock:
            be = self.engine.backend_for_model(self.model_name, True)
            return DetectionResultCache.make_model_fingerprint(
                model_name=self.model_name,
                pose_enabled=True,
                tracker_enabled=self.tracker_enabled,
                tracker_type=self.tracker_type,
                conf_threshold=self.conf_threshold,
                runtime_backend=be,
            )

    def _open_item(self, item: dict):
        direct_url = item.get("direct_url")
        title = item.get("title") or item.get("url", "")
        is_live = bool(item.get("is_live", False))

        if item.get("is_youtube") and self.yt_cache is not None:
            cached = self.yt_cache.get_cached_path(item.get("url", ""))
            if not cached:
                with self.lock:
                    self.stage = "downloading"
                    self.preprocess_pct = 0.0
                cached = self.yt_cache.download_sync(item.get("url", ""))
            if cached:
                item["local_path"] = cached
                cap = cv2.VideoCapture(cached)
                if cap.isOpened():
                    return cap, title, False, ""

        if not direct_url and item.get("is_youtube"):
            try:
                direct_url, resolved_label, is_live = resolve_youtube_url(item["url"])
                title = resolved_label
                item["direct_url"] = direct_url
                item["title"] = title
                item["is_live"] = is_live
            except Exception as exc:
                return None, title, is_live, f"Download failed: {exc}"

        if not direct_url:
            return None, title, is_live, f"No stream URL for {title}"

        is_rtsp = str(direct_url).lower().startswith("rtsp://")
        if not is_rtsp and Path(str(direct_url)).is_file():
            item["local_path"] = str(direct_url)
        cap = cv2.VideoCapture(direct_url)
        if not cap.isOpened():
            return None, title, is_live, f"Unable to open stream/video: {title}"
        return cap, title, (is_live or is_rtsp), ""

    def _consider_snapshots(
        self,
        frame: np.ndarray,
        boxes: List[List[Any]],
        kps: List[Any],
        cam_title: str,
        model_name: str,
        backend: str,
        det_ms: float,
        pose_ms: float,
        run_id: int,
        epoch: int,
        ppe_tracks: Optional[Dict[int, dict]] = None,
        ppe_ms: float = 0.0,
        ppe_backend: str = "",
        enabled_ppe: Optional[List[str]] = None,
    ) -> None:
        if not boxes:
            return
        now = time.time()
        jobs = []
        active_ppe = list(enabled_ppe or self.enabled_ppe)
        with self.lock:
            for idx, b in enumerate(boxes):
                x1, y1, x2, y2, conf = float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])
                tid = b[5] if len(b) > 5 else None
                kp = kps[idx] if idx < len(kps) else None
                vis_kp = sum(1 for p in kp if len(p) >= 3 and float(p[2]) >= 0.25) if (kp is not None and len(kp) > 0) else 0
                bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                snap_q = conf + 0.03 * vis_kp + 0.0005 * min(400.0, max(bw, bh))
                ppe_info = ppe_tracks.get(int(tid)) if (ppe_tracks and tid is not None) else None
                ov_status = ppe_info["overall_status"] if ppe_info else "pooling"
                vkeys = tuple(ppe_info["violated_keys"]) if ppe_info else ()

                if tid is None:
                    if now - self._last_untracked_ts < 1.25:
                        continue
                    self._last_untracked_ts = now
                    self._untracked_seq += 1
                    synth_id = f"u{self._untracked_seq}"
                    rec_id = f"p_{self.slot_id}_{run_id}_{epoch}_{synth_id}"
                    jobs.append((
                        frame.copy(), b, kp, vis_kp, rec_id, synth_id, 1, False, False,
                        cam_title, model_name, backend, det_ms, pose_ms, ppe_info, ppe_ms, ppe_backend, active_ppe,
                    ))
                    continue

                tkey = (epoch, int(tid))
                existing = self._track_records.get(tkey)
                if existing is None:
                    rec_id = f"p_{self.slot_id}_{run_id}_{epoch}_{int(tid)}"
                    self._track_records[tkey] = {
                        "id": rec_id,
                        "rev": 1,
                        "best_q": snap_q,
                        "best_kp": vis_kp,
                        "upgrades": 0,
                        "last_ts": now,
                        "last_ov": ov_status,
                        "last_vkeys": vkeys,
                    }
                    jobs.append((
                        frame.copy(), b, kp, vis_kp, rec_id, int(tid), 1, False, ov_status in ("violation", "improper"),
                        cam_title, model_name, backend, det_ms, pose_ms, ppe_info, ppe_ms, ppe_backend, active_ppe,
                    ))
                else:
                    state_changed = (ov_status != existing.get("last_ov")) or (vkeys != existing.get("last_vkeys"))
                    quality_improved = (
                        existing["upgrades"] < 6
                        and (now - existing["last_ts"]) >= 0.50
                        and (snap_q > existing["best_q"] + 0.08 or vis_kp > existing["best_kp"] + 2)
                    )
                    if state_changed or quality_improved:
                        existing["best_q"] = max(existing["best_q"], snap_q)
                        existing["best_kp"] = max(existing["best_kp"], vis_kp)
                        existing["rev"] += 1
                        if quality_improved and not state_changed:
                            existing["upgrades"] += 1
                        existing["last_ts"] = now
                        existing["last_ov"] = ov_status
                        existing["last_vkeys"] = vkeys
                        bump_top = bool(state_changed and ov_status in ("violation", "improper"))
                        jobs.append((
                            frame.copy(), b, kp, vis_kp, existing["id"], int(tid), existing["rev"], True, bump_top,
                            cam_title, model_name, backend, det_ms, pose_ms, ppe_info, ppe_ms, ppe_backend, active_ppe,
                        ))

        for job in jobs:
            if self._io_queue.full():
                try:
                    self._io_queue.get_nowait()
                except Exception:
                    pass
            try:
                self._io_queue.put_nowait(job)
            except Exception:
                pass

    def _io_worker(self):
        while not self.stop_event.is_set():
            try:
                job = self._io_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            (
                frame, b, kp, vis_kp, rec_id, tid, rev, is_upgrade, bump_top,
                cam_title, model_name, backend, det_ms, pose_ms, ppe_info, ppe_ms, ppe_backend, active_ppe,
            ) = job
            try:
                fh, fw = frame.shape[:2]
                x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                conf = float(b[4])
                bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
                px, py = bw * 0.12, bh * 0.08
                cx1 = max(0, int(x1 - px))
                cy1 = max(0, int(y1 - py))
                cx2 = min(fw, int(x2 + px))
                cy2 = min(fh, int(y2 + py))
                if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
                    continue

                crop_img = _fit_crop_canvas(frame[cy1:cy2, cx1:cx2], (160, 220))
                pose_img = render_pose_canvas(b, kp, canvas_size=(160, 220), kp_conf_thresh=0.25)
                pano_img = frame.copy()
                draw_ppe_hud_overlay(
                    pano_img,
                    [b],
                    {int(tid): ppe_info} if (ppe_info and isinstance(tid, int)) else {},
                    active_ppe,
                    keypoints=[kp] if (kp is not None and len(kp) > 0) else None,
                    draw_skeleton=False,
                    hud_style=self.hud_style,
                )

                crop_path = self.captures_dir / f"crop_{rec_id}.jpg"
                pose_path = self.captures_dir / f"pose_{rec_id}.jpg"
                pano_path = self.captures_dir / f"pano_{rec_id}.jpg"
                if not (_atomic_imwrite(crop_path, crop_img) and _atomic_imwrite(pose_path, pose_img) and _atomic_imwrite(pano_path, pano_img, quality=82)):
                    continue

                part_files: List[Path] = []
                ppe_crop_urls: Dict[str, str] = {}
                last_crops = (ppe_info or {}).get("last_crops") or {}
                url_base = f"/outputs/{self.captures_dir.name}"
                if last_crops:
                    for k in PPE_KEYS:
                        items_k = last_crops.get(k) or []
                        if not items_k:
                            continue
                        part_img = compose_part_crop([item[0] for item in items_k], size=(140, 140))
                        part_path = self.captures_dir / f"part_{rec_id}_{k}.jpg"
                        if _atomic_imwrite(part_path, part_img, quality=86):
                            part_files.append(part_path)
                            ppe_crop_urls[k] = f"{url_base}/{part_path.name}?v={rev}"
                elif ppe_info is not None:
                    reg = extract_region_crops(frame, (x1, y1, x2, y2), kp)
                    for k in PPE_KEYS:
                        c = reg.get(k)
                        if c is None:
                            continue
                        imgs_k = c if isinstance(c, list) else [c]
                        part_img = compose_part_crop(imgs_k, size=(140, 140))
                        part_path = self.captures_dir / f"part_{rec_id}_{k}.jpg"
                        if _atomic_imwrite(part_path, part_img, quality=86):
                            part_files.append(part_path)
                            ppe_crop_urls[k] = f"{url_base}/{part_path.name}?v={rev}"

                for fpath in (crop_path, pose_path, pano_path, *part_files):
                    if fpath not in self._saved_files:
                        if len(self._saved_files) >= self._saved_files.maxlen:
                            old = self._saved_files.popleft()
                            try:
                                old.unlink(missing_ok=True)
                            except Exception:
                                pass
                        self._saved_files.append(fpath)

                ov_status = (ppe_info or {}).get("overall_status", "pooling")
                is_viol = bool((ppe_info or {}).get("is_violation", False))
                violated_ppe = dict((ppe_info or {}).get("violated_ppe") or {})
                violated_keys = list((ppe_info or {}).get("violated_keys") or [])
                ppe_status = dict((ppe_info or {}).get("ppe_status") or {k: ("pooling" if k in active_ppe else "disabled") for k in PPE_KEYS})
                ppe_scores = dict((ppe_info or {}).get("ppe_scores") or {})
                ppe_raw = dict((ppe_info or {}).get("ppe_raw") or {})
                primary_key = (ppe_info or {}).get("primary_violation_key")
                primary_url = ppe_crop_urls.get(primary_key, "") if primary_key else ""
                if not primary_url and ppe_crop_urls:
                    first_k = next((k for k in active_ppe if k in ppe_crop_urls), next(iter(ppe_crop_urls)))
                    primary_url = ppe_crop_urls.get(first_k, "")

                now_iso = datetime.now(timezone.utc).isoformat()
                time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                entry = {
                    "id": rec_id,
                    "rev": rev,
                    "slot_id": self.slot_id,
                    "track_id": tid,
                    "camera": cam_title,
                    "time_str": time_str,
                    "timestamp": now_iso,
                    "dwell_sec": round(float((ppe_info or {}).get("dwell_sec") or 0.0), 1),
                    "conf": round(conf, 4),
                    "conf_pct": round(conf * 100.0, 1),
                    "vis_keypoints": int(vis_kp),
                    "total_keypoints": 17,
                    "has_pose": bool(vis_kp > 0),
                    "overall_status": ov_status,
                    "is_violation": is_viol,
                    "violation_count": len(violated_keys),
                    "violated_ppe": violated_ppe,
                    "violated_keys": violated_keys,
                    "ppe_status": ppe_status,
                    "ppe_scores": ppe_scores,
                    "ppe_raw": ppe_raw,
                    "ppe_crop_urls": ppe_crop_urls,
                    "primary_violation_key": primary_key,
                    "primary_violation_crop_url": primary_url,
                    "enabled_ppe": list(active_ppe),
                    "model_name": model_name,
                    "backend": backend,
                    "ppe_backend": ppe_backend or self.ppe_backend,
                    "det_ms": round(float(det_ms), 2),
                    "pose_ms": round(float(pose_ms), 2),
                    "ppe_ms": round(float(ppe_ms), 2),
                    "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                    "crop_url": f"{url_base}/{crop_path.name}?v={rev}",
                    "pose_url": f"{url_base}/{pose_path.name}?v={rev}",
                    "pano_url": f"{url_base}/{pano_path.name}?v={rev}",
                }

                with self.lock:
                    if not is_upgrade:
                        self.total_persons_today += 1
                    _upsert_deque(self.tracked_persons, entry, bump_top=bump_top)
                    _upsert_deque(self.recent_captures, entry, bump_top=False)

                if self.on_person_cb is not None:
                    try:
                        self.on_person_cb(entry, is_upgrade, bump_top)
                    except TypeError:
                        self.on_person_cb(entry, is_upgrade)
            except Exception:
                log.exception("slot %s: person snapshot I/O failed", self.slot_id)

    def _worker(self):
        fps_start = time.time()
        fps_count = 0
        finish_reason = "eof"
        consecutive_failures = 0
        with self.lock:
            my_run_id = self._run_id

        try:
            while not self.stop_event.is_set():
                with self.lock:
                    if not self.playlist:
                        break
                    idx = self.playlist_index
                    item = self.playlist[idx]
                    total_items = len(self.playlist)

                self.skip_event.clear()
                cap, item_title, is_live, err = self._open_item(item)
                if cap is None:
                    consecutive_failures += 1
                    with self.lock:
                        self.error = err
                    if total_items > 1 and consecutive_failures < total_items:
                        with self.lock:
                            self.playlist_index = (idx + 1) % total_items
                        continue
                    finish_reason = "error"
                    break

                consecutive_failures = 0
                cam_title_clean = (item_title or f"CAM-{self.slot_id + 1}").strip()
                if cam_title_clean.startswith("YouTube: "):
                    cam_title_clean = cam_title_clean[len("YouTube: "):].strip()

                with self.lock:
                    self._item_epoch += 1
                    cur_epoch = self._item_epoch
                    self._track_records.clear()
                    self._ppe_eval.reset()
                    self.error = ""
                    self.current_item_title = item_title
                    self.is_live_stream = is_live
                    self.source_label = f"[{idx + 1}/{total_items}] {cam_title_clean}" if total_items > 1 else cam_title_clean
                    self._tracker_reset = True

                raw_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                if raw_fps < 5.0 or raw_fps > 60.0:
                    raw_fps = 25.0
                frame_interval = 1.0 / min(30.0, max(15.0, float(raw_fps)))

                grabber = _LatestFrameGrabber(cap, self.stop_event) if is_live else None
                last_seq = -1

                vkey = None if (is_live or self.det_cache is None) else DetectionResultCache.make_video_key(item)
                fp = self._current_fingerprint() if vkey else ""
                cached_doc = self.det_cache.load(vkey, fp) if (vkey and self.det_cache) else None
                has_ppe_cache = bool(cached_doc and (cached_doc.get("meta") or {}).get("ppe_preprocessed"))

                local_path_str = item.get("local_path") or ("" if is_live else item.get("direct_url") or "")
                if not has_ppe_cache and not is_live and vkey and local_path_str and Path(local_path_str).is_file():
                    cap.release()
                    with self.lock:
                        self.stage = "preprocessing"
                        self.preprocess_pct = 0.0
                        m_name_prep = self.model_name
                        trk_en_prep = self.tracker_enabled
                        trk_type_prep = self.tracker_type
                        conf_prep = self.conf_threshold
                        ppe_cfg_prep = self.ppe_config
                    prep_stop = threading.Event()

                    def _prep_cb(_done: int, _total: int, pct: float):
                        with self.lock:
                            self.preprocess_pct = float(pct)
                        if self.stop_event.is_set() or self.skip_event.is_set():
                            prep_stop.set()

                    if not (self.stop_event.is_set() or self.skip_event.is_set()):
                        preprocess_video_ppe(
                            video_path=Path(local_path_str),
                            video_key=vkey,
                            engine=self.engine,
                            ppe_engine=self.ppe_engine,
                            det_cache=self.det_cache,
                            model_name=m_name_prep,
                            tracker_enabled=trk_en_prep,
                            tracker_type=trk_type_prep,
                            conf_threshold=conf_prep,
                            config=ppe_cfg_prep,
                            progress_cb=_prep_cb,
                            stop_event=prep_stop,
                        )
                    if self.stop_event.is_set() or self.skip_event.is_set():
                        break
                    cached_doc = self.det_cache.load(vkey, fp)
                    cap = cv2.VideoCapture(local_path_str)
                    if not cap.isOpened():
                        finish_reason = "error"
                        with self.lock:
                            self.error = f"Unable to reopen local video: {cam_title_clean}"
                        break

                loaded_frames: Optional[Dict[int, dict]] = cached_doc["frames"] if cached_doc else None
                cached_ppe_be = str(((cached_doc or {}).get("meta") or {}).get("ppe_backend") or self.ppe_engine.active_backend)
                last_ev_ts: Dict[int, float] = {}
                first_seen_ts: Dict[int, float] = {}

                with self._rec_lock:
                    self._active_vkey = None if loaded_frames is not None else vkey
                    self._active_fp = "" if loaded_frames is not None else fp
                    self._recording_frames.clear()
                with self.lock:
                    self.stage = "playing"
                    self.preprocess_pct = 100.0 if loaded_frames is not None else 0.0
                    self.cache_hit = loaded_frames is not None
                    self._overlay_boxes = []
                    self._overlay_kps = []
                    self._overlay_ppe = {}

                vframe_idx = 0
                try:
                    while not self.stop_event.is_set() and not self.skip_event.is_set():
                        loop_t0 = time.perf_counter()
                        if grabber is not None:
                            ok, raw_frame, last_seq = grabber.read_latest(last_seq)
                        else:
                            ok, raw_frame = cap.read()
                        if not ok or raw_frame is None:
                            break

                        frame = resize_max_dim(raw_frame, 960)
                        cur_idx = vframe_idx
                        vframe_idx += 1

                        if loaded_frames is not None and (cur_idx % 20 == 0):
                            new_fp = self._current_fingerprint()
                            if new_fp != fp:
                                loaded_frames = None
                                fp = new_fp
                                with self._rec_lock:
                                    self._active_vkey = vkey
                                    self._active_fp = fp
                                    self._recording_frames.clear()
                                with self.lock:
                                    self.cache_hit = False

                        ppe_tracks: Dict[int, dict] = {}
                        with self.lock:
                            enabled_ppe_snap = list(self.enabled_ppe)
                            show_skel_snap = bool(self.show_skeleton)
                            hud_style_snap = str(self.hud_style)

                        if loaded_frames is not None:
                            rec = loaded_frames.get(cur_idx)
                            if rec is not None:
                                boxes = rec.get("boxes") or []
                                kps = rec.get("keypoints") or []
                                ts_sec = float(cur_idx) / float(raw_fps)
                                if "ppe_tracks" in rec:
                                    raw_tracks = rec.get("ppe_tracks") or {}
                                    ppe_tracks = {}
                                    for tid_s, tdata in raw_tracks.items():
                                        tid_int = int(tid_s)
                                        if tid_int not in first_seen_ts:
                                            first_seen_ts[tid_int] = ts_sec
                                        summary = recompute_track_summary_for_rules(
                                            tdata, enabled_ppe=enabled_ppe_snap, track_id=tid_int
                                        )
                                        summary["dwell_sec"] = round(max(0.0, ts_sec - first_seen_ts[tid_int]), 1)
                                        ppe_tracks[tid_int] = summary
                                    ppe_ms_val = float(rec.get("ppe_ms", 0.0))
                                    ppe_be_val = cached_ppe_be
                                    # Emit Stage 3 JSONL event once per Track ID cooldown during playback
                                    for b_idx, b in enumerate(boxes):
                                        tid = b[5] if len(b) > 5 else None
                                        if tid is None:
                                            continue
                                        tid_int = int(tid)
                                        tinfo = ppe_tracks.get(tid_int)
                                        if (
                                            tinfo
                                            and tinfo.get("is_violation")
                                            and (ts_sec - last_ev_ts.get(tid_int, -1e9)) >= self.ppe_config.cooldown_sec
                                        ):
                                            last_ev_ts[tid_int] = ts_sec
                                            kp_b = kps[b_idx] if b_idx < len(kps) else None
                                            emit_preprocessed_violation_event(
                                                self.engine.root,
                                                frame,
                                                b,
                                                kp_b,
                                                tinfo,
                                                frame_idx=cur_idx,
                                                ts_sec=ts_sec,
                                                cam_title=cam_title_clean,
                                                slot_id=self.slot_id,
                                                webhook_url=self.ppe_config.webhook_url,
                                            )
                                else:
                                    ppe_res = self._ppe_eval.evaluate_frame(
                                        frame,
                                        boxes,
                                        kps,
                                        frame_idx=cur_idx,
                                        ts_sec=ts_sec,
                                        cam_title=cam_title_clean,
                                        slot_id=self.slot_id,
                                        enabled_ppe=enabled_ppe_snap,
                                    )
                                    ppe_tracks = ppe_res["tracks"]
                                    for tid_int, summary in ppe_tracks.items():
                                        if tid_int not in first_seen_ts:
                                            first_seen_ts[tid_int] = ts_sec
                                        summary["dwell_sec"] = round(max(0.0, ts_sec - first_seen_ts[tid_int]), 1)
                                    ppe_ms_val = float(ppe_res["ppe_ms"])
                                    ppe_be_val = str(ppe_res["ppe_backend"])

                                with self.lock:
                                    self.det_ms = float(rec.get("det_ms", 0.0))
                                    self.pose_ms = float(rec.get("pose_ms", 0.0))
                                    self.ppe_ms = ppe_ms_val
                                    self.ppe_backend = ppe_be_val
                                    self.inference_ms = round(self.det_ms + self.pose_ms + self.ppe_ms, 2)
                                    self.person_count = len(boxes)
                                    self.violation_count = sum(1 for t in ppe_tracks.values() if t.get("is_violation"))
                                    for b in boxes:
                                        if len(b) > 5 and b[5] is not None:
                                            self.unique_tracks.add(int(b[5]))
                                    self._overlay_boxes = boxes
                                    self._overlay_kps = kps
                                    self._overlay_ppe = ppe_tracks
                                    self._overlay_ts = time.time()
                                    m_name = self.model_name
                                    be_name = self.backend
                                    d_ms, p_ms = self.det_ms, self.pose_ms
                                if boxes:
                                    self._consider_snapshots(
                                        frame,
                                        boxes,
                                        kps,
                                        cam_title_clean,
                                        m_name,
                                        be_name,
                                        d_ms,
                                        p_ms,
                                        my_run_id,
                                        cur_epoch,
                                        ppe_tracks=ppe_tracks,
                                        ppe_ms=ppe_ms_val,
                                        ppe_backend=ppe_be_val,
                                        enabled_ppe=enabled_ppe_snap,
                                    )
                            else:
                                boxes, kps = [], []
                        else:
                            with self._ai_lock:
                                self._ai_pending_frame = frame
                                self._ai_pending_vframe_idx = cur_idx
                                self._ai_pending_vkey = vkey
                                self._ai_pending_fp = self._current_fingerprint() if vkey else ""
                                self._ai_pending_seq += 1
                            self._ai_wake.set()

                            ttl = 0.35 if is_live else 1.0
                            with self.lock:
                                if (time.time() - self._overlay_ts) <= ttl:
                                    boxes = list(self._overlay_boxes)
                                    kps = list(self._overlay_kps)
                                    ppe_tracks = dict(self._overlay_ppe)
                                else:
                                    boxes, kps = [], []
                                    ppe_tracks = {}

                        disp = frame.copy() if boxes else frame
                        if boxes:
                            draw_ppe_hud_overlay(
                                disp,
                                boxes,
                                ppe_tracks,
                                enabled_ppe=enabled_ppe_snap,
                                keypoints=kps,
                                draw_skeleton=show_skel_snap,
                                hud_style=hud_style_snap,
                            )
                        ok_enc, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                        jpeg = buf.tobytes() if ok_enc else None

                        fps_count += 1
                        dt = time.time() - fps_start
                        cur_fps = None
                        if dt >= 1.0:
                            cur_fps = fps_count / dt
                            fps_start = time.time()
                            fps_count = 0

                        with self.lock:
                            self.frames_processed += 1
                            if cur_fps is not None:
                                self.fps = round(cur_fps, 1)
                            if jpeg is not None:
                                self.latest_jpeg = jpeg
                                self.frame_seq += 1

                        if not is_live:
                            rem = frame_interval - (time.perf_counter() - loop_t0)
                            if rem > 0.001:
                                time.sleep(rem)
                finally:
                    snap = {}
                    snap_fp = ""
                    if loaded_frames is None and vkey and self.det_cache:
                        with self._rec_lock:
                            if self._active_vkey == vkey:
                                snap = dict(self._recording_frames)
                                snap_fp = self._active_fp
                            self._active_vkey = None
                            self._active_fp = ""
                            self._recording_frames.clear()
                    if grabber is not None:
                        grabber.close()
                    else:
                        cap.release()
                    if len(snap) >= 5 and snap_fp and self.det_cache:
                        self.det_cache.save(
                            vkey,
                            snap_fp,
                            snap,
                            meta={"source": cam_title_clean, "total_frames": vframe_idx},
                        )

                if self.stop_event.is_set():
                    break
                with self.lock:
                    if self.skip_event.is_set():
                        delta = self.skip_delta or 1
                        self.skip_delta = 0
                        self.playlist_index = (idx + delta) % total_items
                    elif idx + 1 < total_items:
                        self.playlist_index = idx + 1
                    elif self.loop and not is_live:
                        self.playlist_index = 0
                    else:
                        break
        except Exception as exc:
            finish_reason = "error"
            log.exception("slot %s: stream worker error", self.slot_id)
            with self.lock:
                self.error = str(exc)
        finally:
            self.stop_event.set()
            self._ai_wake.set()
            with self.lock:
                self.running = False
                self.stage = "idle"
                was_manual = self._manual_stop
                is_cur = self._run_id == my_run_id
                err_msg = self.error
            if is_cur and self.on_playback_end_cb is not None:
                try:
                    self.on_playback_end_cb(self.slot_id)
                except Exception:
                    pass
            if not was_manual and is_cur and self.on_finish_cb is not None:
                try:
                    self.on_finish_cb(self.slot_id, finish_reason, err_msg)
                except Exception:
                    pass

    def _ai_worker(self):
        last_seq = 0
        eval_seq = 0
        ai_start = time.time()
        ai_count = 0
        while not self.stop_event.is_set():
            self._ai_wake.wait(timeout=0.15)
            self._ai_wake.clear()
            if self.stop_event.is_set():
                break

            with self._ai_lock:
                if self._ai_pending_seq == last_seq or self._ai_pending_frame is None:
                    continue
                frame = self._ai_pending_frame.copy()
                vframe_idx = self._ai_pending_vframe_idx
                vkey = self._ai_pending_vkey
                fp = self._ai_pending_fp
                last_seq = self._ai_pending_seq

            try:
                with self.lock:
                    model_name = self.model_name
                    enabled_ppe = list(self.enabled_ppe)
                    conf_thresh = self.conf_threshold
                    tracker = self._tracker
                    run_id = self._run_id
                    epoch = self._item_epoch
                    cam_title = self.source_label or f"CAM-{self.slot_id + 1}"
                    if self._tracker_reset and tracker is not None:
                        tracker.reset()
                        self._tracker_reset = False

                res = self.engine.infer(frame, model_name=model_name, pose=True, conf_thresh=conf_thresh)
                boxes = res["boxes"]
                kps = res["keypoints"]
                if tracker is not None:
                    boxes, kps = tracker.update(boxes, kps, frame)

                if vkey and vframe_idx >= 0 and fp:
                    rec = {
                        "frame_idx": vframe_idx,
                        "det_ms": res["det_ms"],
                        "pose_ms": res["pose_ms"],
                        "inference_ms": res["inference_ms"],
                        "boxes": boxes,
                        "keypoints": kps,
                    }
                    with self._rec_lock:
                        if self._active_vkey == vkey and self._active_fp == fp:
                            self._recording_frames[vframe_idx] = rec

                eval_idx = vframe_idx if vframe_idx >= 0 else eval_seq
                eval_seq += 1
                ppe_res = self._ppe_eval.evaluate_frame(
                    frame,
                    boxes,
                    kps,
                    frame_idx=eval_idx,
                    ts_sec=time.monotonic(),
                    cam_title=cam_title,
                    slot_id=self.slot_id,
                    enabled_ppe=enabled_ppe,
                )
                ppe_tracks = ppe_res["tracks"]

                ai_count += 1
                dt = time.time() - ai_start
                cur_ai_fps = None
                if dt >= 1.0:
                    cur_ai_fps = round(ai_count / dt, 1)
                    ai_start = time.time()
                    ai_count = 0

                with self.lock:
                    self.ai_frames_processed += 1
                    if cur_ai_fps is not None:
                        self.ai_fps = cur_ai_fps
                    self.det_ms = res["det_ms"]
                    self.pose_ms = res["pose_ms"]
                    self.ppe_ms = ppe_res["ppe_ms"]
                    self.ppe_backend = ppe_res["ppe_backend"]
                    self.inference_ms = round(float(res["det_ms"]) + float(res["pose_ms"]) + float(ppe_res["ppe_ms"]), 2)
                    self.backend = res["backend"]
                    self.person_count = len(boxes)
                    self.violation_count = sum(1 for t in ppe_tracks.values() if t.get("is_violation"))
                    for b in boxes:
                        if len(b) > 5 and b[5] is not None:
                            self.unique_tracks.add(int(b[5]))
                    self._overlay_boxes = boxes
                    self._overlay_kps = kps
                    self._overlay_ppe = ppe_tracks
                    self._overlay_ts = time.time()

                if boxes:
                    self._consider_snapshots(
                        frame,
                        boxes,
                        kps,
                        cam_title,
                        model_name,
                        res["backend"],
                        res["det_ms"],
                        res["pose_ms"],
                        run_id,
                        epoch,
                        ppe_tracks=ppe_tracks,
                        ppe_ms=ppe_res["ppe_ms"],
                        ppe_backend=ppe_res["ppe_backend"],
                        enabled_ppe=enabled_ppe,
                    )
            except Exception as exc:
                log.exception("slot %s: AI worker failed", self.slot_id)
                with self.lock:
                    self.error = str(exc)

    def get_status(self) -> dict:
        with self.lock:
            return {
                "slot_id": self.slot_id,
                "running": self.running,
                "source": self.source,
                "source_label": self.source_label,
                "display_title": self.source_label or f"CAM-{self.slot_id + 1}",
                "playlist_title": self.playlist_title,
                "playlist_total": len(self.playlist),
                "playlist_index": self.playlist_index + 1 if self.playlist else 0,
                "is_live_stream": self.is_live_stream,
                "loop": self.loop,
                "model_name": self.model_name,
                "pose_enabled": True,
                "show_skeleton": self.show_skeleton,
                "hud_style": self.hud_style,
                "enabled_ppe": list(self.enabled_ppe),
                "tracker_enabled": self.tracker_enabled,
                "tracker_type": self.tracker_type,
                "conf_threshold": self.conf_threshold,
                "backend": self.backend,
                "ppe_backend": self.ppe_backend,
                "fps": self.fps,
                "ai_fps": self.ai_fps,
                "det_ms": self.det_ms,
                "pose_ms": self.pose_ms,
                "ppe_ms": self.ppe_ms,
                "inference_ms": self.inference_ms,
                "person_count": self.person_count,
                "violation_count": self.violation_count,
                "unique_tracks": len(self.unique_tracks),
                "cache_hit": self.cache_hit,
                "stage": self.stage,
                "preprocess_pct": self.preprocess_pct,
                "frames_processed": self.frames_processed,
                "ai_frames_processed": self.ai_frames_processed,
                "has_frame": self.latest_jpeg is not None,
                "error": self.error,
            }

    def mjpeg_generator(self):
        last_seq = -1
        while True:
            with self.lock:
                running = self.running
                seq = self.frame_seq
                jpeg = self.latest_jpeg
            if jpeg is not None and seq != last_seq:
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            elif not running:
                break
            else:
                time.sleep(0.03)


def _upsert_deque(coll: deque, entry: dict, bump_top: bool = False) -> None:
    eid = entry["id"]
    for i, item in enumerate(coll):
        if item.get("id") == eid:
            if bump_top and i > 0:
                del coll[i]
                coll.appendleft(entry)
            else:
                coll[i] = entry
            return
    coll.appendleft(entry)


class MultiStreamManager:
    """Manages 4 concurrent person detection streams for the 2x2 enterprise grid."""

    def __init__(
        self,
        engine: PersonDetectionEngine,
        det_cache: DetectionResultCache,
        yt_cache: Optional[YouTubeVideoCache] = None,
        ppe_engine: Optional[PPEClassifierEngine] = None,
    ):
        self.engine = engine
        self.ppe_engine = ppe_engine or PPEClassifierEngine(engine.root)
        self.det_cache = det_cache
        self.yt_cache = yt_cache or YouTubeVideoCache(engine.root)
        self.lock = threading.RLock()

        friends_path = str(engine.root / "samples" / "videos" / "Friends.mp4")
        self.presets_path = engine.root / "outputs" / "stream_presets.json"
        self._builtin_presets: Dict[str, dict] = {
            "cpi_hse_2026": {
                "id": "cpi_hse_2026",
                "name": "CPI HSE 2026 (PPE)",
                "type": "youtube_playlist",
                "playlist_url": "https://www.youtube.com/playlist?list=PLXqzOB4EgSUs",
                "max_items": 50,
            },
            "friends_cast": {
                "id": "friends_cast",
                "name": "Friends Cast",
                "sources": [
                    {"slot_id": 0, "source": friends_path, "label": "Friends.mp4", "location_name": "Central Perk Cafe"},
                    {"slot_id": 1, "source": "https://www.youtube.com/watch?v=8YIDIEQqLPU", "label": "YouTube Stream 2", "location_name": "Greenwich Village Gate"},
                    {"slot_id": 2, "source": "https://www.youtube.com/watch?v=XbywiblA1eQ", "label": "YouTube Stream 3", "location_name": "Washington Square North"},
                    {"slot_id": 3, "source": "https://www.youtube.com/watch?v=UJHa8Bjjy1k", "label": "YouTube Stream 4", "location_name": "SoHo Main Lobby"},
                ],
            },
            "lapor_pak_short": {
                "id": "lapor_pak_short",
                "name": "Lapor Pak Short",
                "type": "youtube_playlist",
                "playlist_url": "https://www.youtube.com/playlist?list=PLcChtL2IZ8sA",
                "max_items": 50,
            },
            "lapor_pak": {
                "id": "lapor_pak",
                "name": "Lapor Pak",
                "type": "youtube_playlist",
                "playlist_url": "https://www.youtube.com/playlist?list=PLHHKdj_z8H5c",
                "max_items": 50,
            },
        }
        self.presets: Dict[str, dict] = {}
        self.active_preset_id = "cpi_hse_2026"
        self._load_presets()
        self.default_sources = self._sources_for_preset(self.presets[self.active_preset_id])

        self.tracked_persons: deque = deque(maxlen=200)
        self.recent_captures: deque = deque(maxlen=120)
        self.total_persons_today = 0
        self._violated_track_ids: set = set()
        self.total_violations_today = 0

        self._preprocess_lock = threading.Lock()
        self._preprocess_thread: Optional[threading.Thread] = None
        self._preprocess_status: dict = {
            "state": "idle",
            "done": 0,
            "total": 0,
            "current_title": "",
            "pct": 0.0,
            "results": [],
            "error": "",
        }

        self.auto_cycle = False
        self.active_cycle_slot: Optional[int] = None
        self.active_cycle_source_idx = 0
        self._cycle_gen = 0
        self._cycle_consecutive_failures = 0

        self.slots: List[LiveStreamManager] = [
            LiveStreamManager(
                engine=engine,
                det_cache=det_cache,
                yt_cache=self.yt_cache,
                slot_id=i,
                on_person_cb=self._on_slot_person,
                on_finish_cb=self._on_slot_finished,
                ppe_engine=self.ppe_engine,
            )
            for i in range(4)
        ]

    def _sources_for_preset(self, preset: dict) -> List[dict]:
        if preset.get("type") == "youtube_playlist":
            return [
                {
                    "slot_id": i,
                    "source": preset.get("playlist_url", ""),
                    "label": f"{preset['name']} {i + 1}",
                    "location_name": preset.get("location_name") or preset["name"],
                }
                for i in range(4)
            ]
        return [dict(s) for s in preset.get("sources", [])]

    def _load_presets(self):
        loaded: Dict[str, dict] = {}
        if self.presets_path.exists():
            try:
                raw = json.loads(self.presets_path.read_text(encoding="utf-8"))
                for p in raw.get("presets", []) if isinstance(raw, dict) else []:
                    pid = str(p.get("id") or "").strip()
                    name = str(p.get("name") or "").strip()
                    if not pid or not name:
                        continue
                    if p.get("type") == "youtube_playlist":
                        loaded[pid] = {
                            "id": pid,
                            "name": name,
                            "type": "youtube_playlist",
                            "playlist_url": str(p.get("playlist_url") or ""),
                            "max_items": int(p.get("max_items") or 50),
                        }
                    else:
                        srcs = p.get("sources") or []
                        if len(srcs) == 4:
                            loaded[pid] = {"id": pid, "name": name, "type": "manual", "sources": srcs}
                active = str(raw.get("active_preset_id") or "")
            except Exception:
                active = ""
        else:
            active = ""

        for bid, bp in self._builtin_presets.items():
            if bid not in loaded:
                loaded[bid] = json.loads(json.dumps(bp))
        self.presets = loaded
        self.active_preset_id = active if active in loaded else "cpi_hse_2026"

    def _save_presets(self):
        try:
            self.presets_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"active_preset_id": self.active_preset_id, "presets": list(self.presets.values())}
            self.presets_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _on_slot_person(self, entry: dict, is_upgrade: bool, bump_top: bool = False):
        with self.lock:
            if not is_upgrade:
                self.total_persons_today += 1
            if entry.get("is_violation"):
                self._violated_track_ids.add(entry["id"])
                self.total_violations_today = len(self._violated_track_ids)
            _upsert_deque(self.tracked_persons, entry, bump_top=bump_top)
            _upsert_deque(self.recent_captures, entry, bump_top=False)

    def _on_slot_finished(self, slot_id: int, reason: str, error_msg: str):
        with self.lock:
            if not self.auto_cycle or slot_id != self.active_cycle_slot:
                return
            next_idx = (self.active_cycle_source_idx + 1) % max(1, len(self.default_sources))
            self.active_cycle_source_idx = next_idx
            self.active_cycle_slot = next_idx
            cfg_src = self.default_sources[next_idx]
        try:
            self.start_slot(slot_id=next_idx, source=cfg_src["source"], source_label=cfg_src["label"], loop=False)
        except Exception:
            pass

    def list_presets(self) -> dict:
        with self.lock:
            return {"active_preset_id": self.active_preset_id, "presets": list(self.presets.values())}

    def select_preset(self, preset_id: str, auto_start: bool = False) -> dict:
        with self.lock:
            if preset_id not in self.presets:
                raise KeyError(f"Unknown preset: {preset_id}")
            self.active_preset_id = preset_id
            self.default_sources = self._sources_for_preset(self.presets[preset_id])
            self._save_presets()
        if auto_start:
            self.start_all()
        return {"active_preset_id": self.active_preset_id, "sources": self.default_sources}

    def create_preset(self, name: str, sources: List[dict]) -> dict:
        clean = re.sub(r"[^a-zA-Z0-9_\- ]+", "", (name or "")).strip()
        if not clean:
            raise ValueError("Preset name is required")
        pid = f"custom_{uuid.uuid4().hex[:6]}"
        preset = {"id": pid, "name": clean, "type": "manual", "sources": sources[:4]}
        with self.lock:
            self.presets[pid] = preset
            self._save_presets()
        return preset

    def delete_preset(self, preset_id: str) -> dict:
        if preset_id in self._builtin_presets:
            raise ValueError("Cannot delete built-in preset")
        with self.lock:
            self.presets.pop(preset_id, None)
            if self.active_preset_id == preset_id:
                self.active_preset_id = "cpi_hse_2026"
                self.default_sources = self._sources_for_preset(self.presets["cpi_hse_2026"])
            self._save_presets()
        return {"deleted": preset_id}

    def start_slot(
        self,
        slot_id: int,
        source: Optional[str] = None,
        source_label: Optional[str] = None,
        model_name: Optional[str] = None,
        pose_enabled: Optional[bool] = None,
        tracker_enabled: Optional[bool] = None,
        tracker_type: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        loop: bool = True,
        enabled_ppe: Optional[List[str]] = None,
        show_skeleton: Optional[bool] = None,
        hud_style: Optional[str] = None,
    ) -> dict:
        if slot_id < 0 or slot_id >= len(self.slots):
            raise ValueError(f"Invalid slot_id {slot_id}")
        slot = self.slots[slot_id]
        cfg = self.default_sources[slot_id] if slot_id < len(self.default_sources) else {"source": "", "label": f"CAM {slot_id + 1}"}
        src = (source or cfg.get("source") or "").strip()
        lbl = source_label or cfg.get("label") or f"CAM {slot_id + 1}"
        if not src:
            raise ValueError("No source configured for slot")

        playlist = None
        pl_title = ""
        if is_youtube_playlist_url(src):
            entries, pl_title = resolve_youtube_source(src, max_items=50)
            if len(entries) > 1:
                rot = (slot_id * max(1, len(entries) // 4)) % len(entries)
                playlist = entries[rot:] + entries[:rot]
                if self.yt_cache:
                    self.yt_cache.enqueue([e["url"] for e in playlist])
        elif is_youtube_url(src) and self.yt_cache:
            self.yt_cache.enqueue([src])

        return slot.start(
            source=src,
            source_label=lbl,
            model_name=model_name,
            pose_enabled=pose_enabled,
            tracker_enabled=tracker_enabled,
            tracker_type=tracker_type,
            conf_threshold=conf_threshold,
            loop=loop,
            playlist=playlist,
            playlist_title=pl_title,
            enabled_ppe=enabled_ppe,
            show_skeleton=show_skeleton,
            hud_style=hud_style,
        )

    def stop_slot(self, slot_id: int) -> dict:
        if slot_id < 0 or slot_id >= len(self.slots):
            raise ValueError(f"Invalid slot_id {slot_id}")
        self.slots[slot_id].stop()
        return self.slots[slot_id].get_status()

    def start_all(self, loop: bool = True) -> dict:
        results = []
        with self.lock:
            preset = self.presets.get(self.active_preset_id, {})
            sources = list(self.default_sources)
        if preset.get("type") == "youtube_playlist":
            entries, pl_title = resolve_youtube_source(preset["playlist_url"], max_items=int(preset.get("max_items") or 50))
            if self.yt_cache:
                self.yt_cache.enqueue([e["url"] for e in entries])
            for i in range(4):
                rot = (i * max(1, len(entries) // 4)) % len(entries)
                pl = entries[rot:] + entries[:rot]
                results.append(self.slots[i].start(source=preset["playlist_url"], source_label=f"{preset['name']} {i + 1}", loop=loop, playlist=pl, playlist_title=pl_title))
            return {"slots": results}

        for i in range(4):
            src_cfg = sources[i] if i < len(sources) else None
            if src_cfg and src_cfg.get("source"):
                results.append(self.start_slot(i, source=src_cfg["source"], source_label=src_cfg["label"], loop=loop))
        return {"slots": results}

    def stop_all(self) -> dict:
        with self.lock:
            self.auto_cycle = False
            self.active_cycle_slot = None
        for s in self.slots:
            s.stop()
        return {"status": "stopped"}

    def update_global_config(
        self,
        model_name: Optional[str] = None,
        pose_enabled: Optional[bool] = None,
        tracker_enabled: Optional[bool] = None,
        tracker_type: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        enabled_ppe: Optional[List[str]] = None,
        show_skeleton: Optional[bool] = None,
        hud_style: Optional[str] = None,
    ) -> dict:
        for s in self.slots:
            s.update_config(
                model_name=model_name,
                pose_enabled=pose_enabled,
                tracker_enabled=tracker_enabled,
                tracker_type=tracker_type,
                conf_threshold=conf_threshold,
                enabled_ppe=enabled_ppe,
                show_skeleton=show_skeleton,
                hud_style=hud_style,
            )
        return self.get_all_status()

    def clear_history(self) -> dict:
        with self.lock:
            self.tracked_persons.clear()
            self.recent_captures.clear()
            self.total_persons_today = 0
            self._violated_track_ids.clear()
            self.total_violations_today = 0
        for s in self.slots:
            with s.lock:
                s.tracked_persons.clear()
                s.recent_captures.clear()
                s.total_persons_today = 0
                s._track_records.clear()
                s._ppe_eval.reset()
        return {"status": "cleared"}

    def start_auto_cycle(self) -> dict:
        self.stop_all()
        with self.lock:
            self.auto_cycle = True
            self.active_cycle_slot = 0
            self.active_cycle_source_idx = 0
            src = self.default_sources[0]
        self.start_slot(0, source=src["source"], source_label=src["label"], loop=False)
        return {"auto_cycle": True, "active_slot": 0}

    def stop_auto_cycle(self) -> dict:
        with self.lock:
            self.auto_cycle = False
            self.active_cycle_slot = None
        return {"auto_cycle": False}

    def get_preprocess_status(self) -> dict:
        with self._preprocess_lock:
            return dict(self._preprocess_status)

    def preprocess_active_preset(self, force: bool = False) -> dict:
        with self._preprocess_lock:
            if self._preprocess_status.get("state") in ("downloading", "preprocessing"):
                return dict(self._preprocess_status)
            self._preprocess_status = {
                "state": "starting",
                "done": 0,
                "total": 0,
                "current_title": "",
                "pct": 0.0,
                "results": [],
                "error": "",
            }

        def _worker():
            try:
                with self.lock:
                    preset = dict(self.presets.get(self.active_preset_id, {}))
                    sources = list(self.default_sources)
                    ref_slot = self.slots[0]
                    model_name = ref_slot.model_name
                    tracker_enabled = ref_slot.tracker_enabled
                    tracker_type = ref_slot.tracker_type
                    conf_thresh = ref_slot.conf_threshold
                    ppe_cfg = ref_slot.ppe_config

                be = self.engine.backend_for_model(model_name, True)
                fp = self.det_cache.make_model_fingerprint(
                    model_name=model_name,
                    pose_enabled=True,
                    tracker_enabled=tracker_enabled,
                    tracker_type=tracker_type,
                    conf_threshold=conf_thresh,
                    runtime_backend=be,
                )

                items_to_run: List[tuple[str, str]] = []
                if preset.get("type") == "youtube_playlist":
                    entries, _ = resolve_youtube_source(
                        preset["playlist_url"], max_items=int(preset.get("max_items") or 50)
                    )
                    items_to_run = [(e["url"], e.get("title") or e["url"]) for e in entries]
                else:
                    items_to_run = [(s["source"], s.get("label") or s["source"]) for s in sources if s.get("source")]

                total = len(items_to_run)
                results = []
                for idx, (src, title) in enumerate(items_to_run):
                    with self._preprocess_lock:
                        self._preprocess_status.update(
                            {"state": "downloading", "done": idx, "total": total, "current_title": title, "pct": 0.0}
                        )
                    if is_youtube_url(src):
                        vid = extract_youtube_video_id(src)
                        local_mp4 = self.yt_cache.download_sync(src)
                        if not local_mp4 or not vid:
                            results.append({
                                "video_key": f"yt_{vid}" if vid else src,
                                "title": title,
                                "skipped": True,
                                "error": "Unavailable or private video",
                            })
                            continue
                        vpath = Path(local_mp4)
                        vkey = f"yt_{vid}"
                    else:
                        vpath = Path(src)
                        vkey = self.det_cache.make_video_key(str(vpath))
                        if not vkey:
                            continue

                    cached = None if force else self.det_cache.load(vkey, fp)
                    if cached and (cached.get("meta") or {}).get("ppe_preprocessed"):
                        results.append({"video_key": vkey, "title": title, "skipped": True, "frames": cached.get("frame_count")})
                        continue

                    with self._preprocess_lock:
                        self._preprocess_status.update({"state": "preprocessing", "current_title": title, "pct": 0.0})

                    def _cb(_d, _t, pct, cur_idx=idx):
                        with self._preprocess_lock:
                            self._preprocess_status["pct"] = round(((cur_idx + pct / 100.0) / max(1, total)) * 100.0, 1)

                    summary = preprocess_video_ppe(
                        video_path=vpath,
                        video_key=vkey,
                        engine=self.engine,
                        ppe_engine=self.ppe_engine,
                        det_cache=self.det_cache,
                        model_name=model_name,
                        tracker_enabled=tracker_enabled,
                        tracker_type=tracker_type,
                        conf_threshold=conf_thresh,
                        config=ppe_cfg,
                        progress_cb=_cb,
                    )
                    summary["title"] = title
                    results.append(summary)

                with self._preprocess_lock:
                    self._preprocess_status.update(
                        {
                            "state": "ready",
                            "done": total,
                            "total": total,
                            "current_title": "",
                            "pct": 100.0,
                            "results": results,
                        }
                    )
            except Exception as exc:
                with self._preprocess_lock:
                    self._preprocess_status.update({"state": "error", "error": str(exc)})

        self._preprocess_thread = threading.Thread(target=_worker, daemon=True)
        self._preprocess_thread.start()
        return self.get_preprocess_status()

    def get_all_status(self) -> dict:
        slots_st = [s.get_status() for s in self.slots]
        ref = slots_st[0] if slots_st else {}
        with self.lock:
            return {
                "slots": slots_st,
                "tracked_persons": list(self.tracked_persons),
                "recent_captures": list(self.recent_captures),
                "total_persons_today": self.total_persons_today,
                "total_violations_today": self.total_violations_today,
                "active_preset_id": self.active_preset_id,
                "presets": list(self.presets.values()),
                "auto_cycle": self.auto_cycle,
                "active_cycle_slot": self.active_cycle_slot,
                "model_name": ref.get("model_name", self.engine.default_model),
                "pose_enabled": True,
                "show_skeleton": ref.get("show_skeleton", False),
                "hud_style": ref.get("hud_style", "text"),
                "enabled_ppe": ref.get("enabled_ppe", list(PPE_KEYS)),
                "tracker_enabled": ref.get("tracker_enabled", True),
                "tracker_type": ref.get("tracker_type", "bytetrack"),
                "conf_threshold": ref.get("conf_threshold", 0.35),
                "active_backend": self.engine.active_backend,
                "ppe_backend": self.ppe_engine.active_backend,
                "ppe_config": self.slots[0].ppe_config.to_dict() if self.slots else {},
                "preprocess_status": self.get_preprocess_status(),
                "profile": self.engine.profile,
                "gpu_name": self.engine.gpu_name,
            }
