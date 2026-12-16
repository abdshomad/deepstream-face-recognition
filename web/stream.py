import gzip
import hashlib
import json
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
from typing import Dict, List, Optional

import cv2

from web.engine import FaceRecognitionEngine
from web.tracker import FaceTracker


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


class YouTubeVideoCache:
    """Downloads YouTube VODs to outputs/yt_cache/<video_id>.mp4 in the background for instant local playback."""

    def __init__(self, project_root: Path):
        self.cache_dir = project_root / "outputs" / "yt_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        self._pending_ids: set = set()
        self._active_id: Optional[str] = None
        self._failed_ids: Dict[str, float] = {}
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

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
                # Back off 10 minutes on recently failed videos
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

        # Find the downloaded temp file and atomically move to <vid>.mp4
        candidates = sorted(self.cache_dir.glob(f"{vid}.downloading.*"))
        for cand in candidates:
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

    def get_stats(self) -> dict:
        files = []
        total_bytes = 0
        try:
            for p in self.cache_dir.glob("*.mp4"):
                if ".downloading." in p.name:
                    continue
                sz = p.stat().st_size
                if sz > 16384:
                    files.append(p.name)
                    total_bytes += sz
        except Exception:
            pass
        with self.lock:
            queued = len(self._pending_ids)
            downloading = 1 if self._active_id else 0
        return {
            "cached_videos": len(files),
            "cache_size_mb": round(total_bytes / (1024 * 1024), 1),
            "queued": queued,
            "downloading": downloading,
            "cache_dir": str(self.cache_dir),
        }


def _yt_base_opts() -> dict:
    node_bin = shutil.which("node") or "/home/aiserver/.local/bin/node"
    return {
        "quiet": True,
        "no_warnings": True,
        "js_runtimes": {"node": {"path": node_bin}},
        "remote_components": ["ejs:github"],
    }


def resolve_youtube_url(url: str) -> tuple[str, str, bool]:
    """Resolve a single YouTube URL (VOD, Shorts, or Live) to a direct stream URL via yt-dlp."""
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
                f
                for f in info["formats"]
                if f.get("vcodec") not in (None, "none") and f.get("url")
            ]
            if video_fmts:
                direct_url = video_fmts[-1]["url"]
        if not direct_url:
            raise RuntimeError("Could not extract a playable video stream URL from YouTube")
        title = info.get("title") or url.strip()
        is_live = bool(info.get("is_live"))
        return direct_url, f"YouTube: {title}", is_live


def resolve_youtube_source(url: str, max_items: int = 100) -> tuple[List[dict], str]:
    """
    Resolve a YouTube single video OR playlist URL into a list of playable entries.
    For playlists, uses fast flat extraction and resolves each video's direct URL on demand.
    Returns: (entries, source_title)
    """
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
            for e in info["entries"]:
                if not e:
                    continue
                vid_url = e.get("url") or e.get("webpage_url")
                if not vid_url:
                    continue
                if not vid_url.startswith("http"):
                    vid_url = f"https://www.youtube.com/watch?v={vid_url}"
                entries.append(
                    {
                        "url": vid_url,
                        "title": e.get("title") or vid_url,
                        "is_youtube": True,
                    }
                )
            if entries:
                pl_title = info.get("title") or "YouTube Playlist"
                return entries, f"Playlist: {pl_title}"

    # Fallback / single video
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


class RecognitionResultCache:
    """Stores and loads per-frame face recognition results as compressed JSON files per video.

    Shared across all stream slots. Automatically invalidated when the face database
    or recognition configuration fingerprint changes.
    """

    def __init__(self, project_root: Path):
        self.cache_dir = project_root / "outputs" / "rec_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = os.getenv("FR_RESULT_CACHE", "true").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        self.lock = threading.Lock()

    def make_video_key(self, item: dict) -> Optional[str]:
        if not item or item.get("is_live"):
            return None
        if item.get("is_youtube"):
            vid = extract_youtube_video_id(item.get("url", ""))
            return f"yt_{vid}" if vid else None
        src = (item.get("direct_url") or item.get("url") or "").strip()
        if not src:
            return None
        low = src.lower()
        if low.startswith(("rtsp://", "http://", "https://")):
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

    def _path_for(self, video_key: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", video_key)
        return self.cache_dir / f"{safe}.json.gz"

    def load(self, video_key: Optional[str], expected_fp: str) -> Optional[Dict[int, List[dict]]]:
        if not self.enabled or not video_key or not expected_fp:
            return None
        dest = self._path_for(video_key)
        if not dest.exists():
            return None
        try:
            with gzip.open(dest, "rt", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("fingerprint") != expected_fp:
                return None
            raw_frames = data.get("frames")
            if not isinstance(raw_frames, dict) or not raw_frames:
                return None
            return {int(k): v for k, v in raw_frames.items()}
        except Exception:
            return None

    def save(
        self,
        video_key: Optional[str],
        fingerprint: str,
        frames: Dict[int, List[dict]],
        meta: Optional[dict] = None,
    ) -> bool:
        if not self.enabled or not video_key or not fingerprint or not frames:
            return False
        dest = self._path_for(video_key)
        payload = {
            "version": 1,
            "video_key": video_key,
            "fingerprint": fingerprint,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "frame_count": len(frames),
            "meta": meta or {},
            "frames": {str(k): v for k, v in frames.items()},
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
                files.append({"video_key": p.name[:-8], "size_bytes": sz})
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
        return {
            "status": "cleared",
            "cleared_files": cleared,
            "freed_bytes": freed,
        }


class _LatestFrameGrabber:
    """Decoupled reader thread for live streams (RTSP / YouTube Live) to eliminate buffer lag."""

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


class LiveStreamManager:
    def __init__(
        self,
        engine: FaceRecognitionEngine,
        slot_id: int = 0,
        event_cooldown: float = 5.0,
        on_event_cb=None,
        on_finish_cb=None,
        get_library_group_cb=None,
        candidate_clusterer=None,
        yt_cache: Optional[YouTubeVideoCache] = None,
        rec_cache: Optional[RecognitionResultCache] = None,
    ):
        self.engine = engine
        self.slot_id = slot_id
        self.event_cooldown = float(event_cooldown)
        self.on_event_cb = on_event_cb
        self.on_finish_cb = on_finish_cb
        self.on_playback_end_cb = None
        self.on_track_resolved_cb = None
        self.get_library_group_cb = get_library_group_cb
        self.candidate_clusterer = candidate_clusterer
        self.yt_cache = yt_cache
        self.rec_cache = rec_cache
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.skip_event = threading.Event()
        self.skip_delta = 0
        self._manual_stop = False
        self._run_id = 0
        self._track_first_name: Dict[int, tuple] = {}
        self.thread: Optional[threading.Thread] = None
        self.ai_thread: Optional[threading.Thread] = None
        self.io_thread: Optional[threading.Thread] = None

        self.running = False
        self.source = ""
        self.source_label = ""
        self.is_live_stream = False
        self.playlist: List[dict] = []
        self.playlist_index = 0
        self.playlist_title = ""
        self.current_item_title = ""
        self.threshold = 0.40
        self.loop = True
        self.tracker_type = "bytetrack"
        self.sticky_identity = True
        self.bbox_style = "solid"     # solid | corners | dashed | none
        self.bbox_transparent = False
        self.bbox_transparency = 50   # 0 (opaque) .. 90 (faint)
        self.bbox_thickness = 2       # 1 .. 8 px
        self.name_mode = "full"       # full | initial
        self.show_conf = True
        self.error = ""
        self.fps = 0.0
        self.ai_fps = 0.0
        self.frames_processed = 0
        self.ai_frames_processed = 0
        self.total_detections = 0
        self.started_at: Optional[float] = None

        self.latest_jpeg: Optional[bytes] = None
        self.frame_seq = 0
        self.current_faces: List[dict] = []
        self.recent_events: deque = deque(maxlen=50)
        self.recent_captures: deque = deque(maxlen=60)
        self.alarms: deque = deque(maxlen=120)
        self.total_captures_today = 0
        self._last_event_time: Dict[str, float] = {}
        self._last_capture_time: Dict[str, float] = {}
        self._track_embeddings: Dict[int, object] = {}
        self._track_crop_buffers: Dict[int, dict] = {}
        try:
            self.fr_batch_size = max(1, min(32, int(os.getenv("FR_BATCH_SIZE", "6"))))
        except ValueError:
            self.fr_batch_size = 6
        try:
            self.fr_batch_max_wait_frames = max(
                2, min(120, int(os.getenv("FR_BATCH_MAX_WAIT_FRAMES", "15")))
            )
        except ValueError:
            self.fr_batch_max_wait_frames = 15
        try:
            self.fr_max_yaw_deg = max(0.0, min(90.0, float(os.getenv("FR_MAX_YAW_DEG", "75"))))
        except ValueError:
            self.fr_max_yaw_deg = 75.0
        try:
            self.fr_max_pitch_deg = max(0.0, min(90.0, float(os.getenv("FR_MAX_PITCH_DEG", "55"))))
        except ValueError:
            self.fr_max_pitch_deg = 55.0
        try:
            self.fr_max_roll_deg = max(0.0, min(90.0, float(os.getenv("FR_MAX_ROLL_DEG", "60"))))
        except ValueError:
            self.fr_max_roll_deg = 60.0
        try:
            self.fr_det_conf = max(0.05, min(0.95, float(os.getenv("FR_DET_CONF", "0.20"))))
        except ValueError:
            self.fr_det_conf = 0.20
        try:
            self.fr_reverify_skip_frames = max(
                0, min(600, int(os.getenv("FR_REVERIFY_SKIP_FRAMES", "15")))
            )
        except ValueError:
            self.fr_reverify_skip_frames = 15
        self._tracker: Optional[FaceTracker] = None
        self.captures_dir = Path(__file__).resolve().parent.parent / "outputs" / "captures"
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self._saved_capture_files: deque = deque(maxlen=240)

        # Decoupled async AI mailbox + overlay cache + background I/O queue
        self._ai_lock = threading.Lock()
        self._ai_wake = threading.Event()
        self._ai_pending_frame = None
        self._ai_pending_seq = 0
        self._ai_pending_vframe_idx = -1
        self._ai_pending_video_key: Optional[str] = None
        self._ai_pending_cache_fp: str = ""
        self._overlay_faces: List[dict] = []
        self._overlay_ts = 0.0
        self._io_queue: queue.Queue = queue.Queue(maxsize=32)

        # Per-video recognition result cache state
        self.cache_hit = False
        self.cached_frames_count = 0
        self._rec_lock = threading.Lock()
        self._active_video_key: Optional[str] = None
        self._active_cache_fp: str = ""
        self._recording_frames: Dict[int, List[dict]] = {}

    def start(
        self,
        source: str,
        source_label: str,
        threshold: float = 0.40,
        loop: bool = True,
        tracker_type: str = "bytetrack",
        sticky_identity: bool = True,
        is_live_stream: bool = False,
        playlist: Optional[List[dict]] = None,
        playlist_title: str = "",
    ):
        self.stop()
        items = playlist if playlist else [
            {
                "url": source,
                "direct_url": None if is_youtube_url(source) else source,
                "title": source_label,
                "is_live": is_live_stream,
                "is_youtube": is_youtube_url(source),
            }
        ]
        with self.lock:
            self._run_id += 1
            self._manual_stop = False
            self.stop_event.clear()
            self.skip_event.clear()
            self.skip_delta = 0
            self.running = True
            self.source = source
            self.source_label = source_label
            self.is_live_stream = bool(is_live_stream)
            self.playlist = list(items)
            self.playlist_index = 0
            self.playlist_title = playlist_title or (source_label if len(items) > 1 else "")
            self.current_item_title = items[0].get("title", source_label)
            self.threshold = threshold
            self.loop = loop
            self.tracker_type = (tracker_type or "bytetrack").lower()
            self.sticky_identity = bool(sticky_identity)
            self.error = ""
            self.fps = 0.0
            self.ai_fps = 0.0
            self.frames_processed = 0
            self.ai_frames_processed = 0
            self.total_detections = 0
            self.started_at = time.time()
            self.latest_jpeg = None
            self.frame_seq = 0
            self.current_faces = []
            self.recent_events.clear()
            self._last_event_time.clear()
            self._track_embeddings.clear()
            self._track_crop_buffers.clear()
            self._track_first_name.clear()
            self._overlay_faces = []
            self._overlay_ts = 0.0
            self._tracker = FaceTracker(
                tracker_type=self.tracker_type,
                sticky_identity=self.sticky_identity,
                confirm_hits=1 if self.fr_batch_size > 1 else 2,
                reverify_interval=self.fr_reverify_skip_frames,
            )

        with self._ai_lock:
            self._ai_pending_frame = None
            self._ai_pending_seq = 0
            self._ai_pending_vframe_idx = -1
            self._ai_pending_video_key = None
            self._ai_pending_cache_fp = ""
        with self._rec_lock:
            self._active_video_key = None
            self._active_cache_fp = ""
            self._recording_frames.clear()
        with self.lock:
            self.cache_hit = False
            self.cached_frames_count = 0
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

    def stop(self):
        with self.lock:
            self._manual_stop = True
        self.stop_event.set()
        self.skip_event.set()
        self._ai_wake.set()
        cur_t = threading.current_thread()
        for t in (self.thread, self.ai_thread, self.io_thread):
            if t is not None and t.is_alive() and t is not cur_t:
                t.join(timeout=2.5)
        with self.lock:
            self.running = False
            self.current_faces = []
            self._overlay_faces = []
            self._track_crop_buffers.clear()

    def skip(self, delta: int = 1) -> dict:
        with self.lock:
            if not self.running or len(self.playlist) <= 1:
                return {"skipped": False, "playlist_index": self.playlist_index, "playlist_total": len(self.playlist)}
            self.skip_delta = delta
            self.skip_event.set()
            return {"skipped": True, "delta": delta, "playlist_total": len(self.playlist)}

    def apply_alarm_action(self, alarm_id: str, action: str) -> Optional[dict]:
        action_map = {
            "dispatch": ("confirmed", "Officer dispatched"),
            "archive": ("confirmed", "Archived"),
            "revoke": ("unreported", "Revoked"),
            "collect": (None, "Added to collections"),
            "unsurveillance": ("confirmed", "Moved to Un-surveillance library"),
        }
        if action not in action_map:
            return None
        new_status, label = action_map[action]
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            for a in self.alarms:
                if a["id"] == alarm_id:
                    if new_status is not None:
                        a["status"] = new_status
                    if action == "collect":
                        a["collected"] = not bool(a.get("collected"))
                        label = "Added to collections" if a["collected"] else "Removed from collections"
                    else:
                        a["handling_status"] = label
                    a.setdefault("handling_log", []).insert(
                        0, {"time": now_str, "action": label, "operator": "admin"}
                    )
                    return dict(a)
        return None

    def reassign_alarm(self, alarm_id: str, new_name: str, new_meta: dict) -> Optional[dict]:
        """Reassign a misrecognized alarm (and its capture strip entry) to another known/new person."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            target = None
            for a in self.alarms:
                if a["id"] == alarm_id:
                    old_name = a.get("name", "Unknown")
                    a["name"] = new_name
                    a["is_unknown"] = False
                    a["id_number"] = new_meta.get("id_number") or "Enrolled"
                    a["library"] = new_meta.get("department") or "V.I.P. library"
                    a["notes"] = new_meta.get("notes", "")
                    a["ref_url"] = new_meta.get("thumb_url") or a.get("capture_url")
                    a["alarm_level"] = "Level 1"
                    a["alarm_type"] = "Surveillance library alarm"
                    a["status"] = "confirmed"
                    a["handling_status"] = f"Reassigned from {old_name} to {new_name}"
                    a.setdefault("handling_log", []).insert(
                        0,
                        {
                            "time": now_str,
                            "action": f"Reassigned from {old_name} → {new_name} (face sample enrolled)",
                            "operator": "admin",
                        },
                    )
                    cap_url = a.get("capture_url")
                    if cap_url:
                        for c in self.recent_captures:
                            if c.get("capture_url") == cap_url:
                                c["name"] = new_name
                                c["is_unknown"] = False
                    target = dict(a)
                    break
            return target

    def on_face_enrolled(self):
        """Reset Unknown backoffs so unrecognized faces in frame get re-checked immediately."""
        with self.lock:
            self._track_crop_buffers.clear()
            if self._tracker is not None:
                self._tracker.invalidate_unknowns()

    def on_faces_changed(self):
        """Clear all track locks when a person is deleted or the database is cleared."""
        with self.lock:
            self._track_crop_buffers.clear()
            self._track_first_name.clear()
            if self._tracker is not None:
                self._tracker.invalidate_all_identities()

    def _remember_first_name(self, track_id: int, name: str, sim: float):
        """Keep the first enrolled name for this track until the playback ends."""
        with self.lock:
            first = self._track_first_name.get(track_id)
            if first is None:
                self._track_first_name[track_id] = (name, float(sim))
                return name, float(sim)
            return first

    def on_person_renamed(self, old_name: str, new_name: str):
        """Sync renamed person across live overlays, active tracker, events, captures, and alarms."""
        with self.lock:
            for coll in (
                self.current_faces,
                self._overlay_faces,
                self.recent_events,
                self.recent_captures,
                self.alarms,
            ):
                for item in coll:
                    if isinstance(item, dict) and item.get("name") == old_name:
                        item["name"] = new_name
            if old_name in self._last_event_time:
                self._last_event_time[new_name] = self._last_event_time.pop(old_name)
            if old_name in self._last_capture_time:
                self._last_capture_time[new_name] = self._last_capture_time.pop(old_name)
            self._track_crop_buffers.clear()
            if self._tracker is not None:
                self._tracker.invalidate_all_identities()

    def update_config(
        self,
        threshold: Optional[float] = None,
        loop: Optional[bool] = None,
        tracker_type: Optional[str] = None,
        sticky_identity: Optional[bool] = None,
    ) -> dict:
        with self.lock:
            if threshold is not None:
                new_thresh = max(0.0, min(1.0, float(threshold)))
                if abs(new_thresh - self.threshold) >= 0.05 and self._tracker is not None:
                    self._tracker.invalidate_all_identities()
                self.threshold = new_thresh
            if loop is not None:
                self.loop = bool(loop)
            if sticky_identity is not None:
                self.sticky_identity = bool(sticky_identity)
                if self._tracker is not None:
                    self._tracker.sticky_identity = self.sticky_identity
            if tracker_type is not None:
                new_t = tracker_type.lower()
                if new_t != self.tracker_type:
                    self.tracker_type = new_t
                    if self.running:
                        self._track_crop_buffers.clear()
                        self._tracker = FaceTracker(
                            tracker_type=self.tracker_type,
                            sticky_identity=self.sticky_identity,
                            confirm_hits=1 if self.fr_batch_size > 1 else 2,
                            reverify_interval=self.fr_reverify_skip_frames,
                        )
            return {
                "threshold": self.threshold,
                "loop": self.loop,
                "tracker_type": self.tracker_type,
                "sticky_identity": self.sticky_identity,
                "running": self.running,
            }

    def set_alarm_status(self, alarm_id: str, status: str) -> Optional[dict]:
        if status not in {"unconfirmed", "confirmed", "unreceived", "unreported"}:
            return None
        with self.lock:
            for a in self.alarms:
                if a["id"] == alarm_id:
                    a["status"] = status
                    return dict(a)
        return None

    def _save_face_crop(self, raw_frame, bbox) -> Optional[str]:
        try:
            fh, fw = raw_frame.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            pad_x = int(bw * 0.22)
            pad_y = int(bh * 0.25)
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(fw, x2 + pad_x)
            cy2 = min(fh, y2 + pad_y)
            if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
                return None
            crop = raw_frame[cy1:cy2, cx1:cx2]
            crop = cv2.resize(crop, (140, 140), interpolation=cv2.INTER_AREA)
            fname = f"cap_{uuid.uuid4().hex[:10]}.jpg"
            dest = self.captures_dir / fname
            cv2.imwrite(str(dest), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if len(self._saved_capture_files) >= self._saved_capture_files.maxlen:
                old = self._saved_capture_files.popleft()
                try:
                    old.unlink(missing_ok=True)
                except Exception:
                    pass
            self._saved_capture_files.append(dest)
            return f"/outputs/captures/{fname}"
        except Exception:
            return None

    def _save_panoramic_snapshot(self, raw_frame, bbox) -> Optional[str]:
        """Save full-frame panoramic scene with a 1px #3A8BFF blue detection box around the face."""
        try:
            fh, fw = raw_frame.shape[:2]
            scale = min(1.0, 640.0 / max(1, fw))
            if scale < 1.0:
                pano = cv2.resize(
                    raw_frame,
                    (int(fw * scale), int(fh * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                pano = raw_frame.copy()
            x1, y1, x2, y2 = [int(v * scale) for v in bbox]
            # 1px bright blue (#3A8BFF -> BGR 255, 139, 58) detection box
            cv2.rectangle(pano, (x1, y1), (x2, y2), (255, 139, 58), 1)
            fname = f"pano_{uuid.uuid4().hex[:10]}.jpg"
            dest = self.captures_dir / fname
            cv2.imwrite(str(dest), pano, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if len(self._saved_capture_files) >= self._saved_capture_files.maxlen:
                old = self._saved_capture_files.popleft()
                try:
                    old.unlink(missing_ok=True)
                except Exception:
                    pass
            self._saved_capture_files.append(dest)
            return f"/outputs/captures/{fname}"
        except Exception:
            return None

    def _open_item(self, item: dict) -> tuple[Optional[cv2.VideoCapture], str, bool, str]:
        """Resolve item if needed and open VideoCapture."""
        direct_url = item.get("direct_url")
        title = item.get("title") or item.get("url", "")
        is_live = bool(item.get("is_live", False))

        if item.get("is_youtube") and self.yt_cache is not None:
            cached_path = self.yt_cache.get_cached_path(item.get("url", ""))
            if cached_path:
                cap = cv2.VideoCapture(cached_path)
                if cap.isOpened():
                    return cap, title, False, ""
            else:
                self.yt_cache.enqueue([item.get("url", "")])

        if not direct_url and item.get("is_youtube"):
            direct_url, resolved_label, is_live = resolve_youtube_url(item["url"])
            title = resolved_label
            item["direct_url"] = direct_url
            item["title"] = title
            item["is_live"] = is_live

        if not direct_url:
            return None, title, is_live, f"No stream URL for {title}"

        cap = cv2.VideoCapture(direct_url)
        if not cap.isOpened():
            # If cached YouTube URL expired, try re-resolving once
            if item.get("is_youtube"):
                try:
                    direct_url, resolved_label, is_live = resolve_youtube_url(item["url"])
                    item["direct_url"] = direct_url
                    title = resolved_label
                    cap = cv2.VideoCapture(direct_url)
                except Exception as e:
                    return None, title, is_live, str(e)
        if not cap.isOpened():
            return None, title, is_live, f"Unable to open stream/video: {title}"
        return cap, title, is_live, ""

    def _build_cache_fingerprint(self) -> str:
        db_fp = self.engine.get_db_fingerprint()
        with self.lock:
            cfg = (
                f"{db_fp}|t={self.threshold:.2f}|b={self.fr_batch_size}"
                f"|w={self.fr_batch_max_wait_frames}|y={self.fr_max_yaw_deg:.1f}"
                f"|p={self.fr_max_pitch_deg:.1f}|r={self.fr_max_roll_deg:.1f}"
                f"|dc={self.fr_det_conf:.2f}|rv={self.fr_reverify_skip_frames}"
            )
        return hashlib.sha1(cfg.encode("utf-8")).hexdigest()[:20]

    # A track that never earned a name can still be assigned when a crop
    # clears this score. The live match threshold stays where the user set it.
    _UNNAMED_TRACK_THRESHOLD = 0.19

    def _name_cached_tracks(self, frames: Dict[int, List[dict]], cap) -> bool:
        """Fill unknown frames from a name this track already earned, then match the rest at 0.20.

        Returns True when any stored label changed. Does not add crops to the gallery.
        """
        earned = self._earned_track_names(frames)
        changed = self._paint_track_name(frames, earned)
        unnamed = []
        seen = set()
        for fi in sorted(frames):
            for ent in frames[fi]:
                tid = ent.get("t")
                if tid is None or tid in earned or tid in seen:
                    continue
                if ent.get("buf"):
                    continue
                seen.add(tid)
                unnamed.append(tid)
        if not unnamed or cap is None:
            return changed
        samples: Dict[int, List[tuple]] = {tid: [] for tid in unnamed}
        for fi, items in frames.items():
            for ent in items:
                tid = ent.get("t")
                if tid not in samples:
                    continue
                box = ent.get("b") or [0, 0, 0, 0]
                if len(box) < 4 or int(box[2]) - int(box[0]) < 8:
                    continue
                samples[tid].append((float(ent.get("d") or 0.0), int(fi), box))
        assigned = {}
        for tid, picks in samples.items():
            picks.sort(key=lambda row: row[0], reverse=True)
            best_name, best_sim = "Unknown", 0.0
            for _det, fi, box in picks[:6]:
                frame = self._read_scaled_frame(cap, fi)
                if frame is None:
                    continue
                name, sim = self._match_playback_crop(frame, box)
                if name and name != "Unknown" and sim > best_sim:
                    best_name, best_sim = name, sim
            if best_name != "Unknown" and best_sim >= self._UNNAMED_TRACK_THRESHOLD:
                assigned[tid] = (best_name, best_sim)
        if assigned:
            changed = self._paint_track_name(frames, assigned) or changed
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        except Exception:
            pass
        return changed

    @staticmethod
    def _earned_track_names(frames: Dict[int, List[dict]]) -> Dict[int, tuple]:
        """First enrolled name on each track, in frame order."""
        earned: Dict[int, tuple] = {}
        for fi in sorted(frames):
            for ent in frames[fi]:
                if ent.get("buf"):
                    continue
                name = ent.get("n") or ""
                if not name or name == "Unknown":
                    continue
                tid = ent.get("t")
                if tid is None or tid in earned:
                    continue
                earned[tid] = (name, float(ent.get("s") or 0.0))
        return earned

    @staticmethod
    def _paint_track_name(frames: Dict[int, List[dict]], names: Dict[int, tuple]) -> bool:
        """Write a track's name onto its unknown and still-scanning frames."""
        changed = False
        if not names:
            return False
        for items in frames.values():
            for ent in items:
                tid = ent.get("t")
                if tid not in names:
                    continue
                name = ent.get("n") or ""
                if ent.get("buf") or not name or name == "Unknown":
                    earned_name, earned_sim = names[tid]
                    ent["n"] = earned_name
                    ent["s"] = round(float(earned_sim), 4)
                    ent["buf"] = False
                    ent["h"] = True
                    changed = True
        return changed

    @staticmethod
    def _read_scaled_frame(cap, frame_idx: int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        height, width = frame.shape[:2]
        if max(height, width) > 960:
            scale = 960.0 / max(height, width)
            frame = cv2.resize(
                frame,
                (max(1, int(width * scale)), max(1, int(height * scale))),
            )
        return frame

    def _match_playback_crop(self, frame, bbox) -> tuple:
        dets = self.engine.detect_faces(frame, conf_thresh=0.20)
        landmarks = None
        best_iou = 0.0
        for box, _score, lms in dets:
            overlap = self._box_iou(box, bbox)
            if overlap > best_iou:
                best_iou = overlap
                landmarks = lms
        if landmarks is None or best_iou < 0.10:
            return "Unknown", 0.0
        feat = self.engine.extract_embedding(frame, landmarks)
        return self.engine.match_embedding(feat, self._UNNAMED_TRACK_THRESHOLD)

    def _hydrate_cached_frame(
        self, cached_items: List[dict], time_str: str
    ) -> tuple[List[dict], List[dict]]:
        """Convert compact cached frame entries into full face dicts and overlay dicts."""
        faces_now = []
        overlays_now = []
        with self.engine.lock:
            for c in cached_items:
                name = c.get("n", "")
                sim = float(c.get("s", 0.0))
                det_score = float(c.get("d", 0.0))
                bbox = c.get("b", [0, 0, 0, 0])
                track_id = c.get("t")
                sticky_held = bool(c.get("h", False))
                is_buffering = bool(c.get("buf", False))
                buf_tick = int(c.get("bt", 0))
                yaw_deg = float(c.get("y", 0.0))
                pitch_deg = float(c.get("p", 0.0))
                roll_deg = float(c.get("r", 0.0))
                pose_ok = bool(c.get("po", True))

                is_known = (not is_buffering) and (name != "Unknown") and bool(name)
                meta = self.engine.metadata.get(name, {}) if is_known else {}
                thumb_url = self.engine.get_primary_thumb_url(name) if is_known else None
                poi_info = (
                    self.engine._person_poi_info_locked(name)
                    if is_known
                    else {"is_poi": False, "priority": None, "poi_libraries": []}
                )
                enrolled_raw = meta.get("enrolled_at", "")
                surv_time = enrolled_raw[:19].replace("T", " ") if enrolled_raw else time_str

                faces_now.append(
                    {
                        "track_id": track_id,
                        "name": name,
                        "raw_name": name,
                        "sticky_held": sticky_held,
                        "fr_skipped": True,
                        "buffering": is_buffering,
                        "buffer_tick": buf_tick,
                        "yaw": yaw_deg,
                        "pitch": pitch_deg,
                        "roll": roll_deg,
                        "pose_ok": pose_ok,
                        "similarity": round(sim, 4),
                        "raw_similarity": round(sim, 4),
                        "det_score": round(det_score, 4),
                        "bbox": bbox,
                        "id_number": meta.get("id_number", ""),
                        "department": meta.get("department", ""),
                        "notes": meta.get("notes", ""),
                        "thumb_url": thumb_url,
                        "surv_time": surv_time,
                        "is_poi": poi_info["is_poi"],
                        "poi_priority": poi_info["priority"],
                        "poi_libraries": poi_info["poi_libraries"],
                    }
                )
                overlays_now.append(
                    {
                        "bbox": bbox,
                        "name": name,
                        "similarity": sim,
                        "sticky_held": sticky_held,
                        "buffering": is_buffering,
                        "buffer_tick": buf_tick,
                        "track_id": track_id,
                        "is_poi": poi_info["is_poi"],
                        "poi_priority": poi_info["priority"],
                    }
                )
        return faces_now, overlays_now

    @staticmethod
    def _box_iou(a, b) -> float:
        ax1, ay1, ax2, ay2 = [float(v) for v in a]
        bx1, by1, bx2, by2 = [float(v) for v in b]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area = max(1.0, (ax2 - ax1) * (ay2 - ay1)) + max(1.0, (bx2 - bx1) * (by2 - by1)) - inter
        return inter / area if area > 0 else 0.0

    @staticmethod
    def _overlay_named(ov: dict) -> bool:
        if ov.get("buffering"):
            return False
        name = ov.get("name") or ""
        return bool(name) and name != "Unknown"

    def _smooth_named_overlays(self, held: List[dict], overlays: List[dict]) -> List[dict]:
        """Keep a face's last real name while a later frame is still scanning or Unknown.

        Matching is by track id, then by box overlap, so a new shot does not inherit
        names from boxes that no longer sit on the same face.
        """
        if not overlays or not held:
            return overlays
        used = set()
        smoothed = []
        for ov in overlays:
            if self._overlay_named(ov):
                smoothed.append(ov)
                continue
            match_i = None
            tid = ov.get("track_id")
            if tid is not None:
                for j, prev in enumerate(held):
                    if j in used or not self._overlay_named(prev):
                        continue
                    if prev.get("track_id") == tid:
                        match_i = j
                        break
            if match_i is None:
                best = 0.30
                bb = ov.get("bbox") or [0, 0, 0, 0]
                for j, prev in enumerate(held):
                    if j in used or not self._overlay_named(prev):
                        continue
                    score = self._box_iou(bb, prev.get("bbox") or [0, 0, 0, 0])
                    if score > best:
                        best = score
                        match_i = j
            if match_i is None:
                smoothed.append(ov)
                continue
            used.add(match_i)
            src = held[match_i]
            kept = dict(ov)
            kept["name"] = src.get("name")
            kept["similarity"] = src.get("similarity", 0.0)
            kept["sticky_held"] = True
            kept["buffering"] = False
            kept["is_poi"] = src.get("is_poi", False)
            kept["poi_priority"] = src.get("poi_priority")
            smoothed.append(kept)
        return smoothed

    @staticmethod
    def _copy_overlay_names(faces: List[dict], overlays: List[dict]) -> None:
        if not faces or not overlays:
            return
        by_tid = {}
        for ov in overlays:
            tid = ov.get("track_id")
            if tid is not None and LiveStreamManager._overlay_named(ov):
                by_tid[tid] = ov
        if not by_tid:
            return
        for face in faces:
            ov = by_tid.get(face.get("track_id"))
            if ov is None:
                continue
            face["name"] = ov.get("name")
            face["buffering"] = False
            face["sticky_held"] = True
            face["similarity"] = ov.get("similarity", face.get("similarity"))

    def _worker(self):
        fps_window_start = time.time()
        fps_window_frames = 0
        consecutive_failures = 0
        finish_reason = "eof"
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
                cap, item_title, is_live_item, open_err = self._open_item(item)
                if cap is None:
                    consecutive_failures += 1
                    with self.lock:
                        self.error = open_err
                    if total_items > 1 and consecutive_failures < total_items:
                        with self.lock:
                            self.playlist_index = (idx + 1) % total_items
                        continue
                    finish_reason = "error"
                    break

                consecutive_failures = 0
                with self.lock:
                    self.error = ""
                    self.current_item_title = item_title
                    self.is_live_stream = is_live_item
                    if total_items > 1:
                        self.source_label = f"[{idx + 1}/{total_items}] {item_title}"
                    else:
                        self.source_label = item_title
                    if self._tracker is not None:
                        self._tracker.reset()

                cur_url = item.get("direct_url") or item.get("url", "")
                is_rtsp = cur_url.lower().startswith("rtsp://")
                is_live = is_rtsp or is_live_item

                # Smooth native playback pacing for non-live VODs (clamped 15..30 FPS)
                raw_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                if raw_fps < 5.0 or raw_fps > 60.0:
                    raw_fps = 25.0
                target_fps = min(30.0, max(15.0, float(raw_fps)))
                frame_interval = 1.0 / target_fps

                grabber = _LatestFrameGrabber(cap, self.stop_event) if is_live else None
                last_grab_seq = -1

                # Check per-video recognition result cache (VODs / local files only)
                video_key = (
                    None
                    if is_live or self.rec_cache is None
                    else self.rec_cache.make_video_key(item)
                )
                cache_fp = self._build_cache_fingerprint() if video_key else ""
                loaded_cache = (
                    self.rec_cache.load(video_key, cache_fp)
                    if (video_key and self.rec_cache is not None)
                    else None
                )
                with self._rec_lock:
                    self._active_video_key = None if loaded_cache is not None else video_key
                    self._active_cache_fp = "" if loaded_cache is not None else cache_fp
                    self._recording_frames.clear()
                with self.lock:
                    self.cache_hit = loaded_cache is not None
                    self.cached_frames_count = len(loaded_cache) if loaded_cache is not None else 0
                    self._overlay_faces = []
                    self._overlay_ts = 0.0

                video_frame_idx = 0
                max_cached_fidx = max(loaded_cache.keys()) if loaded_cache else -1
                cache_extended = False
                last_cached_overlays: List[dict] = []
                last_cached_fidx = -999
                # Last overlays that actually carried a name. Used to stop a face
                # from flashing between a label and a blank scan box.
                named_hold: List[dict] = []
                hold_gap = 0
                cam_title_clean = (item_title or self.source_label or f"CAM-{self.slot_id + 1}").strip()
                if cam_title_clean.startswith("YouTube: "):
                    cam_title_clean = cam_title_clean[len("YouTube: "):].strip()

                if loaded_cache is not None and not is_live:
                    try:
                        if self._name_cached_tracks(loaded_cache, cap):
                            self.rec_cache.save(
                                video_key,
                                cache_fp,
                                loaded_cache,
                                meta={
                                    "title": item_title,
                                    "total_video_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                                },
                            )
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    except Exception:
                        try:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        except Exception:
                            pass

                try:
                    while not self.stop_event.is_set() and not self.skip_event.is_set():
                        loop_start = time.perf_counter()
                        if grabber is not None:
                            ok, frame, last_grab_seq = grabber.read_latest(last_grab_seq)
                        else:
                            ok, frame = cap.read()

                        if not ok:
                            if is_live:
                                if grabber is not None:
                                    grabber.close()
                                else:
                                    cap.release()
                                time.sleep(1.0)
                                cap = cv2.VideoCapture(cur_url)
                                if not cap.isOpened():
                                    with self.lock:
                                        self.error = "Live stream disconnected"
                                    finish_reason = "error"
                                    return
                                grabber = _LatestFrameGrabber(cap, self.stop_event)
                                last_grab_seq = -1
                                continue
                            break

                        h, w = frame.shape[:2]
                        max_dim = max(w, h)
                        if max_dim > 960:
                            scale = 960.0 / max_dim
                            frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))

                        cur_vframe_idx = video_frame_idx
                        video_frame_idx += 1

                        # Periodically check if DB/config fingerprint changed during cached replay
                        if loaded_cache is not None and (cur_vframe_idx % 30 == 0):
                            new_fp = self._build_cache_fingerprint()
                            if new_fp != cache_fp:
                                loaded_cache = None
                                cache_fp = new_fp
                                with self._rec_lock:
                                    self._active_video_key = video_key
                                    self._active_cache_fp = cache_fp
                                    self._recording_frames.clear()
                                with self.lock:
                                    self.cache_hit = False
                                    self.cached_frames_count = 0

                        # If playback moves past a partially-cached prefix, seamlessly switch to live AI and extend cache
                        if loaded_cache is not None and cur_vframe_idx > max_cached_fidx + 4:
                            with self._rec_lock:
                                self._active_video_key = video_key
                                self._active_cache_fp = cache_fp
                                self._recording_frames = dict(loaded_cache)
                            loaded_cache = None
                            cache_extended = True
                            with self.lock:
                                self.cache_hit = False

                        if loaded_cache is not None:
                            cached_items = loaded_cache.get(cur_vframe_idx)
                            if cached_items is not None:
                                now_ts = time.time()
                                now_iso = datetime.now(timezone.utc).isoformat()
                                time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                faces_now, overlays = self._hydrate_cached_frame(cached_items, time_str)
                                last_cached_overlays = overlays
                                last_cached_fidx = cur_vframe_idx

                                to_enqueue = []
                                with self.lock:
                                    self.total_detections += len(faces_now)
                                    self.current_faces = faces_now
                                    self._overlay_faces = overlays
                                    self._overlay_ts = now_ts
                                    for f in faces_now:
                                        if f.get("buffering"):
                                            continue
                                        key = f"{f['track_id']}:{f['name']}"
                                        if now_ts - self._last_event_time.get(key, 0.0) >= self.event_cooldown:
                                            self._last_event_time[key] = now_ts
                                            to_enqueue.append(
                                                (
                                                    frame.copy(),
                                                    f,
                                                    None,
                                                    cam_title_clean,
                                                    now_iso,
                                                    time_str,
                                                    self.frames_processed,
                                                )
                                            )
                                for job in to_enqueue:
                                    if self._io_queue.full():
                                        try:
                                            self._io_queue.get_nowait()
                                        except Exception:
                                            pass
                                    try:
                                        self._io_queue.put_nowait(job)
                                    except Exception:
                                        pass
                            elif (cur_vframe_idx - last_cached_fidx) <= 4:
                                overlays = list(last_cached_overlays)
                            else:
                                overlays = []
                                named_hold = []
                                hold_gap = 0
                                with self.lock:
                                    self.current_faces = []
                        else:
                            # Publish clean frame to async AI 1-slot mailbox (never blocks video)
                            with self._ai_lock:
                                self._ai_pending_frame = frame
                                self._ai_pending_vframe_idx = cur_vframe_idx
                                self._ai_pending_video_key = video_key
                                self._ai_pending_cache_fp = cache_fp
                                self._ai_pending_seq += 1
                            self._ai_wake.set()

                            # Live cameras drop stale boxes quickly. File playback holds
                            # the last boxes longer so a slow recognizer does not blink.
                            overlay_ttl = 0.35 if is_live else 1.5
                            with self.lock:
                                if self._overlay_faces and (time.time() - self._overlay_ts) <= overlay_ttl:
                                    overlays = list(self._overlay_faces)
                                else:
                                    overlays = []
                                    named_hold = []
                                    hold_gap = 0

                        if overlays:
                            overlays = self._smooth_named_overlays(named_hold, overlays)
                            named_now = [o for o in overlays if self._overlay_named(o)]
                            named_hold = named_now
                            hold_gap = 0
                            if loaded_cache is not None:
                                last_cached_overlays = overlays
                            with self.lock:
                                self._copy_overlay_names(self.current_faces, overlays)
                        elif named_hold and hold_gap < 3 and not is_live:
                            overlays = [dict(o) for o in named_hold]
                            hold_gap += 1
                        else:
                            named_hold = []
                            hold_gap = 0

                        disp_frame = frame.copy() if overlays else frame
                        if overlays:
                            self._draw_overlays(disp_frame, overlays)

                        ok_enc, buf = cv2.imencode(
                            ".jpg", disp_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75]
                        )
                        jpeg_bytes = buf.tobytes() if ok_enc else None

                        fps_window_frames += 1
                        elapsed = time.time() - fps_window_start
                        if elapsed >= 1.0:
                            cur_fps = fps_window_frames / elapsed
                            fps_window_start = time.time()
                            fps_window_frames = 0
                        else:
                            cur_fps = None

                        with self.lock:
                            self.frames_processed += 1
                            if cur_fps is not None:
                                self.fps = round(cur_fps, 1)
                            if jpeg_bytes is not None:
                                self.latest_jpeg = jpeg_bytes
                                self.frame_seq += 1

                        if not is_live:
                            spent = time.perf_counter() - loop_start
                            rem = frame_interval - spent
                            if rem > 0.001:
                                time.sleep(rem)

                finally:
                    snap_frames = {}
                    snap_fp = ""
                    if (loaded_cache is None or cache_extended) and video_key and self.rec_cache is not None:
                        with self._rec_lock:
                            snap_frames = dict(self._recording_frames) if self._active_video_key == video_key else {}
                            snap_fp = self._active_cache_fp
                            self._active_video_key = None
                            self._active_cache_fp = ""
                            self._recording_frames.clear()
                        if len(snap_frames) >= 5 and snap_fp and grabber is None:
                            try:
                                self._name_cached_tracks(snap_frames, cap)
                            except Exception:
                                pass
                    if grabber is not None:
                        grabber.close()
                    else:
                        cap.release()
                    # Persist recorded per-frame results if this was a cache miss (or extended partial cache) on a VOD
                    if len(snap_frames) >= 5 and snap_fp and self.rec_cache is not None:
                        self.rec_cache.save(
                            video_key,
                            snap_fp,
                            snap_frames,
                            meta={"title": item_title, "total_video_frames": video_frame_idx},
                        )

                if self.stop_event.is_set():
                    break

                # Advance playlist or loop
                with self.lock:
                    if self.skip_event.is_set():
                        delta = self.skip_delta or 1
                        self.skip_delta = 0
                        self.playlist_index = (idx + delta) % total_items
                    elif idx + 1 < total_items:
                        self.playlist_index = idx + 1
                    elif self.loop:
                        self.playlist_index = 0
                    else:
                        break
        except Exception as e:
            finish_reason = "error"
            with self.lock:
                self.error = str(e)
        finally:
            self.stop_event.set()
            self._ai_wake.set()
            with self.lock:
                self.running = False
                was_manual = self._manual_stop
                is_current_run = (self._run_id == my_run_id)
                err_msg = self.error
                frames_done = self.frames_processed
            if is_current_run and self.on_playback_end_cb is not None:
                try:
                    self.on_playback_end_cb(self.slot_id)
                except Exception:
                    pass
            if not was_manual and is_current_run and self.on_finish_cb is not None:
                if finish_reason == "eof" and frames_done == 0:
                    finish_reason = "error"
                    if not err_msg:
                        err_msg = "Stream ended with 0 frames"
                try:
                    self.on_finish_cb(self.slot_id, finish_reason, err_msg)
                except Exception:
                    pass

    def set_overlay_config(
        self,
        bbox_style: Optional[str] = None,
        name_mode: Optional[str] = None,
        show_conf: Optional[bool] = None,
        bbox_transparent: Optional[bool] = None,
        bbox_transparency: Optional[int] = None,
        bbox_thickness: Optional[int] = None,
    ) -> dict:
        with self.lock:
            if bbox_style in {"solid", "corners", "dashed", "none"}:
                self.bbox_style = bbox_style
            if name_mode in {"full", "initial"}:
                self.name_mode = name_mode
            if show_conf is not None:
                self.show_conf = bool(show_conf)
            if bbox_transparent is not None:
                self.bbox_transparent = bool(bbox_transparent)
            if bbox_transparency is not None:
                try:
                    self.bbox_transparency = max(0, min(90, int(bbox_transparency)))
                except (TypeError, ValueError):
                    pass
            if bbox_thickness is not None:
                try:
                    self.bbox_thickness = max(1, min(8, int(bbox_thickness)))
                except (TypeError, ValueError):
                    pass
            return {
                "bbox_style": self.bbox_style,
                "bbox_transparent": self.bbox_transparent,
                "bbox_transparency": self.bbox_transparency,
                "bbox_thickness": self.bbox_thickness,
                "name_mode": self.name_mode,
                "show_conf": self.show_conf,
            }

    def _draw_dashed_line(self, frame, p1, p2, color, thickness=2, dash=8, gap=5):
        x1, y1 = p1
        x2, y2 = p2
        dx, dy = x2 - x1, y2 - y1
        dist = max(1.0, float((dx * dx + dy * dy) ** 0.5))
        step = dash + gap
        pos = 0.0
        while pos < dist:
            t0 = pos / dist
            t1 = min(1.0, (pos + dash) / dist)
            sx, sy = int(x1 + dx * t0), int(y1 + dy * t0)
            ex, ey = int(x1 + dx * t1), int(y1 + dy * t1)
            cv2.line(frame, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
            pos += step

    def _draw_overlays(self, frame, overlays: List[dict]):
        fh, fw = frame.shape[:2]
        with self.lock:
            bbox_style = self.bbox_style
            bbox_transparent = self.bbox_transparent
            bbox_transparency = self.bbox_transparency
            bbox_thickness = self.bbox_thickness
            name_mode = self.name_mode
            show_conf = self.show_conf

        for ov in overlays:
            x1, y1, x2, y2 = [int(v) for v in ov["bbox"]]
            x1 = max(0, min(fw - 1, x1))
            y1 = max(0, min(fh - 1, y1))
            x2 = max(0, min(fw - 1, x2))
            y2 = max(0, min(fh - 1, y2))
            name = ov["name"]
            sim = ov["similarity"]
            sticky_held = ov["sticky_held"]
            is_buffering = bool(ov.get("buffering"))
            is_scanning = is_buffering or (not name) or (name == "Unknown")
            is_poi = bool(ov.get("is_poi"))
            poi_prio = ov.get("poi_priority")

            if is_scanning:
                color = (219, 156, 45)   # Neutral scanning blue (#2D9CDB)
            elif is_poi and poi_prio in (1, 2, 3, 4, 5):
                poi_bgr = {
                    1: (38, 38, 220),    # P1 Critical - Crimson Red
                    2: (22, 115, 249),   # P2 High - Vivid Orange
                    3: (11, 158, 245),   # P3 Medium - Amber
                    4: (237, 58, 124),   # P4 Low - Purple
                    5: (212, 182, 6),    # P5 Info - Cyan
                }
                color = poi_bgr[poi_prio]
            else:
                color = (245, 158, 11) if sticky_held else (46, 204, 113)

            if bbox_style == "solid":
                thick = max(1, min(8, int(bbox_thickness)))
                if bbox_transparent and bbox_transparency > 0:
                    alpha = max(0.10, min(1.0, 1.0 - (bbox_transparency / 100.0)))
                    pad = thick + 1
                    bx1 = max(0, x1 - pad)
                    by1 = max(0, y1 - pad)
                    bx2 = min(fw, x2 + pad + 1)
                    by2 = min(fh, y2 + pad + 1)
                    if bx2 > bx1 and by2 > by1:
                        roi = frame[by1:by2, bx1:bx2]
                        roi_overlay = roi.copy()
                        cv2.rectangle(
                            roi_overlay,
                            (x1 - bx1, y1 - by1),
                            (x2 - bx1, y2 - by1),
                            color,
                            thick,
                        )
                        cv2.addWeighted(roi_overlay, alpha, roi, 1.0 - alpha, 0, roi)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            elif bbox_style == "corners":
                bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                clen = max(10, min(28, int(min(bw, bh) * 0.25)))
                cv2.line(frame, (x1, y1), (x1 + clen, y1), color, 2, cv2.LINE_AA)
                cv2.line(frame, (x1, y1), (x1, y1 + clen), color, 2, cv2.LINE_AA)
                cv2.line(frame, (x2, y1), (x2 - clen, y1), color, 2, cv2.LINE_AA)
                cv2.line(frame, (x2, y1), (x2, y1 + clen), color, 2, cv2.LINE_AA)
                cv2.line(frame, (x1, y2), (x1 + clen, y2), color, 2, cv2.LINE_AA)
                cv2.line(frame, (x1, y2), (x1, y2 - clen), color, 2, cv2.LINE_AA)
                cv2.line(frame, (x2, y2), (x2 - clen, y2), color, 2, cv2.LINE_AA)
                cv2.line(frame, (x2, y2), (x2, y2 - clen), color, 2, cv2.LINE_AA)
            elif bbox_style == "dashed":
                self._draw_dashed_line(frame, (x1, y1), (x2, y1), color, 2)
                self._draw_dashed_line(frame, (x2, y1), (x2, y2), color, 2)
                self._draw_dashed_line(frame, (x2, y2), (x1, y2), color, 2)
                self._draw_dashed_line(frame, (x1, y2), (x1, y1), color, 2)

            if is_scanning:
                continue
            disp_name = (name[:1].upper() if name else "?") if name_mode == "initial" else name
            poi_prefix = f"[POI P{poi_prio}] " if (is_poi and poi_prio) else ""
            tag = f"{poi_prefix}{disp_name} ({sim:.2f})" if show_conf else f"{poi_prefix}{disp_name}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            ty = max(th + 8, y1)
            rx1 = max(0, x1)
            ry1 = max(0, ty - th - 8)
            rx2 = min(fw, x1 + tw + 10)
            ry2 = min(fh, ty)

            # Semi-transparent tinted background behind label name
            if rx2 > rx1 and ry2 > ry1:
                roi = frame[ry1:ry2, rx1:rx2]
                bg_patch = roi.copy()
                bg_patch[:] = color
                cv2.addWeighted(bg_patch, 0.52, roi, 0.48, 0, roi)

            cv2.putText(
                frame,
                tag,
                (rx1 + 5, ry2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    @staticmethod
    def _resolved_while_waiting(tracker, track_id, ticks: int):
        """Keep a known name on screen while more crops are still being collected."""
        name, sim, sticky = ("", 0.0, False)
        if tracker is not None and track_id is not None:
            name, sim, sticky = tracker.peek_identity(track_id)
        if name:
            return (name, sim, sticky, name, sim, True, False, 0)
        return ("", 0.0, False, "", 0.0, True, True, ticks)

    def _is_pose_acceptable(self, yaw: float, pitch: float, roll: float) -> bool:
        if self.fr_max_yaw_deg > 0 and abs(yaw) > self.fr_max_yaw_deg:
            return False
        if self.fr_max_pitch_deg > 0 and abs(pitch) > self.fr_max_pitch_deg:
            return False
        if self.fr_max_roll_deg > 0 and abs(roll) > self.fr_max_roll_deg:
            return False
        return True

    def _ai_worker(self):
        """Asynchronous AI detection + tracking + recognition loop; never blocks video playback."""
        last_seq = 0
        ai_win_start = time.time()
        ai_win_frames = 0

        while not self.stop_event.is_set():
            self._ai_wake.wait(timeout=0.15)
            self._ai_wake.clear()
            if self.stop_event.is_set():
                break

            with self._ai_lock:
                if self._ai_pending_seq == last_seq or self._ai_pending_frame is None:
                    continue
                frame = self._ai_pending_frame.copy()
                pending_vframe_idx = self._ai_pending_vframe_idx
                pending_video_key = self._ai_pending_video_key
                pending_cache_fp = self._ai_pending_cache_fp
                last_seq = self._ai_pending_seq

            self.engine.enter_inference()
            try:
                with self.engine.lock:
                    dets = self.engine.detect_faces(frame, conf_thresh=self.fr_det_conf)

                with self.lock:
                    tracker = self._tracker
                    cur_thresh = self.threshold
                    run_id = self._run_id
                    cam_title = (self.current_item_title or self.source_label or f"CAM-{self.slot_id + 1}").strip()
                if cam_title.startswith("YouTube: "):
                    cam_title = cam_title[len("YouTube: "):].strip()

                tracked = (
                    tracker.update(dets, frame)
                    if tracker is not None
                    else [(None, b, s, l) for b, s, l in dets]
                )

                faces_now = []
                overlays_now = []
                now_ts = time.time()
                now_iso = datetime.now(timezone.utc).isoformat()
                time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                with self.engine.lock:
                    cur_ai_idx = self.ai_frames_processed + 1
                    rgb_frame = None
                    batch_jobs = []
                    resolved_map = {}
                    frame_feats = {}
                    pose_map = {}

                    for i, (track_id, bbox, det_score, lms) in enumerate(tracked):
                        yaw, pitch, roll = self.engine.estimate_head_pose(lms)
                        pose_ok = self._is_pose_acceptable(yaw, pitch, roll)
                        pose_map[i] = (yaw, pitch, roll, pose_ok)

                        if tracker is not None and not tracker.should_run_fr(
                            track_id, cur_ai_idx
                        ):
                            name, sim, sticky_held = tracker.get_cached_identity(track_id)
                            resolved_map[i] = (name, sim, sticky_held, name, sim, True, False, 0)
                            if track_id is not None and track_id in self._track_embeddings:
                                frame_feats[i] = self._track_embeddings[track_id]
                        else:
                            is_locked_reverify = (
                                tracker is not None and tracker.is_locked(track_id)
                            )
                            if is_locked_reverify:
                                # Already recognized: fast single-frame re-check when pose is valid;
                                # keep cached label smoothly without flicker if pose is out of range.
                                if pose_ok:
                                    if rgb_frame is None:
                                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                    aligned = self.engine.align_face_rgb(rgb_frame, lms)
                                    batch_jobs.append((i, track_id, [aligned]))
                                else:
                                    name, sim, sticky_held = tracker.get_cached_identity(track_id)
                                    resolved_map[i] = (name, sim, sticky_held, name, sim, True, False, 0)
                                    if track_id is not None and track_id in self._track_embeddings:
                                        frame_feats[i] = self._track_embeddings[track_id]
                            elif track_id is not None and self.fr_batch_size > 1:
                                buf = self._track_crop_buffers.get(track_id)
                                if buf is None:
                                    buf = {
                                        "crops": [],
                                        "first_valid_frame": None,
                                        "last_frame": cur_ai_idx,
                                        "ticks": 0,
                                    }
                                    self._track_crop_buffers[track_id] = buf
                                buf["last_frame"] = cur_ai_idx
                                buf["ticks"] += 1
                                if pose_ok:
                                    if rgb_frame is None:
                                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                    aligned = self.engine.align_face_rgb(rgb_frame, lms)
                                    buf["crops"].append(aligned)
                                    if buf["first_valid_frame"] is None:
                                        buf["first_valid_frame"] = cur_ai_idx

                                ready_full = len(buf["crops"]) >= self.fr_batch_size
                                ready_timeout = (
                                    len(buf["crops"]) >= 1
                                    and buf["first_valid_frame"] is not None
                                    and (cur_ai_idx - buf["first_valid_frame"]) >= self.fr_batch_max_wait_frames
                                )
                                if ready_full or ready_timeout:
                                    crops_to_run = buf["crops"]
                                    del self._track_crop_buffers[track_id]
                                    batch_jobs.append((i, track_id, crops_to_run))
                                else:
                                    resolved_map[i] = self._resolved_while_waiting(
                                        tracker, track_id, buf["ticks"]
                                    )
                            else:
                                if pose_ok:
                                    if rgb_frame is None:
                                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                    aligned = self.engine.align_face_rgb(rgb_frame, lms)
                                    batch_jobs.append((i, track_id, [aligned]))
                                else:
                                    resolved_map[i] = self._resolved_while_waiting(
                                        tracker, track_id, cur_ai_idx
                                    )

                    if batch_jobs:
                        all_aligned = []
                        job_slices = []
                        for i, track_id, crops in batch_jobs:
                            start_idx = len(all_aligned)
                            all_aligned.extend(crops)
                            job_slices.append((i, track_id, start_idx, len(all_aligned)))

                        all_feats = self.engine.extract_embeddings_from_aligned(all_aligned)
                        for i, track_id, start_idx, end_idx in job_slices:
                            track_feats = all_feats[start_idx:end_idx]
                            raw_name, raw_sim, rep_feat = self.engine.match_embedding_batch(
                                track_feats, cur_thresh
                            )
                            frame_feats[i] = rep_feat
                            if track_id is not None:
                                self._track_embeddings[track_id] = rep_feat
                                if len(self._track_embeddings) > 300:
                                    self._track_embeddings.pop(next(iter(self._track_embeddings)))
                            if tracker is not None:
                                name, sim, sticky_held = tracker.record_fr_result(
                                    track_id, cur_ai_idx, raw_name, raw_sim
                                )
                            else:
                                name, sim, sticky_held = raw_name, raw_sim, False
                            resolved_map[i] = (
                                name,
                                sim,
                                sticky_held,
                                raw_name,
                                raw_sim,
                                False,
                                False,
                                0,
                            )

                    # Prune stale crop buffers for tracks that left the frame before reaching batch size
                    if self._track_crop_buffers:
                        stale_tids = [
                            tid
                            for tid, entry in self._track_crop_buffers.items()
                            if (cur_ai_idx - entry["last_frame"]) > 60
                        ]
                        for tid in stale_tids:
                            self._track_crop_buffers.pop(tid, None)

                    for i, (track_id, bbox, det_score, lms) in enumerate(tracked):
                        (
                            name,
                            sim,
                            sticky_held,
                            raw_name,
                            raw_sim,
                            fr_skipped_now,
                            is_buffering,
                            buf_tick,
                        ) = resolved_map[i]
                        if (not is_buffering) and name and name != "Unknown" and track_id is not None:
                            name, sim = self._remember_first_name(int(track_id), name, sim)
                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        is_known = (not is_buffering) and (name != "Unknown") and bool(name)
                        meta = self.engine.metadata.get(name, {}) if is_known else {}
                        thumb_url = self.engine.get_primary_thumb_url(name) if is_known else None
                        poi_info = self.engine._person_poi_info_locked(name) if is_known else {"is_poi": False, "priority": None, "poi_libraries": []}
                        enrolled_raw = meta.get("enrolled_at", "")
                        surv_time = enrolled_raw[:19].replace("T", " ") if enrolled_raw else time_str

                        yaw_deg, pitch_deg, roll_deg, pose_ok = pose_map.get(i, (0.0, 0.0, 0.0, True))
                        f_dict = {
                            "track_id": track_id,
                            "name": name,
                            "raw_name": raw_name,
                            "sticky_held": sticky_held,
                            "fr_skipped": fr_skipped_now,
                            "buffering": is_buffering,
                            "buffer_tick": buf_tick,
                            "yaw": yaw_deg,
                            "pitch": pitch_deg,
                            "roll": roll_deg,
                            "pose_ok": pose_ok,
                            "similarity": round(sim, 4),
                            "raw_similarity": round(raw_sim, 4),
                            "det_score": round(det_score, 4),
                            "bbox": [x1, y1, x2, y2],
                            "id_number": meta.get("id_number", ""),
                            "department": meta.get("department", ""),
                            "notes": meta.get("notes", ""),
                            "thumb_url": thumb_url,
                            "surv_time": surv_time,
                            "is_poi": poi_info["is_poi"],
                            "poi_priority": poi_info["priority"],
                            "poi_libraries": poi_info["poi_libraries"],
                            "run_id": run_id,
                        }
                        faces_now.append(f_dict)
                        overlays_now.append(
                            {
                                "bbox": [x1, y1, x2, y2],
                                "name": name,
                                "similarity": sim,
                                "sticky_held": sticky_held,
                                "buffering": is_buffering,
                                "buffer_tick": buf_tick,
                                "track_id": track_id,
                                "is_poi": poi_info["is_poi"],
                                "poi_priority": poi_info["priority"],
                                "lms": [[float(lx), float(ly)] for lx, ly in lms],
                            }
                        )

                ai_win_frames += 1
                if pending_video_key and pending_vframe_idx >= 0:
                    compact_entries = [
                        {
                            "t": f["track_id"],
                            "n": f["name"],
                            "s": f["similarity"],
                            "d": f["det_score"],
                            "b": f["bbox"],
                            "h": f["sticky_held"],
                            "buf": f["buffering"],
                            "bt": f["buffer_tick"],
                            "y": f["yaw"],
                            "p": f["pitch"],
                            "r": f["roll"],
                            "po": f["pose_ok"],
                        }
                        for f in faces_now
                    ]
                    save_snapshot = None
                    with self._rec_lock:
                        if (
                            self._active_video_key == pending_video_key
                            and self._active_cache_fp == pending_cache_fp
                        ):
                            self._recording_frames[pending_vframe_idx] = compact_entries
                            if len(self._recording_frames) % 150 == 0:
                                save_snapshot = dict(self._recording_frames)
                    if save_snapshot is not None and self.rec_cache is not None:
                        self.rec_cache.save(
                            pending_video_key,
                            pending_cache_fp,
                            save_snapshot,
                            meta={"title": cam_title},
                        )

                ai_elapsed = time.time() - ai_win_start
                if ai_elapsed >= 1.0:
                    cur_ai_fps = round(ai_win_frames / ai_elapsed, 1)
                    ai_win_start = time.time()
                    ai_win_frames = 0
                else:
                    cur_ai_fps = None

                to_enqueue = []
                with self.lock:
                    self.ai_frames_processed += 1
                    self.total_detections += len(faces_now)
                    if cur_ai_fps is not None:
                        self.ai_fps = cur_ai_fps
                    self.current_faces = faces_now
                    self._overlay_faces = overlays_now
                    self._overlay_ts = time.time()

                    for idx_f, f in enumerate(faces_now):
                        if f.get("buffering"):
                            continue
                        key = f"{f['track_id']}:{f['name']}"
                        if now_ts - self._last_event_time.get(key, 0.0) >= self.event_cooldown:
                            self._last_event_time[key] = now_ts
                            to_enqueue.append(
                                (
                                    frame,
                                    f,
                                    frame_feats.get(idx_f),
                                    cam_title,
                                    now_iso,
                                    time_str,
                                    self.frames_processed,
                                )
                            )

                for job in to_enqueue:
                    if self._io_queue.full():
                        try:
                            self._io_queue.get_nowait()
                        except Exception:
                            pass
                    try:
                        self._io_queue.put_nowait(job)
                    except Exception:
                        pass
            except Exception:
                pass
            finally:
                self.engine.exit_inference()

    def _io_worker(self):
        """Background I/O worker for face crops, panoramic snapshots, alarms, and candidate clustering."""
        while not self.stop_event.is_set():
            try:
                job = self._io_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            raw_frame, f, feat_vec, cam_title, now_iso, time_str, frame_idx = job
            try:
                cap_url = self._save_face_crop(raw_frame, f["bbox"]) if raw_frame is not None else None
                ev_entry = {
                    "timestamp": now_iso,
                    "frame": frame_idx,
                    "track_id": f["track_id"],
                    "name": f["name"],
                    "sticky_held": f["sticky_held"],
                    "similarity": f["similarity"],
                    "id_number": f["id_number"],
                    "department": f["department"],
                    "thumb_url": f["thumb_url"],
                    "capture_url": cap_url,
                    "camera": cam_title,
                    "slot_id": self.slot_id,
                }
                cap_entry = None
                alarm_entry = None

                if cap_url:
                    is_unknown = f["name"] == "Unknown"
                    score_pct = (
                        round(f["det_score"] * 100.0, 2)
                        if is_unknown
                        else round(f["similarity"] * 100.0, 2)
                    )
                    pano_url = self._save_panoramic_snapshot(raw_frame, f["bbox"]) if raw_frame is not None else cap_url
                    cap_entry = {
                        "id": uuid.uuid4().hex[:10],
                        "timestamp": now_iso,
                        "time_str": time_str,
                        "capture_url": cap_url,
                        "name": f["name"],
                        "is_unknown": is_unknown,
                        "similarity": score_pct,
                        "track_id": f["track_id"],
                        "camera": cam_title,
                        "slot_id": self.slot_id,
                    }
                    alarm_uid = uuid.uuid4().hex[:10]
                    alarm_no = f"JQ110000{datetime.now().strftime('%Y%m%d%H%M%S')}{self.slot_id}"
                    area_name = "Local Video" if self.slot_id == 0 else f"YouTube Channel {self.slot_id + 1}"
                    is_poi = bool(f.get("is_poi")) and not is_unknown
                    poi_prio = f.get("poi_priority") if is_poi else None
                    poi_libs = list(f.get("poi_libraries") or []) if is_poi else []
                    prio_names = {1: "Critical", 2: "High", 3: "Medium", 4: "Low", 5: "Info"}
                    alarm_level_str = (
                        f"POI P{poi_prio} ({prio_names.get(poi_prio, 'Alert')})"
                        if is_poi and poi_prio
                        else ("Level 2" if is_unknown else "Level 1")
                    )
                    alarm_type_str = (
                        "POI Watchlist alarm"
                        if is_poi
                        else ("Unknown face alarm" if is_unknown else "Surveillance library alarm")
                    )
                    alarm_entry = {
                        "id": alarm_uid,
                        "alarm_no": alarm_no,
                        "timestamp": now_iso,
                        "time_str": time_str,
                        "surveillance_time": f.get("surv_time") or time_str,
                        "alarm_level": alarm_level_str,
                        "alarm_type": alarm_type_str,
                        "library": "Stranger / Unknown" if is_unknown else (f["department"] or "V.I.P. library"),
                        "status": "unconfirmed",
                        "handling_status": "Awaiting confirmation",
                        "collected": False,
                        "handling_log": [
                            {"time": time_str, "action": "Alarm triggered", "operator": "System"}
                        ],
                        "is_unknown": is_unknown,
                        "is_poi": is_poi,
                        "poi_priority": poi_prio,
                        "poi_libraries": poi_libs,
                        "camera": cam_title,
                        "area_name": area_name,
                        "slot_id": self.slot_id,
                        "name": f["name"],
                        "id_number": (f"Track #{f['track_id']}" if f["track_id"] is not None else "Unregistered") if is_unknown else (f["id_number"] or "Enrolled"),
                        "notes": f.get("notes", ""),
                        "similarity": score_pct,
                        "capture_url": cap_url,
                        "panoramic_url": pano_url or cap_url,
                        "ref_url": None if is_unknown else (f["thumb_url"] or cap_url),
                        "track_id": f["track_id"],
                        "cumulative_alarms": 1,
                    }

                with self.lock:
                    self.recent_events.appendleft(ev_entry)
                    if cap_entry is not None:
                        self.total_captures_today += 1
                        self.recent_captures.appendleft(cap_entry)
                    if alarm_entry is not None:
                        self.alarms.appendleft(alarm_entry)

                if self.on_event_cb and (cap_entry is not None or alarm_entry is not None):
                    self.on_event_cb(cap_entry, alarm_entry, feat_vec)

                if (
                    cap_url
                    and f["name"] == "Unknown"
                    and self.candidate_clusterer is not None
                    and feat_vec is not None
                ):
                    self.candidate_clusterer.add_unknown(
                        embedding=feat_vec,
                        capture_url=cap_url,
                        camera=cam_title,
                        det_score=f["det_score"],
                        timestamp=now_iso,
                        library_group=(
                            self.get_library_group_cb()
                            if self.get_library_group_cb is not None
                            else "Friends Cast"
                        ),
                        track_id=f.get("track_id"),
                        slot_id=self.slot_id,
                        run_id=f.get("run_id"),
                    )
                elif (
                    cap_url
                    and f.get("name")
                    and f["name"] != "Unknown"
                    and f.get("track_id") is not None
                    and f.get("run_id") is not None
                    and self.candidate_clusterer is not None
                ):
                    taken = self.candidate_clusterer.take_track_samples(
                        self.slot_id, f["run_id"], f["track_id"]
                    )
                    if taken and self.on_track_resolved_cb is not None:
                        self.on_track_resolved_cb(self.slot_id, f["name"], f["similarity"], taken)
            except Exception:
                pass

    def get_status(self) -> dict:
        with self.lock:
            fr_stats = (
                self._tracker.get_fr_stats()
                if self._tracker is not None
                else {"fr_run": 0, "fr_skipped": 0, "fr_saved_pct": 0.0}
            )
            title = self.current_item_title or self.source_label
            if title.startswith("YouTube: "):
                title = title[len("YouTube: "):].strip()
            return {
                "slot_id": self.slot_id,
                "running": self.running,
                "source": self.source_label,
                "display_title": title,
                "playlist_title": self.playlist_title,
                "playlist_total": len(self.playlist),
                "playlist_index": self.playlist_index + 1 if self.playlist else 0,
                "current_item_title": self.current_item_title,
                "threshold": self.threshold,
                "loop": self.loop,
                "tracker_type": self.tracker_type,
                "sticky_identity": self.sticky_identity,
                "fr_batch_size": self.fr_batch_size,
                "fr_batch_max_wait_frames": self.fr_batch_max_wait_frames,
                "fr_max_yaw_deg": self.fr_max_yaw_deg,
                "fr_max_pitch_deg": self.fr_max_pitch_deg,
                "fr_max_roll_deg": self.fr_max_roll_deg,
                "fr_det_conf": self.fr_det_conf,
                "fr_reverify_skip_frames": self.fr_reverify_skip_frames,
                "cache_hit": self.cache_hit,
                "cached_frames": self.cached_frames_count,
                "fps": self.fps,
                "ai_fps": self.ai_fps,
                "frames_processed": self.frames_processed,
                "total_detections": self.total_detections,
                **fr_stats,
                "error": self.error,
                "has_frame": self.latest_jpeg is not None,
                "current_faces": list(self.current_faces),
                "recent_events": list(self.recent_events),
                "recent_captures": list(self.recent_captures),
                "total_captures_today": self.total_captures_today,
                "alarms": list(self.alarms),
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
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            elif not running:
                break
            else:
                time.sleep(0.03)


class MultiStreamManager:
    """Manages 4 concurrent real-time video streams for the 2x2 surveillance grid."""

    def __init__(
        self,
        engine: FaceRecognitionEngine,
        project_root: Path,
        candidate_clusterer=None,
        analytics_db=None,
    ):
        self.engine = engine
        self.project_root = project_root
        self.candidate_clusterer = candidate_clusterer
        self.analytics_db = analytics_db
        self.yt_cache = YouTubeVideoCache(project_root)
        self.rec_cache = RecognitionResultCache(project_root)
        self.lock = threading.RLock()

        friends_path = str(project_root / "samples" / "videos" / "Friends.mp4")
        self.presets_path = project_root / "outputs" / "stream_presets.json"
        self._builtin_presets: Dict[str, dict] = {
            "friends_cast": {
                "id": "friends_cast",
                "name": "Friends Cast",
                "sources": [
                    {"slot_id": 0, "source": friends_path, "label": "Friends.mp4", "location_name": "Central Perk Cafe", "lat": 40.7324, "lng": -74.0053},
                    {"slot_id": 1, "source": "https://www.youtube.com/watch?v=8YIDIEQqLPU", "label": "YouTube Stream 2", "location_name": "Greenwich Village Gate", "lat": 40.7336, "lng": -74.0027},
                    {"slot_id": 2, "source": "https://www.youtube.com/watch?v=XbywiblA1eQ", "label": "YouTube Stream 3", "location_name": "Washington Square North", "lat": 40.7308, "lng": -73.9973},
                    {"slot_id": 3, "source": "https://www.youtube.com/watch?v=UJHa8Bjjy1k", "label": "YouTube Stream 4", "location_name": "SoHo Main Lobby", "lat": 40.7233, "lng": -74.0030},
                ],
            },
            "lapor_pak": {
                "id": "lapor_pak",
                "name": "Lapor Pak",
                "sources": [
                    {"slot_id": 0, "source": "https://www.youtube.com/watch?v=r25Qvn9k60M", "label": "Lapor Pak 1", "location_name": "Studio Tendean Lobby", "lat": -6.2425, "lng": 106.8266},
                    {"slot_id": 1, "source": "https://www.youtube.com/watch?v=2Yjw_E2xsW0", "label": "Lapor Pak 2", "location_name": "Sudirman Central Gate", "lat": -6.2241, "lng": 106.8098},
                    {"slot_id": 2, "source": "https://www.youtube.com/watch?v=6QbiRY_2t10", "label": "Lapor Pak 3", "location_name": "Senayan Plaza Entrance", "lat": -6.2273, "lng": 106.7991},
                    {"slot_id": 3, "source": "https://www.youtube.com/watch?v=Y8XVY876pYQ", "label": "Lapor Pak 4", "location_name": "Thamrin Hub Station", "lat": -6.1944, "lng": 106.8229},
                ],
            },
            "lapor_pak_short": {
                "id": "lapor_pak_short",
                "name": "Lapor Pak Short",
                "type": "youtube_playlist",
                "playlist_url": "https://www.youtube.com/playlist?list=PLcChtL2IZ8sA",
                "max_items": 50,
                "location_name": "Studio Tendean Short",
                "lat": -6.2425,
                "lng": 106.8266,
            },
        }
        self.presets: Dict[str, dict] = {}
        self.active_preset_id: str = "friends_cast"
        self._load_presets()
        active_p = self.presets[self.active_preset_id]
        self.default_sources = (
            [dict(s) for s in active_p.get("sources", [])]
            if active_p.get("type") != "youtube_playlist"
            else [
                {
                    "slot_id": i,
                    "source": active_p.get("playlist_url", ""),
                    "label": f"{active_p['name']} {i + 1}",
                    "location_name": active_p.get("location_name") or active_p["name"],
                    "lat": active_p.get("lat", -6.2088),
                    "lng": active_p.get("lng", 106.8229),
                }
                for i in range(4)
            ]
        )

        self.recent_captures: deque = deque(maxlen=80)
        self.alarms: deque = deque(maxlen=150)
        self.total_captures_today = 0
        self.total_alarms_today = 0
        self.person_alarm_counts: Dict[str, int] = {}
        self.capture_embeddings: Dict[str, object] = {}

        # Sequential 1 -> 2 -> ... -> N -> 1 auto-cycle state
        self.auto_cycle: bool = False
        self.active_cycle_slot: Optional[int] = None
        self.active_cycle_source_idx: int = 0
        self._cycle_gen: int = 0
        self._cycle_consecutive_failures: int = 0
        self._cycle_config: dict = {
            "threshold": 0.40,
            "tracker_type": "bytetrack",
            "sticky_identity": True,
        }

        self.slots: List[LiveStreamManager] = [
            LiveStreamManager(
                engine=engine,
                slot_id=i,
                event_cooldown=5.0,
                on_event_cb=self._on_slot_event,
                on_finish_cb=self._on_slot_finished,
                get_library_group_cb=self.get_active_preset_name,
                candidate_clusterer=candidate_clusterer,
                yt_cache=self.yt_cache,
                rec_cache=self.rec_cache,
            )
            for i in range(4)
        ]
        active_threshold = float(getattr(engine, "threshold", 0.40))
        self._cycle_config["threshold"] = active_threshold
        for slot in self.slots:
            slot.threshold = active_threshold
            slot.on_playback_end_cb = self._on_playback_end
            slot.on_track_resolved_cb = self._on_track_resolved

    def _load_presets(self):
        loaded: Dict[str, dict] = {}
        if self.presets_path.exists():
            try:
                raw = json.loads(self.presets_path.read_text(encoding="utf-8"))
                items = raw.get("presets", []) if isinstance(raw, dict) else []
                for p in items:
                    pid = str(p.get("id") or "").strip()
                    name = str(p.get("name") or "").strip()
                    ptype = str(p.get("type") or "manual").strip()
                    if not pid or not name:
                        continue
                    if ptype == "youtube_playlist":
                        pl_url = str(p.get("playlist_url") or "").strip()
                        if not pl_url:
                            continue
                        loaded[pid] = {
                            "id": pid,
                            "name": name,
                            "type": "youtube_playlist",
                            "playlist_url": pl_url,
                            "max_items": max(4, min(100, int(p.get("max_items") or 50))),
                            "location_name": str(p.get("location_name") or name).strip(),
                            "lat": float(p["lat"]) if p.get("lat") is not None else -6.2088,
                            "lng": float(p["lng"]) if p.get("lng") is not None else 106.8229,
                        }
                        continue
                    srcs = p.get("sources") or []
                    if len(srcs) >= 4:
                        norm_srcs = []
                        for idx, s in enumerate(srcs):
                            src_val = str(s.get("source") if isinstance(s, dict) else s).strip()
                            if not src_val:
                                continue
                            lbl_val = (
                                str(s.get("label") or "").strip()
                                if isinstance(s, dict)
                                else ""
                            ) or f"{name} {idx + 1}"
                            builtin_src = (
                                self._builtin_presets.get(pid, {}).get("sources", [])
                            )
                            fallback = builtin_src[idx] if idx < len(builtin_src) else {}
                            loc_name = (
                                str(s.get("location_name") or "").strip()
                                if isinstance(s, dict)
                                else ""
                            ) or fallback.get("location_name") or lbl_val
                            lat_val = s.get("lat") if isinstance(s, dict) and s.get("lat") is not None else fallback.get("lat")
                            lng_val = s.get("lng") if isinstance(s, dict) and s.get("lng") is not None else fallback.get("lng")
                            if lat_val is None or lng_val is None:
                                lat_val = round(-6.2088 + (idx % 6) * 0.0065, 5)
                                lng_val = round(106.8229 + (idx % 5) * 0.0055, 5)
                            norm_srcs.append(
                                {
                                    "slot_id": idx % 4,
                                    "source": src_val,
                                    "label": lbl_val,
                                    "location_name": loc_name,
                                    "lat": float(lat_val),
                                    "lng": float(lng_val),
                                }
                            )
                        if len(norm_srcs) >= 4:
                            loaded[pid] = {"id": pid, "name": name, "type": "manual", "sources": norm_srcs}
                active = str(raw.get("active_preset_id") or "").strip() if isinstance(raw, dict) else ""
                if loaded:
                    self.presets = loaded
                    self.active_preset_id = active if active in loaded else next(iter(loaded.keys()))
                    return
            except Exception:
                pass
        self.presets = {
            k: {"id": v["id"], "name": v["name"], "sources": [dict(s) for s in v["sources"]]}
            for k, v in self._builtin_presets.items()
        }
        self.active_preset_id = "friends_cast"
        self._save_presets_locked()

    def _save_presets_locked(self):
        try:
            self.presets_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "active_preset_id": self.active_preset_id,
                "presets": list(self.presets.values()),
            }
            tmp = self.presets_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.presets_path)
        except Exception:
            pass

    @staticmethod
    def _normalize_preset_urls(
        name: str,
        urls: List[str],
        labels: Optional[List[str]] = None,
        locations: Optional[List[dict]] = None,
    ) -> List[dict]:
        lbl_list = labels if isinstance(labels, list) else []
        loc_list = locations if isinstance(locations, list) else []
        out = []
        for idx, raw_u in enumerate(urls or []):
            u = str(raw_u or "").strip()
            if not u:
                continue
            raw_lbl = str(lbl_list[idx] or "").strip() if idx < len(lbl_list) else ""
            loc_obj = loc_list[idx] if idx < len(loc_list) and isinstance(loc_list[idx], dict) else {}
            pos = len(out)
            lbl = raw_lbl or f"{name} {pos + 1}"
            loc_name = str(loc_obj.get("location_name") or "").strip() or lbl
            try:
                lat = float(loc_obj["lat"]) if loc_obj.get("lat") not in (None, "") else round(-6.2088 + (pos % 6) * 0.0065, 5)
                lng = float(loc_obj["lng"]) if loc_obj.get("lng") not in (None, "") else round(106.8229 + (pos % 5) * 0.0055, 5)
            except (TypeError, ValueError):
                lat = round(-6.2088 + (pos % 6) * 0.0065, 5)
                lng = round(106.8229 + (pos % 5) * 0.0055, 5)
            out.append(
                {
                    "slot_id": pos % 4,
                    "source": u,
                    "label": lbl,
                    "location_name": loc_name,
                    "lat": lat,
                    "lng": lng,
                }
            )
        if len(out) < 4:
            raise ValueError("A preset must include at least 4 video/YouTube URLs")
        return out

    def _build_slot_playlist(self, slot_id: int) -> tuple[str, str, Optional[List[dict]]]:
        """Distribute N>=4 preset sources round-robin across the 4 slots for 2x2/3x3 playback."""
        slot_srcs = [s for idx, s in enumerate(self.default_sources) if idx % 4 == slot_id]
        if not slot_srcs:
            slot_srcs = [self.default_sources[slot_id % len(self.default_sources)]]
        first = slot_srcs[0]
        if len(slot_srcs) == 1:
            return first["source"], first["label"], None
        pl = [
            {
                "url": s["source"],
                "direct_url": None if is_youtube_url(s["source"]) else s["source"],
                "title": s["label"],
                "is_live": False,
                "is_youtube": is_youtube_url(s["source"]),
            }
            for s in slot_srcs
        ]
        return first["source"], first["label"], pl

    def _resolve_preset_sources(self, preset: dict) -> List[dict]:
        """Resolve sources for a preset (dynamically fetching YouTube playlist entries when type=='youtube_playlist')."""
        if preset.get("type") != "youtube_playlist":
            return [dict(s) for s in (preset.get("sources") or [])]
        pl_url = str(preset.get("playlist_url") or "").strip()
        max_items = max(4, min(100, int(preset.get("max_items") or 50)))
        entries, _ = resolve_youtube_source(pl_url, max_items=max_items)
        if not entries:
            raise RuntimeError("YouTube playlist returned no playable videos")
        loc_name = preset.get("location_name") or preset.get("name") or "YouTube Playlist"
        lat = preset.get("lat", -6.2088)
        lng = preset.get("lng", 106.8229)
        res = [
            {
                "slot_id": idx % 4,
                "source": e["url"],
                "label": str(e.get("title") or "").strip() or f"{preset['name']} {idx + 1}",
                "location_name": loc_name,
                "lat": lat,
                "lng": lng,
            }
            for idx, e in enumerate(entries)
            if e.get("url")
        ]
        self.yt_cache.enqueue([s["source"] for s in res])
        return res

    def get_active_preset_name(self) -> str:
        with self.lock:
            p = self.presets.get(self.active_preset_id)
            return p["name"] if p else "Friends Cast"

    def schedule_gallery_claim(self) -> None:
        from web.unknown_resolve import schedule_claim

        schedule_claim(
            self.engine,
            self.candidate_clusterer,
            self.analytics_db,
            self._lookup_slot_location,
        )

    def _on_playback_end(self, slot_id: int):
        self.schedule_gallery_claim()

    def _on_track_resolved(self, slot_id: int, person_name: str, similarity: float, samples):
        from web.unknown_resolve import record_resolved_sightings

        record_resolved_sightings(
            self.analytics_db,
            person_name,
            float(similarity),
            samples,
            self._lookup_slot_location,
        )

    def _on_slot_finished(self, slot_id: int, reason: str, error_msg: str):
        with self.lock:
            if not self.auto_cycle or self.active_cycle_slot != slot_id:
                return
            total_srcs = max(1, len(self.default_sources))
            if reason == "error":
                self._cycle_consecutive_failures += 1
                if self._cycle_consecutive_failures >= total_srcs:
                    self.auto_cycle = False
                    self.active_cycle_slot = None
                    return
            else:
                self._cycle_consecutive_failures = 0

            next_src_idx = (self.active_cycle_source_idx + 1) % total_srcs
            next_slot = next_src_idx % len(self.slots)
            gen = self._cycle_gen
            cfg = dict(self._cycle_config)
            self.active_cycle_source_idx = next_src_idx
            self.active_cycle_slot = next_slot
            delay = 1.5 if reason == "error" else 0.0

        def _advance():
            if delay > 0:
                time.sleep(delay)
            with self.lock:
                if not self.auto_cycle or self._cycle_gen != gen:
                    return
                active_p = dict(self.presets.get(self.active_preset_id, {}))
            # Auto-refresh live YouTube playlist when wrapping back to video #1
            if next_src_idx == 0 and active_p.get("type") == "youtube_playlist":
                try:
                    fresh = self._resolve_preset_sources(active_p)
                    if fresh:
                        with self.lock:
                            if self.auto_cycle and self._cycle_gen == gen:
                                self.default_sources = fresh
                except Exception:
                    pass
            with self.lock:
                if not self.auto_cycle or self._cycle_gen != gen:
                    return
                src_cfg = self.default_sources[next_src_idx % max(1, len(self.default_sources))]
            self.slots[slot_id].stop()
            with self.lock:
                if not self.auto_cycle or self._cycle_gen != gen:
                    return
            self.slots[next_slot].start(
                source=src_cfg["source"],
                source_label=src_cfg["label"],
                threshold=cfg["threshold"],
                loop=False,
                tracker_type=cfg["tracker_type"],
                sticky_identity=cfg["sticky_identity"],
            )

        threading.Thread(target=_advance, daemon=True).start()

    def start_cycle(
        self,
        slot_id: int = 0,
        threshold: float = 0.40,
        tracker_type: str = "bytetrack",
        sticky_identity: bool = True,
        source: Optional[str] = None,
        source_label: Optional[str] = None,
        is_live_stream: bool = False,
        playlist: Optional[List[dict]] = None,
        playlist_title: str = "",
    ) -> dict:
        if slot_id < 0 or slot_id >= len(self.slots):
            raise IndexError(f"Invalid slot_id: {slot_id}")
        with self.lock:
            self._cycle_gen += 1
            self.auto_cycle = True
            self.active_cycle_slot = slot_id
            self.active_cycle_source_idx = slot_id % max(1, len(self.default_sources))
            self._cycle_consecutive_failures = 0
            self._cycle_config = {
                "threshold": threshold,
                "tracker_type": tracker_type,
                "sticky_identity": sticky_identity,
            }
            cfg = self.default_sources[self.active_cycle_source_idx]
        for i, slot in enumerate(self.slots):
            if i != slot_id and slot.running:
                slot.stop()
        src = source or cfg["source"]
        lbl = source_label or cfg["label"]
        self.slots[slot_id].start(
            source=src,
            source_label=lbl,
            threshold=threshold,
            loop=False,
            tracker_type=tracker_type,
            sticky_identity=sticky_identity,
            is_live_stream=is_live_stream,
            playlist=playlist,
            playlist_title=playlist_title,
        )
        return {
            "slot_id": slot_id,
            "active_slot": slot_id,
            "auto_cycle": True,
            "status": "started",
            "source": lbl,
        }

    def on_recognizer_switched(self, threshold: float):
        """Apply the active model's threshold and drop identities from the previous embedding space."""
        saved = max(0.0, min(1.0, float(threshold)))
        with self.lock:
            self._cycle_config["threshold"] = saved
            self.capture_embeddings.clear()
        for slot in self.slots:
            slot.update_config(threshold=saved)
            slot.on_faces_changed()
        try:
            self.rec_cache.clear()
        except Exception:
            pass

    def stop_cycle(self) -> dict:
        with self.lock:
            self._cycle_gen += 1
            self.auto_cycle = False
            self.active_cycle_slot = None
            self._cycle_consecutive_failures = 0
        for slot in self.slots:
            if slot.running:
                slot.update_config(loop=True)
        return {"auto_cycle": False, "active_slot": None}

    def list_presets(self, include_sources: bool = False) -> List[dict]:
        with self.lock:
            out = []
            for p in self.presets.values():
                is_pl = p.get("type") == "youtube_playlist"
                item = {
                    "id": p["id"],
                    "name": p["name"],
                    "type": "youtube_playlist" if is_pl else "manual",
                    "count": 0 if is_pl else len(p.get("sources") or []),
                }
                if is_pl:
                    item["playlist_url"] = p.get("playlist_url", "")
                    item["max_items"] = int(p.get("max_items") or 50)
                    item["location_name"] = p.get("location_name") or p["name"]
                    item["lat"] = p.get("lat")
                    item["lng"] = p.get("lng")
                if include_sources:
                    srcs = p.get("sources") or []
                    item["sources"] = [dict(s) for s in srcs]
                    item["urls"] = [s["source"] for s in srcs]
                out.append(item)
            return out

    def create_preset(
        self,
        name: str,
        urls: Optional[List[str]] = None,
        labels: Optional[List[str]] = None,
        locations: Optional[List[dict]] = None,
        preset_type: str = "manual",
        playlist_url: str = "",
        max_items: int = 50,
        location_name: str = "",
        lat: Optional[float] = None,
        lng: Optional[float] = None,
    ) -> dict:
        ptype = "youtube_playlist" if str(preset_type or "").strip() == "youtube_playlist" else "manual"
        pl_url = str(playlist_url or "").strip()

        clean_name = re.sub(r"[^a-zA-Z0-9_\- &]+", "", (name or "")).strip()
        if ptype == "youtube_playlist":
            if not pl_url or not is_youtube_playlist_url(pl_url):
                raise ValueError("Please provide a valid YouTube playlist URL (must include list=... or /playlist)")
            if not clean_name:
                _, src_title = resolve_youtube_source(pl_url, max_items=4)
                pl_title = src_title[len("Playlist: "):].strip() if src_title.startswith("Playlist: ") else src_title
                clean_name = re.sub(r"[^a-zA-Z0-9_\- &]+", " ", pl_title).strip()
                clean_name = re.sub(r"\s+", " ", clean_name) or "YouTube Playlist"
            preset_obj = {
                "id": "",
                "name": clean_name,
                "type": "youtube_playlist",
                "playlist_url": pl_url,
                "max_items": max(4, min(100, int(max_items or 50))),
                "location_name": (location_name or "").strip() or clean_name,
                "lat": float(lat) if lat not in (None, "") else -6.2088,
                "lng": float(lng) if lng not in (None, "") else 106.8229,
            }
        else:
            if not clean_name:
                raise ValueError("Preset name is required")
            sources = self._normalize_preset_urls(clean_name, urls or [], labels=labels, locations=locations)
            preset_obj = {
                "id": "",
                "name": clean_name,
                "type": "manual",
                "sources": sources,
            }

        with self.lock:
            if any(p["name"].lower() == clean_name.lower() for p in self.presets.values()):
                raise FileExistsError(f"Preset '{clean_name}' already exists")
            slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_") or "preset"
            pid = slug
            suffix = 2
            while pid in self.presets:
                pid = f"{slug}_{suffix}"
                suffix += 1
            preset_obj["id"] = pid
            self.presets[pid] = preset_obj
            self._save_presets_locked()
            return dict(preset_obj)

    def update_preset(
        self,
        preset_id: str,
        name: str,
        urls: Optional[List[str]] = None,
        labels: Optional[List[str]] = None,
        locations: Optional[List[dict]] = None,
        preset_type: str = "manual",
        playlist_url: str = "",
        max_items: int = 50,
        location_name: str = "",
        lat: Optional[float] = None,
        lng: Optional[float] = None,
        mode: str = "1x1",
        threshold: float = 0.40,
        tracker_type: str = "bytetrack",
        sticky_identity: bool = True,
    ) -> dict:
        ptype = "youtube_playlist" if str(preset_type or "").strip() == "youtube_playlist" else "manual"
        pl_url = str(playlist_url or "").strip()
        clean_name = re.sub(r"[^a-zA-Z0-9_\- &]+", "", (name or "")).strip()

        if ptype == "youtube_playlist":
            if not pl_url or not is_youtube_playlist_url(pl_url):
                raise ValueError("Please provide a valid YouTube playlist URL (must include list=... or /playlist)")
            if not clean_name:
                _, src_title = resolve_youtube_source(pl_url, max_items=4)
                pl_title = src_title[len("Playlist: "):].strip() if src_title.startswith("Playlist: ") else src_title
                clean_name = re.sub(r"[^a-zA-Z0-9_\- &]+", " ", pl_title).strip()
                clean_name = re.sub(r"\s+", " ", clean_name) or "YouTube Playlist"
            updated_obj = {
                "id": preset_id,
                "name": clean_name,
                "type": "youtube_playlist",
                "playlist_url": pl_url,
                "max_items": max(4, min(100, int(max_items or 50))),
                "location_name": (location_name or "").strip() or clean_name,
                "lat": float(lat) if lat not in (None, "") else -6.2088,
                "lng": float(lng) if lng not in (None, "") else 106.8229,
            }
        else:
            if not clean_name:
                raise ValueError("Preset name is required")
            sources = self._normalize_preset_urls(clean_name, urls or [], labels=labels, locations=locations)
            updated_obj = {
                "id": preset_id,
                "name": clean_name,
                "type": "manual",
                "sources": sources,
            }

        was_active = False
        with self.lock:
            if preset_id not in self.presets:
                raise KeyError(f"Unknown preset: {preset_id}")
            if any(
                pid != preset_id and p["name"].lower() == clean_name.lower()
                for pid, p in self.presets.items()
            ):
                raise FileExistsError(f"Preset '{clean_name}' already exists")
            self.presets[preset_id] = updated_obj
            was_active = (self.active_preset_id == preset_id)
            if was_active and ptype == "manual":
                self.default_sources = [dict(s) for s in updated_obj["sources"]]
            self._save_presets_locked()

        if was_active:
            self.select_preset(
                preset_id=preset_id,
                mode=mode,
                threshold=threshold,
                tracker_type=tracker_type,
                sticky_identity=sticky_identity,
            )
        return {**dict(updated_obj), "restarted": was_active}

    def delete_preset(self, preset_id: str, mode: str = "1x1") -> dict:
        switched_to = None
        with self.lock:
            if preset_id not in self.presets:
                raise KeyError(f"Unknown preset: {preset_id}")
            if len(self.presets) <= 1:
                raise ValueError("Cannot delete the last remaining preset")
            del self.presets[preset_id]
            if self.active_preset_id == preset_id:
                switched_to = next(iter(self.presets.keys()))
                self.active_preset_id = switched_to
                if self.presets[switched_to].get("type") != "youtube_playlist":
                    self.default_sources = [dict(s) for s in self.presets[switched_to].get("sources") or []]
            self._save_presets_locked()
        if switched_to is not None:
            self.select_preset(preset_id=switched_to, mode=mode)
        return {"deleted": preset_id, "active_preset": self.active_preset_id}

    def select_preset(
        self,
        preset_id: str,
        mode: str = "1x1",
        threshold: float = 0.40,
        tracker_type: str = "bytetrack",
        sticky_identity: bool = True,
    ) -> dict:
        with self.lock:
            if preset_id not in self.presets:
                raise KeyError(f"Unknown preset: {preset_id}")
            preset_copy = dict(self.presets[preset_id])

        resolved_sources = self._resolve_preset_sources(preset_copy)
        # Pre-download all YouTube videos in this preset to outputs/yt_cache in the background
        self.yt_cache.enqueue([s["source"] for s in resolved_sources if is_youtube_url(s.get("source", ""))])
        self.stop_all()
        with self.lock:
            self.active_preset_id = preset_id
            self.default_sources = resolved_sources
            self._save_presets_locked()
        for slot in self.slots:
            with slot.lock:
                slot.source = ""
                slot.source_label = ""
                slot.current_item_title = ""
                slot.error = ""
                slot.latest_jpeg = None

        if mode == "1x1":
            self.start_cycle(
                slot_id=0,
                threshold=threshold,
                tracker_type=tracker_type,
                sticky_identity=sticky_identity,
            )
        else:
            self.start_all(
                threshold=threshold,
                loop=True,
                tracker_type=tracker_type,
                sticky_identity=sticky_identity,
                force_restart=True,
            )
        return {
            "status": "switched",
            "preset_id": preset_id,
            "preset_name": self.presets[preset_id]["name"],
            "mode": mode,
            "auto_cycle": self.auto_cycle,
            "active_slot": self.active_cycle_slot,
        }

    def list_cctv_locations(self) -> List[dict]:
        """Return all CCTV streams across presets with their GPS coordinates."""
        with self.lock:
            out = []
            for pid, p in self.presets.items():
                for idx, s in enumerate(p.get("sources") or []):
                    out.append(
                        {
                            "preset_id": pid,
                            "preset_name": p["name"],
                            "source_idx": idx,
                            "slot_id": s.get("slot_id", idx % 4),
                            "camera": s.get("label") or f"{p['name']} {idx + 1}",
                            "source": s.get("source") or "",
                            "location_name": s.get("location_name") or s.get("label") or f"CCTV {idx + 1}",
                            "lat": s.get("lat"),
                            "lng": s.get("lng"),
                            "is_active_preset": pid == self.active_preset_id,
                        }
                    )
            return out

    def update_cctv_location(
        self,
        preset_id: str,
        source_idx: int,
        location_name: str,
        lat: float,
        lng: float,
    ) -> dict:
        with self.lock:
            if preset_id not in self.presets:
                raise KeyError(f"Preset not found: {preset_id}")
            srcs = self.presets[preset_id].get("sources") or []
            if source_idx < 0 or source_idx >= len(srcs):
                raise IndexError(f"Invalid source_idx: {source_idx}")
            s = srcs[source_idx]
            s["location_name"] = location_name.strip() or s.get("label") or f"CCTV {source_idx + 1}"
            s["lat"] = float(lat)
            s["lng"] = float(lng)
            if preset_id == self.active_preset_id:
                self.default_sources = [dict(x) for x in srcs]
            self._save_presets_locked()
            updated = dict(s)
        if self.analytics_db is not None:
            self.analytics_db.update_camera_location(
                updated.get("source") or updated.get("label") or "",
                updated["location_name"],
                updated["lat"],
                updated["lng"],
            )
            if updated.get("label"):
                self.analytics_db.update_camera_location(
                    updated["label"],
                    updated["location_name"],
                    updated["lat"],
                    updated["lng"],
                )
        return updated

    def _lookup_slot_location(self, slot_id: int, camera_title: str) -> tuple[str, str, Optional[float], Optional[float]]:
        with self.lock:
            idx = self.active_cycle_source_idx if (self.auto_cycle and self.active_cycle_slot == slot_id) else slot_id
            if 0 <= idx < len(self.default_sources):
                s = self.default_sources[idx]
                return (
                    s.get("source") or "",
                    s.get("location_name") or camera_title or s.get("label") or f"CCTV {slot_id + 1}",
                    s.get("lat"),
                    s.get("lng"),
                )
        return "", camera_title or f"CCTV {slot_id + 1}", None, None

    def _on_slot_event(self, cap_entry: dict, alarm_entry: Optional[dict], feat_vec=None):
        with self.lock:
            if cap_entry is not None:
                self.total_captures_today += 1
                self.recent_captures.appendleft(cap_entry)
                cap_url = cap_entry.get("capture_url")
                if cap_url and feat_vec is not None:
                    self.capture_embeddings[cap_url] = feat_vec
                    if len(self.capture_embeddings) > 300:
                        self.capture_embeddings.pop(next(iter(self.capture_embeddings)))
            if alarm_entry is not None:
                self.total_alarms_today += 1
                pname = alarm_entry.get("name", "Unknown")
                self.person_alarm_counts[pname] = self.person_alarm_counts.get(pname, 0) + 1
                alarm_entry["cumulative_alarms"] = self.person_alarm_counts[pname]
                self.alarms.appendleft(alarm_entry)

        if self.analytics_db is not None and cap_entry is not None:
            try:
                slot_id = int(cap_entry.get("slot_id", 0))
                cam = cap_entry.get("camera") or f"CAM-{slot_id + 1}"
                src_url, loc_name, lat, lng = self._lookup_slot_location(slot_id, cam)
                self.analytics_db.record_sighting(
                    person_name=cap_entry.get("name") or "Unknown",
                    is_unknown=bool(cap_entry.get("is_unknown")),
                    camera=cam,
                    stream_source=src_url,
                    slot_id=slot_id,
                    location_name=loc_name,
                    lat=lat,
                    lng=lng,
                    similarity=float(cap_entry.get("similarity") or 0.0),
                    capture_url=cap_entry.get("capture_url") or "",
                    ts_iso=cap_entry.get("timestamp"),
                )
            except Exception:
                pass

    def get_capture_embedding(self, capture_url: str):
        with self.lock:
            return self.capture_embeddings.get(capture_url)

    def start_slot(
        self,
        slot_id: int,
        source: Optional[str] = None,
        source_label: Optional[str] = None,
        threshold: float = 0.40,
        loop: bool = True,
        tracker_type: str = "bytetrack",
        sticky_identity: bool = True,
        is_live_stream: bool = False,
        playlist: Optional[List[dict]] = None,
        playlist_title: str = "",
        auto_cycle: Optional[bool] = None,
    ) -> dict:
        if slot_id < 0 or slot_id >= len(self.slots):
            raise IndexError(f"Invalid slot_id: {slot_id}")
        if auto_cycle is True:
            return self.start_cycle(
                slot_id=slot_id,
                threshold=threshold,
                tracker_type=tracker_type,
                sticky_identity=sticky_identity,
                source=source,
                source_label=source_label,
                is_live_stream=is_live_stream,
                playlist=playlist,
                playlist_title=playlist_title,
            )
        if auto_cycle is False:
            with self.lock:
                self._cycle_gen += 1
                self.auto_cycle = False
                self.active_cycle_slot = None
                self._cycle_consecutive_failures = 0
        cfg = self.default_sources[slot_id]
        src = source or cfg["source"]
        lbl = source_label or cfg["label"]
        self.slots[slot_id].start(
            source=src,
            source_label=lbl,
            threshold=threshold,
            loop=loop,
            tracker_type=tracker_type,
            sticky_identity=sticky_identity,
            is_live_stream=is_live_stream,
            playlist=playlist,
            playlist_title=playlist_title,
        )
        return {"slot_id": slot_id, "status": "started", "source": lbl}

    def stop_slot(self, slot_id: int) -> dict:
        if slot_id < 0 or slot_id >= len(self.slots):
            raise IndexError(f"Invalid slot_id: {slot_id}")
        with self.lock:
            if self.auto_cycle and self.active_cycle_slot == slot_id:
                self._cycle_gen += 1
                self.auto_cycle = False
                self.active_cycle_slot = None
                self._cycle_consecutive_failures = 0
        self.slots[slot_id].stop()
        return {"slot_id": slot_id, "status": "stopped"}

    def start_all(
        self,
        threshold: float = 0.40,
        loop: bool = True,
        tracker_type: str = "bytetrack",
        sticky_identity: bool = True,
        force_restart: bool = False,
    ) -> dict:
        with self.lock:
            self._cycle_gen += 1
            self.auto_cycle = False
            self.active_cycle_slot = None
            self._cycle_consecutive_failures = 0
        started = []
        for i, slot in enumerate(self.slots):
            if force_restart or not slot.running:
                src, lbl, pl = self._build_slot_playlist(i)
                slot.start(
                    source=src,
                    source_label=lbl,
                    threshold=threshold,
                    loop=loop,
                    tracker_type=tracker_type,
                    sticky_identity=sticky_identity,
                    playlist=pl,
                    playlist_title=lbl if pl else "",
                )
                started.append(i)
            else:
                slot.update_config(loop=loop)
        return {"status": "started", "started_slots": started, "total_slots": len(self.slots)}

    def stop_all(self) -> dict:
        with self.lock:
            self._cycle_gen += 1
            self.auto_cycle = False
            self.active_cycle_slot = None
            self._cycle_consecutive_failures = 0
        for slot in self.slots:
            slot.stop()
        return {"status": "stopped", "total_slots": len(self.slots)}

    def set_alarm_status(self, alarm_id: str, status: str) -> Optional[dict]:
        if status not in {"unconfirmed", "confirmed", "unreceived", "unreported"}:
            return None
        with self.lock:
            for a in self.alarms:
                if a["id"] == alarm_id:
                    a["status"] = status
                    return dict(a)
        for slot in self.slots:
            res = slot.set_alarm_status(alarm_id, status)
            if res is not None:
                return res
        return None

    def apply_alarm_action(self, alarm_id: str, action: str) -> Optional[dict]:
        action_map = {
            "dispatch": ("confirmed", "Officer dispatched"),
            "archive": ("confirmed", "Archived"),
            "revoke": ("unreported", "Revoked"),
            "collect": (None, "Added to collections"),
            "unsurveillance": ("confirmed", "Moved to Un-surveillance library"),
        }
        if action not in action_map:
            return None
        new_status, label = action_map[action]
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            for a in self.alarms:
                if a["id"] == alarm_id:
                    if new_status is not None:
                        a["status"] = new_status
                    if action == "collect":
                        a["collected"] = not bool(a.get("collected"))
                        label = "Added to collections" if a["collected"] else "Removed from collections"
                    else:
                        a["handling_status"] = label
                    a.setdefault("handling_log", []).insert(
                        0, {"time": now_str, "action": label, "operator": "admin"}
                    )
                    return dict(a)
        return None

    def reassign_alarm(self, alarm_id: str, new_name: str, new_meta: dict) -> Optional[dict]:
        """Reassign a misrecognized alarm (and its capture strip entry) to another known/new person."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            target = None
            for a in self.alarms:
                if a["id"] == alarm_id:
                    old_name = a.get("name", "Unknown")
                    a["name"] = new_name
                    a["is_unknown"] = False
                    a["id_number"] = new_meta.get("id_number") or "Enrolled"
                    a["library"] = new_meta.get("department") or "V.I.P. library"
                    a["notes"] = new_meta.get("notes", "")
                    a["ref_url"] = new_meta.get("thumb_url") or a.get("capture_url")
                    a["alarm_level"] = "Level 1"
                    a["alarm_type"] = "Surveillance library alarm"
                    a["status"] = "confirmed"
                    a["handling_status"] = f"Reassigned from {old_name} to {new_name}"
                    a.setdefault("handling_log", []).insert(
                        0,
                        {
                            "time": now_str,
                            "action": f"Reassigned from {old_name} → {new_name} (face sample enrolled)",
                            "operator": "admin",
                        },
                    )
                    cap_url = a.get("capture_url")
                    if cap_url:
                        for c in self.recent_captures:
                            if c.get("capture_url") == cap_url:
                                c["name"] = new_name
                                c["is_unknown"] = False
                    target = dict(a)
                    break
            return target

    def set_overlay_config(
        self,
        bbox_style: Optional[str] = None,
        name_mode: Optional[str] = None,
        show_conf: Optional[bool] = None,
        bbox_transparent: Optional[bool] = None,
        bbox_transparency: Optional[int] = None,
        bbox_thickness: Optional[int] = None,
    ) -> dict:
        res = {
            "bbox_style": "solid",
            "bbox_transparent": False,
            "bbox_transparency": 50,
            "bbox_thickness": 2,
            "name_mode": "full",
            "show_conf": True,
        }
        for slot in self.slots:
            res = slot.set_overlay_config(
                bbox_style=bbox_style,
                name_mode=name_mode,
                show_conf=show_conf,
                bbox_transparent=bbox_transparent,
                bbox_transparency=bbox_transparency,
                bbox_thickness=bbox_thickness,
            )
        return res

    def remove_alarms_by_capture(self, capture_url: str, alarm_id: Optional[str] = None) -> int:
        """Remove enrolled Unknown alarm(s) matching alarm_id or capture_url from the right-side list."""
        removed = 0
        with self.lock:
            kept = deque(maxlen=self.alarms.maxlen)
            for a in self.alarms:
                match_id = alarm_id and a.get("id") == alarm_id
                match_cap = capture_url and a.get("capture_url") == capture_url
                if (match_id or match_cap) and (a.get("is_unknown") or a.get("name") == "Unknown"):
                    removed += 1
                    continue
                kept.append(a)
            self.alarms = kept
            if removed > 0:
                self.total_alarms_today = max(0, self.total_alarms_today - removed)
        return removed

    def on_face_enrolled(self):
        for slot in self.slots:
            slot.on_face_enrolled()

    def on_faces_changed(self):
        for slot in self.slots:
            slot.on_faces_changed()

    def on_person_renamed(self, old_name: str, new_name: str):
        with self.lock:
            for c in self.recent_captures:
                if c.get("name") == old_name:
                    c["name"] = new_name
            for a in self.alarms:
                if a.get("name") == old_name:
                    a["name"] = new_name
            if old_name in self.person_alarm_counts:
                cnt = self.person_alarm_counts.pop(old_name)
                self.person_alarm_counts[new_name] = self.person_alarm_counts.get(new_name, 0) + cnt
        for slot in self.slots:
            slot.on_person_renamed(old_name, new_name)

    def get_status(self) -> dict:
        slot_statuses = []
        running_count = 0
        total_fps = 0.0
        for i, slot in enumerate(self.slots):
            st = slot.get_status()
            if st["running"]:
                running_count += 1
            total_fps += float(st.get("fps") or 0.0)
            slot_statuses.append(
                {
                    "slot_id": i,
                    "running": st["running"],
                    "has_frame": st["has_frame"],
                    "source": st["source"] or self.default_sources[i]["label"],
                    "display_title": st["display_title"] or self.default_sources[i]["label"],
                    "fps": st["fps"],
                    "ai_fps": st.get("ai_fps", 0.0),
                    "frames_processed": st["frames_processed"],
                    "total_detections": st["total_detections"],
                    "fr_saved_pct": st.get("fr_saved_pct", 0.0),
                    "error": st["error"],
                    "current_faces_count": len(st.get("current_faces") or []),
                }
            )
        with self.lock:
            presets_summary = [
                {
                    "id": p["id"],
                    "name": p["name"],
                    "type": p.get("type", "manual"),
                    "count": 0 if p.get("type") == "youtube_playlist" else len(p.get("sources") or []),
                }
                for p in self.presets.values()
            ]
            return {
                "slots": slot_statuses,
                "running_count": running_count,
                "total_slots": len(self.slots),
                "total_fps": round(total_fps, 1),
                "auto_cycle": self.auto_cycle,
                "active_slot": self.active_cycle_slot,
                "active_preset": self.active_preset_id,
                "active_preset_name": self.presets[self.active_preset_id]["name"],
                "presets": presets_summary,
                "total_captures_today": self.total_captures_today,
                "total_alarms_today": self.total_alarms_today,
                "recent_captures": list(self.recent_captures),
                "alarms": list(self.alarms),
                "overlay": {
                    "bbox_style": self.slots[0].bbox_style,
                    "bbox_transparent": self.slots[0].bbox_transparent,
                    "bbox_transparency": self.slots[0].bbox_transparency,
                    "bbox_thickness": self.slots[0].bbox_thickness,
                    "name_mode": self.slots[0].name_mode,
                    "show_conf": self.slots[0].show_conf,
                },
            }

    def mjpeg_generator(self, slot_id: int):
        if slot_id < 0 or slot_id >= len(self.slots):
            return iter(())
        return self.slots[slot_id].mjpeg_generator()
