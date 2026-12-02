import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Dict, List, Optional

import cv2

from web.engine import FaceRecognitionEngine
from web.tracker import FaceTracker


class LiveStreamManager:
    def __init__(self, engine: FaceRecognitionEngine):
        self.engine = engine
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

        self.running = False
        self.source = ""
        self.source_label = ""
        self.threshold = 0.40
        self.loop = True
        self.tracker_type = "bytetrack"
        self.sticky_identity = True
        self.error = ""
        self.fps = 0.0
        self.frames_processed = 0
        self.total_detections = 0
        self.started_at: Optional[float] = None

        self.latest_jpeg: Optional[bytes] = None
        self.frame_seq = 0
        self.current_faces: List[dict] = []
        self.recent_events: deque = deque(maxlen=50)
        self._last_event_time: Dict[str, float] = {}
        self._tracker: Optional[FaceTracker] = None

    def start(
        self,
        source: str,
        source_label: str,
        threshold: float = 0.40,
        loop: bool = True,
        tracker_type: str = "bytetrack",
        sticky_identity: bool = True,
    ):
        self.stop()
        with self.lock:
            self.stop_event.clear()
            self.running = True
            self.source = source
            self.source_label = source_label
            self.threshold = threshold
            self.loop = loop
            self.tracker_type = (tracker_type or "bytetrack").lower()
            self.sticky_identity = bool(sticky_identity)
            self.error = ""
            self.fps = 0.0
            self.frames_processed = 0
            self.total_detections = 0
            self.started_at = time.time()
            self.latest_jpeg = None
            self.frame_seq = 0
            self.current_faces = []
            self.recent_events.clear()
            self._last_event_time.clear()
            self._tracker = FaceTracker(
                tracker_type=self.tracker_type,
                sticky_identity=self.sticky_identity,
            )

        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        t = self.thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        with self.lock:
            self.running = False
            self.current_faces = []

    def update_config(
        self,
        threshold: Optional[float] = None,
        loop: Optional[bool] = None,
        tracker_type: Optional[str] = None,
        sticky_identity: Optional[bool] = None,
    ) -> dict:
        with self.lock:
            if threshold is not None:
                self.threshold = max(0.0, min(1.0, float(threshold)))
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
                        self._tracker = FaceTracker(
                            tracker_type=self.tracker_type,
                            sticky_identity=self.sticky_identity,
                        )
            return {
                "threshold": self.threshold,
                "loop": self.loop,
                "tracker_type": self.tracker_type,
                "sticky_identity": self.sticky_identity,
                "running": self.running,
            }

    def _worker(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            with self.lock:
                self.error = f"Unable to open stream/video: {self.source_label}"
                self.running = False
            return

        is_rtsp = self.source.lower().startswith("rtsp://")
        fps_window_start = time.time()
        fps_window_frames = 0

        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    if not is_rtsp and self.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        with self.lock:
                            if self._tracker is not None:
                                self._tracker.reset()
                        continue
                    elif is_rtsp:
                        cap.release()
                        time.sleep(1.0)
                        cap = cv2.VideoCapture(self.source)
                        if not cap.isOpened():
                            with self.lock:
                                self.error = "RTSP stream disconnected"
                            break
                        continue
                    else:
                        break

                h, w = frame.shape[:2]
                if w > 1280:
                    scale = 1280.0 / w
                    frame = cv2.resize(frame, (1280, int(h * scale)))

                dets = self.engine.detect_faces(frame, conf_thresh=0.30)
                with self.lock:
                    tracker = self._tracker
                    cur_thresh = self.threshold

                tracked = tracker.update(dets, frame) if tracker is not None else [
                    (None, b, s, l) for b, s, l in dets
                ]

                faces_now = []
                now_ts = time.time()
                now_iso = datetime.now(timezone.utc).isoformat()

                with self.engine.lock:
                    for track_id, bbox, det_score, lms in tracked:
                        feat = self.engine.extract_embedding(frame, lms)
                        raw_name, raw_sim = self.engine.match_embedding(feat, cur_thresh)

                        if tracker is not None:
                            name, sim, sticky_held = tracker.resolve_identity(
                                track_id, raw_name, raw_sim
                            )
                        else:
                            name, sim, sticky_held = raw_name, raw_sim, False

                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        if name != "Unknown":
                            # Teal/blue-green when held by track_id, bright green when freshly matched
                            color = (245, 158, 11) if sticky_held else (46, 204, 113)
                        else:
                            color = (60, 76, 231)

                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        for lx, ly in lms:
                            cv2.circle(frame, (int(lx), int(ly)), 2, (0, 215, 255), -1)

                        id_prefix = f"#{track_id} " if track_id is not None else ""
                        hold_suffix = " [track]" if sticky_held else f" ({sim:.2f})"
                        tag = f"{id_prefix}{name}{hold_suffix}"
                        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
                        ty = max(th + 8, y1)
                        cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
                        cv2.putText(
                            frame,
                            tag,
                            (x1 + 4, ty - 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.62,
                            (255, 255, 255),
                            2,
                        )

                        meta = self.engine.metadata.get(name, {}) if name != "Unknown" else {}
                        photos = meta.get("photos", [])
                        thumb_url = photos[-1]["thumb_url"] if photos else None

                        faces_now.append(
                            {
                                "track_id": track_id,
                                "name": name,
                                "raw_name": raw_name,
                                "sticky_held": sticky_held,
                                "similarity": round(sim, 4),
                                "raw_similarity": round(raw_sim, 4),
                                "det_score": round(det_score, 4),
                                "bbox": [x1, y1, x2, y2],
                                "id_number": meta.get("id_number", ""),
                                "department": meta.get("department", ""),
                                "notes": meta.get("notes", ""),
                                "thumb_url": thumb_url,
                            }
                        )

                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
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
                    self.total_detections += len(faces_now)
                    if cur_fps is not None:
                        self.fps = round(cur_fps, 1)
                    if jpeg_bytes is not None:
                        self.latest_jpeg = jpeg_bytes
                        self.frame_seq += 1
                    self.current_faces = faces_now

                    for f in faces_now:
                        key = f"{f['track_id']}:{f['name']}"
                        if now_ts - self._last_event_time.get(key, 0.0) >= 1.5:
                            self._last_event_time[key] = now_ts
                            self.recent_events.appendleft(
                                {
                                    "timestamp": now_iso,
                                    "frame": self.frames_processed,
                                    "track_id": f["track_id"],
                                    "name": f["name"],
                                    "sticky_held": f["sticky_held"],
                                    "similarity": f["similarity"],
                                    "id_number": f["id_number"],
                                    "department": f["department"],
                                    "thumb_url": f["thumb_url"],
                                }
                            )

                if not is_rtsp:
                    time.sleep(0.01)
        except Exception as e:
            with self.lock:
                self.error = str(e)
        finally:
            cap.release()
            with self.lock:
                self.running = False

    def get_status(self) -> dict:
        with self.lock:
            return {
                "running": self.running,
                "source": self.source_label,
                "threshold": self.threshold,
                "loop": self.loop,
                "tracker_type": self.tracker_type,
                "sticky_identity": self.sticky_identity,
                "fps": self.fps,
                "frames_processed": self.frames_processed,
                "total_detections": self.total_detections,
                "error": self.error,
                "has_frame": self.latest_jpeg is not None,
                "current_faces": list(self.current_faces),
                "recent_events": list(self.recent_events),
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
