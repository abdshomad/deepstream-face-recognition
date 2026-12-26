"""Person tracking wrapper around Ultralytics ByteTrack and BoT-SORT."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker


class _DetResults:
    """Lightweight detection container compatible with Ultralytics BYTETracker and BOTSORT."""

    def __init__(self, xyxy: np.ndarray, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = xyxy
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx):
        return _DetResults(self.xyxy[idx], self.xywh[idx], self.conf[idx], self.cls[idx])


class PersonTracker:
    """Ultralytics ByteTrack / BoT-SORT over person detections, preserving pose keypoints.

    Supports toggling tracking ON/OFF per run (`enabled=True` by default).
    """

    def __init__(self, tracker_type: str = "bytetrack", enabled: bool = True):
        self.tracker_type = (tracker_type or "bytetrack").lower()
        self.enabled = bool(enabled)
        self.tracker = None
        self.reset()

    def reset(self) -> None:
        if not self.enabled:
            self.tracker = None
            return
        args = SimpleNamespace(
            tracker_type=self.tracker_type,
            track_high_thresh=0.25,
            track_low_thresh=0.10,
            new_track_thresh=0.15,
            track_buffer=45,
            match_thresh=0.80,
            fuse_score=True,
            gmc_method="sparseOptFlow",
            proximity_thresh=0.50,
            appearance_thresh=0.25,
            with_reid=False,
        )
        if self.tracker_type == "botsort":
            self.tracker = BOTSORT(args)
        else:
            self.tracker_type = "bytetrack"
            self.tracker = BYTETracker(args)

    def update(
        self,
        boxes: Sequence[Sequence[float]],
        keypoints: Optional[Sequence[Any]],
        frame: np.ndarray,
    ) -> Tuple[List[List[Any]], List[Any]]:
        """Update tracker for one frame.

        Args:
            boxes: Sequence of ``[x1, y1, x2, y2, conf]`` person detections.
            keypoints: Matching sequence of ``17x3`` keypoints (or ``None``/empty).
            frame: BGR frame array used for BoT-SORT GMC when enabled.

        Returns:
            ``(tracked_boxes, tracked_keypoints)`` where each entry in ``tracked_boxes`` is
            ``[x1, y1, x2, y2, conf, track_id]`` (``track_id`` is ``None`` when tracking is OFF).
        """
        if not boxes:
            if self.tracker is not None:
                empty = np.zeros((0, 4), dtype=np.float32)
                empty_1d = np.zeros((0,), dtype=np.float32)
                try:
                    self.tracker.update(_DetResults(empty, empty, empty_1d, empty_1d), frame)
                except Exception:
                    pass
            return [], []

        kps_list = list(keypoints) if keypoints else [None] * len(boxes)
        if len(kps_list) < len(boxes):
            kps_list.extend([None] * (len(boxes) - len(kps_list)))

        if not self.enabled or self.tracker is None:
            out_boxes = [
                [float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), None]
                for b in boxes
            ]
            return out_boxes, kps_list[: len(out_boxes)]

        xyxy = np.array([[b[0], b[1], b[2], b[3]] for b in boxes], dtype=np.float32)
        cx = (xyxy[:, 0] + xyxy[:, 2]) * 0.5
        cy = (xyxy[:, 1] + xyxy[:, 3]) * 0.5
        bw = xyxy[:, 2] - xyxy[:, 0]
        bh = xyxy[:, 3] - xyxy[:, 1]
        xywh = np.stack([cx, cy, bw, bh], axis=1).astype(np.float32)
        conf = np.array([b[4] for b in boxes], dtype=np.float32)
        cls = np.zeros(len(boxes), dtype=np.float32)

        tracked = self.tracker.update(_DetResults(xyxy, xywh, conf, cls), frame)
        if tracked is None or len(tracked) == 0:
            return [], []

        out_boxes: List[List[Any]] = []
        out_kps: List[Any] = []
        for row in tracked:
            tid = int(row[4])
            det_idx = int(row[7]) if len(row) > 7 else -1
            if 0 <= det_idx < len(boxes):
                b = boxes[det_idx]
                out_boxes.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), tid])
                out_kps.append(kps_list[det_idx])
        return out_boxes, out_kps
