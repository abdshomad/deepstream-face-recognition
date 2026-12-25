from types import SimpleNamespace
from typing import List, Optional, Tuple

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


class FaceTracker:
    """Ultralytics ByteTrack / BoT-SORT over face detections.

    Tracking only: which shots get recognized, and when, is decided per track by
    ``web.best_shot.BestShotSelector``.
    """

    def __init__(self, tracker_type: str = "bytetrack"):
        self.tracker_type = (tracker_type or "bytetrack").lower()
        self.tracker = None
        self._id_offset = 0   # ids keep growing across resets: a new track never reuses an old id
        self._max_id = 0
        self.reset()

    def reset(self):
        self._id_offset = self._max_id
        args = SimpleNamespace(
            tracker_type=self.tracker_type,
            track_high_thresh=0.25,
            track_low_thresh=0.10,
            new_track_thresh=0.25,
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
        detections: List[Tuple[np.ndarray, float, np.ndarray]],
        frame: np.ndarray,
    ) -> List[Tuple[Optional[int], np.ndarray, float, np.ndarray]]:
        """
        Input: list of (bbox_xyxy, det_score, landmarks_5x2)
        Output: list of (track_id or None, bbox_xyxy, det_score, landmarks_5x2)
        """
        if not detections:
            return []

        if self.tracker is None:
            return [(None, bbox, score, lms) for bbox, score, lms in detections]

        xyxy = np.array([d[0] for d in detections], dtype=np.float32)
        cx = (xyxy[:, 0] + xyxy[:, 2]) * 0.5
        cy = (xyxy[:, 1] + xyxy[:, 3]) * 0.5
        bw = xyxy[:, 2] - xyxy[:, 0]
        bh = xyxy[:, 3] - xyxy[:, 1]
        xywh = np.stack([cx, cy, bw, bh], axis=1).astype(np.float32)
        conf = np.array([d[1] for d in detections], dtype=np.float32)
        cls = np.zeros(len(detections), dtype=np.float32)

        tracked = self.tracker.update(_DetResults(xyxy, xywh, conf, cls), frame)
        if tracked is None or len(tracked) == 0:
            return []

        results = []
        for row in tracked:
            tid = int(row[4]) + self._id_offset
            self._max_id = max(self._max_id, tid)
            det_idx = int(row[7]) if len(row) > 7 else -1
            if 0 <= det_idx < len(detections):
                bbox, det_score, lms = detections[det_idx]
                results.append((tid, bbox, det_score, lms))
        return results
