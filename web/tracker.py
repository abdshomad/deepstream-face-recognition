from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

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
    """Wraps Ultralytics ByteTrack / BoT-SORT with sticky identity persistence per track_id."""

    def __init__(self, tracker_type: str = "bytetrack", sticky_identity: bool = True):
        self.tracker_type = (tracker_type or "bytetrack").lower()
        self.sticky_identity = sticky_identity
        self.tracker = None
        self.track_identities: Dict[int, dict] = {}
        self.reset()

    def reset(self):
        self.track_identities.clear()
        if self.tracker_type == "none":
            self.tracker = None
            return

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
            # row: [x1, y1, x2, y2, track_id, score, cls, det_idx]
            tid = int(row[4])
            det_idx = int(row[7]) if len(row) > 7 else -1
            if 0 <= det_idx < len(detections):
                bbox, det_score, lms = detections[det_idx]
                results.append((tid, bbox, det_score, lms))
        return results

    def resolve_identity(
        self, track_id: Optional[int], recognized_name: str, similarity: float
    ) -> Tuple[str, float, bool]:
        """
        Applies sticky identity persistence for a track_id:
        - If recognized_name != 'Unknown': store/refresh the known person for this track_id.
        - If recognized_name == 'Unknown' and sticky_identity is enabled and this track_id
          was already recognized earlier: keep the already recognized person's name!
        Returns: (final_name, display_similarity, is_sticky_held)
        """
        if track_id is None or not self.sticky_identity:
            return recognized_name, similarity, False

        prev = self.track_identities.get(track_id)

        if recognized_name != "Unknown":
            if prev is None:
                self.track_identities[track_id] = {
                    "name": recognized_name,
                    "best_sim": similarity,
                }
                return recognized_name, similarity, False

            if prev["name"] == recognized_name:
                if similarity > prev["best_sim"]:
                    prev["best_sim"] = similarity
                return recognized_name, similarity, False

            # Different known person matched on same track: only switch if strictly stronger
            if similarity > prev["best_sim"] + 0.05:
                self.track_identities[track_id] = {
                    "name": recognized_name,
                    "best_sim": similarity,
                }
                return recognized_name, similarity, False

            # Keep previous stronger identity
            return prev["name"], prev["best_sim"], True

        # recognized_name == "Unknown"
        if prev is not None:
            return prev["name"], prev["best_sim"], True

        return "Unknown", similarity, False
