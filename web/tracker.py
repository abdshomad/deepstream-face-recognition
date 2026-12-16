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
    """
    Wraps Ultralytics ByteTrack / BoT-SORT with compute-preserving FR skipping:
    - Requires `confirm_hits` consistent matches before locking a track_id.
    - Once locked, skips FR inference completely until `reverify_interval` frames pass.
    - For Unknown tracks, applies exponential backoff (offsets 1, 5, 15, 45, then every 60 frames).
    """

    UNKNOWN_BACKOFF_DELTAS = (4, 10, 30, 60)  # triggers at relative frames: 1, 5, 15, 45, +60...

    def __init__(
        self,
        tracker_type: str = "bytetrack",
        sticky_identity: bool = True,
        confirm_hits: int = 2,
        reverify_interval: int = 150,
    ):
        self.tracker_type = (tracker_type or "bytetrack").lower()
        self.sticky_identity = sticky_identity
        self.confirm_hits = max(1, int(confirm_hits))
        self.reverify_interval = max(0, int(reverify_interval))
        self.tracker = None
        self.track_states: Dict[int, dict] = {}
        self.fr_run = 0
        self.fr_skipped = 0
        self.reset()

    def reset(self):
        self.track_states.clear()
        self.fr_run = 0
        self.fr_skipped = 0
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

    def invalidate_unknowns(self):
        """Reset backoff timers for all unlocked/Unknown tracks (e.g., after enrolling a new person)."""
        for state in self.track_states.values():
            if not state.get("locked", False):
                state["unknown_step"] = 0
                state["next_fr_frame"] = 0

    def invalidate_all_identities(self):
        """Clear all locked identities & backoffs without losing ByteTrack IDs."""
        self.track_states.clear()

    def get_fr_stats(self) -> dict:
        total = self.fr_run + self.fr_skipped
        saved_pct = round((self.fr_skipped / total) * 100.0, 1) if total > 0 else 0.0
        return {
            "fr_run": self.fr_run,
            "fr_skipped": self.fr_skipped,
            "fr_saved_pct": saved_pct,
        }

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
            tid = int(row[4])
            det_idx = int(row[7]) if len(row) > 7 else -1
            if 0 <= det_idx < len(detections):
                bbox, det_score, lms = detections[det_idx]
                results.append((tid, bbox, det_score, lms))
        return results

    def is_locked(self, track_id: Optional[int]) -> bool:
        """Return True if track_id currently has a locked recognized identity."""
        if track_id is None:
            return False
        state = self.track_states.get(track_id)
        return bool(state and state.get("locked", False))

    @staticmethod
    def _boosted_confidence(max_sim: float, hits: int) -> float:
        """Smoothly boost confidence toward 0.99 as repeated recognitions confirm the same person."""
        base = max(0.0, min(0.99, float(max_sim)))
        if hits <= 1:
            return round(base, 4)
        boosted = 1.0 - (1.0 - base) * (0.85 ** (hits - 1))
        return round(min(0.99, boosted), 4)

    @staticmethod
    def _candidate_evidence(vote: dict) -> float:
        """Combined cumulative similarity + hit-count weight for conflict recalculation."""
        return float(vote.get("score_sum", 0.0)) + 0.15 * int(vote.get("hits", 0))

    def should_run_fr(self, track_id: Optional[int], frame_idx: int) -> bool:
        """Decide whether FR inference should run for this track on this frame."""
        if track_id is None or not self.sticky_identity:
            return True

        state = self.track_states.get(track_id)
        if state is None:
            return True

        if state.get("locked", False):
            if self.reverify_interval <= 0:
                return False
            return (frame_idx - state.get("last_fr_frame", 0)) >= self.reverify_interval

        # If we already have a pending match toward consensus, run immediately to confirm
        if state.get("pending_hits", 0) > 0:
            return True

        # Unknown track: check exponential backoff schedule
        return frame_idx >= state.get("next_fr_frame", 0)

    def get_cached_identity(self, track_id: Optional[int]) -> Tuple[str, float, bool]:
        """Return cached identity when FR is skipped, and increment fr_skipped counter."""
        self.fr_skipped += 1
        name, sim, sticky = self.peek_identity(track_id)
        if not name:
            return "Unknown", 0.0, False
        return name, sim, sticky

    def peek_identity(self, track_id: Optional[int]) -> Tuple[str, float, bool]:
        """Last real name for this track, without counting a skipped recognition.

        Unknown and not-yet-recognized tracks return an empty name so the caller
        can keep drawing a scan box instead of flashing a stale Unknown label.
        """
        if track_id is None:
            return "", 0.0, False
        state = self.track_states.get(track_id)
        if not state:
            return "", 0.0, False
        if state.get("locked", False):
            name = state.get("name") or ""
            if name and name != "Unknown":
                return name, float(state.get("best_sim", 0.0)), True
            return "", 0.0, False
        name = state.get("last_name") or ""
        if name and name != "Unknown":
            return name, float(state.get("last_sim", 0.0)), False
        return "", 0.0, False

    def record_fr_result(
        self,
        track_id: Optional[int],
        frame_idx: int,
        recognized_name: str,
        similarity: float,
    ) -> Tuple[str, float, bool]:
        """
        Record a freshly executed FR result for this track_id.
        Returns: (final_name, display_similarity, is_sticky_held)
        """
        self.fr_run += 1
        if track_id is None or not self.sticky_identity:
            return recognized_name, similarity, False

        state = self.track_states.setdefault(
            track_id,
            {
                "locked": False,
                "name": "Unknown",
                "best_sim": 0.0,
                "votes": {},
                "pending_name": None,
                "pending_hits": 0,
                "pending_best_sim": 0.0,
                "last_name": "Unknown",
                "last_sim": 0.0,
                "last_fr_frame": frame_idx,
                "unknown_step": 0,
                "next_fr_frame": 0,
            },
        )
        state["last_fr_frame"] = frame_idx

        if recognized_name != "Unknown":
            state["unknown_step"] = 0
            state["next_fr_frame"] = frame_idx

            votes = state.setdefault("votes", {})
            v = votes.setdefault(
                recognized_name,
                {"hits": 0, "score_sum": 0.0, "max_sim": 0.0},
            )
            v["hits"] += 1
            v["score_sum"] += float(similarity)
            v["max_sim"] = max(float(v["max_sim"]), float(similarity))

            if state["locked"]:
                cur_name = state["name"]
                if cur_name == recognized_name:
                    boosted = self._boosted_confidence(v["max_sim"], v["hits"])
                    state["best_sim"] = max(float(state["best_sim"]), boosted)
                    state["last_name"] = recognized_name
                    state["last_sim"] = state["best_sim"]
                    return recognized_name, state["best_sim"], False

                # The first accepted name stays for the rest of this track.
                return state["name"], state["best_sim"], True

            # Not yet locked: accumulate consensus hits
            if state["pending_name"] == recognized_name:
                state["pending_hits"] += 1
                state["pending_best_sim"] = max(state["pending_best_sim"], similarity)
            else:
                state["pending_name"] = recognized_name
                state["pending_hits"] = 1
                state["pending_best_sim"] = similarity

            state["last_name"] = recognized_name
            state["last_sim"] = similarity

            if state["pending_hits"] >= self.confirm_hits:
                state["locked"] = True
                state["name"] = recognized_name
                state["best_sim"] = self._boosted_confidence(v["max_sim"], v["hits"])
                return recognized_name, state["best_sim"], False

            return recognized_name, similarity, False

        # recognized_name == "Unknown"
        if state["locked"]:
            return state["name"], state["best_sim"], True

        state["pending_name"] = None
        state["pending_hits"] = 0
        state["pending_best_sim"] = 0.0
        state["last_name"] = "Unknown"
        state["last_sim"] = similarity

        step = state["unknown_step"]
        deltas = self.UNKNOWN_BACKOFF_DELTAS
        delay = deltas[step] if step < len(deltas) else deltas[-1]
        state["unknown_step"] = min(step + 1, len(deltas) - 1)
        state["next_fr_frame"] = frame_idx + delay

        return "Unknown", similarity, False
