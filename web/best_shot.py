"""Best-shot face recognition per track (same pattern as the ISHS window finalizer).

A person seen in 200 frames is recognized from the best few of those frames:

1. Every frame, each tracked face gets a cheap quality score (size, pose,
   detector score, sharpness). Only the top-K shots of a track are kept.
2. Recognition runs on those K shots only, quality-weighted:
   - early, as soon as one shot is good enough or the track waited long enough,
     so a name shows while the person is still in view;
   - again when a clearly better shot arrives;
   - finally when the track is lost or its window reaches ``window_sec``.
3. The caller reports one event per appearance, with the best shot as snapshot.

Cost: a shot is aligned only if it can still enter the top-K, and embedded at
most once (its feature is kept), so a final decision only embeds new shots.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

W_POSE, W_SHARP, W_SIZE, W_DET = 0.30, 0.25, 0.25, 0.20


def _env(name: str, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(os.getenv(name, str(default)))))
    except ValueError:
        return default


@dataclass
class BestShotConfig:
    top_k: int = 5                       # shots kept per track and fused
    max_yaw_deg: float = 45.0            # hard pose gate (roll is removed by alignment)
    max_pitch_deg: float = 35.0
    min_eye_px: float = 10.0             # smaller faces are never used
    early_quality: float = 0.65          # first decision as soon as one shot is this good
    max_wait_sec: float = 1.5            # ...or after this long with any usable shot
    reeval_margin: float = 0.10          # re-decide when the best shot improves by this
    track_lost_sec: float = 1.5          # final decision when unseen this long
    window_sec: float = 10.0             # final decision + new window for long stays
    presence_interval_sec: float = 60.0  # same track and identity: report again after this
    min_event_quality: float = 0.30      # appearances whose best shot is worse are not reported
    outlier_cos: float = 0.30            # shots this far from the fused feature are dropped

    @classmethod
    def from_env(cls) -> "BestShotConfig":
        return cls(
            top_k=int(_env("FR_TOPK", 5, 1, 16)),
            max_yaw_deg=_env("FR_MAX_YAW_DEG", 45.0, 0.0, 90.0),
            max_pitch_deg=_env("FR_MAX_PITCH_DEG", 35.0, 0.0, 90.0),
            min_eye_px=_env("FR_MIN_EYE_PX", 10.0, 0.0, 200.0),
            early_quality=_env("FR_EARLY_QUALITY", 0.65, 0.0, 1.0),
            max_wait_sec=_env("FR_MAX_WAIT_SEC", 1.5, 0.0, 30.0),
            reeval_margin=_env("FR_REEVAL_MARGIN", 0.10, 0.0, 1.0),
            track_lost_sec=_env("FR_TRACK_LOST_SEC", 1.5, 0.2, 30.0),
            window_sec=_env("FR_WINDOW_SEC", 10.0, 1.0, 600.0),
            presence_interval_sec=_env("FR_PRESENCE_INTERVAL_SEC", 60.0, 0.0, 3600.0),
            min_event_quality=_env("FR_MIN_EVENT_QUALITY", 0.30, 0.0, 1.0),
        )

    def fingerprint(self) -> str:
        return (
            f"k={self.top_k}|y={self.max_yaw_deg:.0f}|p={self.max_pitch_deg:.0f}"
            f"|e={self.min_eye_px:.0f}|eq={self.early_quality:.2f}|mw={self.max_wait_sec:.1f}"
        )


def base_quality(det_score: float, yaw: float, pitch: float, lms: np.ndarray, cfg: BestShotConfig) -> float:
    """Quality without sharpness (no image work). 0 means unusable; max is 1 - W_SHARP."""
    eye_px = float(np.hypot(*(lms[1] - lms[0])))
    yaw_lim = cfg.max_yaw_deg or 90.0
    pitch_lim = cfg.max_pitch_deg or 90.0
    if eye_px < cfg.min_eye_px or abs(yaw) > yaw_lim or abs(pitch) > pitch_lim:
        return 0.0
    size_q = min(1.0, (eye_px - cfg.min_eye_px) / max(1.0, 40.0 - cfg.min_eye_px))  # ~100 px face
    pose_q = max(0.0, (1.0 - (yaw / yaw_lim) ** 2) * (1.0 - (pitch / pitch_lim) ** 2))
    det_q = min(1.0, max(0.0, (float(det_score) - 0.2) / 0.6))
    return W_POSE * pose_q + W_SIZE * size_q + W_DET * det_q


def sharpness(aligned: np.ndarray) -> float:
    """0..1 from the Laplacian variance of the aligned (3, 112, 112) crop in [-1, 1]."""
    gray = aligned[:, 16:96, 16:96].mean(axis=0) * 127.5
    var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    return min(1.0, math.log1p(var) / math.log1p(400.0))


@dataclass(eq=False)
class Shot:
    quality: float
    aligned: np.ndarray
    frame: np.ndarray            # shared reference to the source frame, for the snapshot
    bbox: np.ndarray
    det_score: float
    pose: Tuple[float, float, float]
    feat: Optional[np.ndarray] = None  # filled once, the first time this shot is fused


@dataclass(eq=False)
class TrackWindow:
    track_id: int
    first_ts: float
    last_ts: float
    window_start_ts: float
    shots: List[Shot] = field(default_factory=list)  # best first, at most top_k
    observations: int = 0
    evaluated: bool = False
    name: str = ""
    sim: float = 0.0
    rep_feat: Optional[np.ndarray] = None
    evaluated_quality: float = 0.0
    stale: bool = False          # gallery or threshold changed: re-match
    emitted_name: Optional[str] = None
    last_emit_ts: float = 0.0

    @property
    def best(self) -> Optional[Shot]:
        return self.shots[0] if self.shots else None

    @property
    def best_quality(self) -> float:
        return self.shots[0].quality if self.shots else 0.0


EmbedFn = Callable[[List[np.ndarray]], np.ndarray]
MatchFn = Callable[[np.ndarray], Tuple[str, float]]
AlignFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


class BestShotSelector:
    """Per-track windows: keep the best shots and decide when recognition runs."""

    def __init__(self, cfg: Optional[BestShotConfig] = None):
        self.cfg = cfg or BestShotConfig.from_env()
        self.windows: Dict[int, TrackWindow] = {}
        # Last report per closed track id. The tracker can revive a lost id a moment later
        # (ByteTrack keeps lost tracks ~45 frames); that is the same appearance, not a new one.
        self._reported: Dict[int, Tuple[str, float]] = {}
        self.observed = 0
        self.embedded = 0

    def step(
        self,
        now: float,
        frame: np.ndarray,
        faces: Sequence[tuple],
        align_fn: AlignFn,
        embed_fn: EmbedFn,
        match_fn: MatchFn,
    ) -> Tuple[List[Tuple[TrackWindow, float]], List[Tuple[TrackWindow, str]]]:
        """Process one frame.

        ``faces``: (track_id, bbox, det_score, lms, pose) per tracked face.
        Returns (one (window, shot quality) per face, finished (window, reason)).
        Finished windows are already decided; the caller reports them and then
        calls ``close``.
        """
        views = [self._observe(now, frame, f, align_fn) for f in faces]
        finals = self._due_final(now)
        self._evaluate(self._due_early(now) + [w for w, _ in finals], embed_fn, match_fn, now)
        return views, finals

    def flush(self, now: float, embed_fn: EmbedFn, match_fn: MatchFn) -> List[Tuple[TrackWindow, str]]:
        """Decide and hand back every open window (scene change, tracker reset)."""
        finals = [(w, "lost") for w in self.windows.values()]
        self._evaluate([w for w, _ in finals], embed_fn, match_fn, now)
        self._reported.clear()  # track ids restart after a reset
        return finals

    # -- per frame ---------------------------------------------------------

    def _observe(self, now: float, frame: np.ndarray, face: tuple, align_fn: AlignFn) -> Tuple[TrackWindow, float]:
        track_id, bbox, det_score, lms, pose = face
        win = self.windows.get(track_id)
        if win is None:
            win = self.windows[track_id] = TrackWindow(track_id, now, now, now)
            if track_id in self._reported:
                win.emitted_name, win.last_emit_ts = self._reported.pop(track_id)
        win.last_ts = now
        win.observations += 1
        self.observed += 1

        lms = np.asarray(lms, dtype=np.float32).reshape(5, 2)
        q = base_quality(det_score, pose[0], pose[1], lms, self.cfg)
        full = len(win.shots) >= self.cfg.top_k
        # Sharpness can add at most W_SHARP: skip the image work when the shot cannot get in.
        if q <= 0.0 or (full and q + W_SHARP <= win.shots[-1].quality):
            return win, q
        aligned = align_fn(frame, lms)
        q += W_SHARP * sharpness(aligned)
        if not full or q > win.shots[-1].quality:
            win.shots.append(Shot(q, aligned, frame, bbox, float(det_score), pose))
            win.shots.sort(key=lambda s: s.quality, reverse=True)
            del win.shots[self.cfg.top_k:]
        return win, q

    def _due_early(self, now: float) -> List[TrackWindow]:
        cfg = self.cfg
        due = []
        for w in self.windows.values():
            if not w.shots:
                continue
            if not w.evaluated:
                if w.best_quality >= cfg.early_quality or now - w.first_ts >= cfg.max_wait_sec:
                    due.append(w)
            elif w.stale or w.best_quality >= w.evaluated_quality + cfg.reeval_margin:
                due.append(w)
        return due

    def _due_final(self, now: float) -> List[Tuple[TrackWindow, str]]:
        out = []
        for w in self.windows.values():
            if now - w.last_ts >= self.cfg.track_lost_sec:
                out.append((w, "lost"))
            elif now - w.window_start_ts >= self.cfg.window_sec:
                out.append((w, "window"))
        return out

    # -- recognition --------------------------------------------------------

    def _evaluate(self, wins: List[TrackWindow], embed_fn: EmbedFn, match_fn: MatchFn, now: float) -> None:
        """One batched forward pass for every not-yet-embedded shot, then fuse and match."""
        wins = [w for w in dict.fromkeys(wins) if w.shots]
        pending = [s for w in wins for s in w.shots if s.feat is None]
        if pending:
            feats = np.asarray(embed_fn([s.aligned for s in pending]), dtype=np.float32)
            for s, f in zip(pending, feats):
                s.feat = f
            self.embedded += len(pending)
        for w in wins:
            w.rep_feat = self._fuse(w.shots)
            w.name, w.sim = match_fn(w.rep_feat)
            w.evaluated = True
            w.evaluated_quality = w.best_quality
            w.stale = False

    def _fuse(self, shots: List[Shot]) -> np.ndarray:
        """Quality-weighted mean of L2-normalized features; drops shots that disagree
        (a tracker ID switch or a bad crop). The best shot is always kept."""
        feats = np.stack([s.feat for s in shots])
        weights = np.array([s.quality for s in shots], dtype=np.float32)
        mean = _unit(weights @ feats)
        if len(shots) > 2:
            keep = feats @ mean >= self.cfg.outlier_cos
            keep[0] = True
            if not keep.all():
                mean = _unit(weights[keep] @ feats[keep])
        return mean

    # -- reporting ----------------------------------------------------------

    def should_emit(self, win: TrackWindow, now: float) -> bool:
        if not win.evaluated or win.best_quality < self.cfg.min_event_quality:
            return False
        name = win.name or "Unknown"
        if win.emitted_name != name:
            return True
        return now - win.last_emit_ts >= self.cfg.presence_interval_sec

    def mark_emitted(self, win: TrackWindow, now: float) -> None:
        win.emitted_name = win.name or "Unknown"
        win.last_emit_ts = now

    def close(self, win: TrackWindow, reason: str, now: float) -> None:
        """Drop a lost track; roll a long one into a new window that keeps its identity."""
        if reason == "lost":
            self.windows.pop(win.track_id, None)
            if win.emitted_name is not None:
                self._reported[win.track_id] = (win.emitted_name, win.last_emit_ts)
                horizon = now - self.cfg.presence_interval_sec
                for tid in [t for t, (_, ts) in self._reported.items() if ts < horizon]:
                    del self._reported[tid]
            return
        win.window_start_ts = now
        win.shots = []
        win.evaluated_quality = 0.0

    def invalidate(self, unknown_only: bool = False) -> None:
        """Gallery or threshold changed: re-match on the next frame (no re-embedding)."""
        for w in self.windows.values():
            if not (unknown_only and w.name and w.name != "Unknown"):
                w.stale = True

    def stats(self) -> dict:
        saved = (1.0 - self.embedded / self.observed) * 100.0 if self.observed else 0.0
        return {
            "fr_run": self.embedded,
            "fr_skipped": max(0, self.observed - self.embedded),
            "fr_saved_pct": round(max(0.0, saved), 1),
        }


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)
