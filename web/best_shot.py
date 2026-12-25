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


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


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
    min_unknown_quality: float = 0.50    # "Unknown" (stranger) needs a good face: a poor one is no evidence
    outlier_cos: float = 0.38            # shots this far from the anchor feature are dropped
    min_shot_gap_sec: float = 0.25       # minimum temporal gap between retained top-K shots
    gap_override_margin: float = 0.15    # allow extra shot inside gap if beating best by this
    use_feat_norm_weight: bool = True    # weight fusion by pre-normalized feature norm when available
    same_person_cos: float = 0.50        # two Unknown tracks this close are one person (track split)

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
            min_unknown_quality=_env("FR_MIN_UNKNOWN_QUALITY", 0.50, 0.0, 1.0),
            outlier_cos=_env("FR_OUTLIER_COS", 0.38, 0.0, 0.95),
            min_shot_gap_sec=_env("FR_MIN_SHOT_GAP_SEC", 0.25, 0.0, 5.0),
            gap_override_margin=_env("FR_GAP_OVERRIDE_MARGIN", 0.15, 0.0, 1.0),
            use_feat_norm_weight=_env_bool("FR_NORM_WEIGHT", True),
        )

    def fingerprint(self) -> str:
        return (
            f"k={self.top_k}|y={self.max_yaw_deg:.0f}|p={self.max_pitch_deg:.0f}"
            f"|e={self.min_eye_px:.0f}|eq={self.early_quality:.2f}|mw={self.max_wait_sec:.1f}"
            f"|oc={self.outlier_cos:.2f}|gap={self.min_shot_gap_sec:.2f}"
            f"|gm={self.gap_override_margin:.2f}|nw={int(self.use_feat_norm_weight)}"
            f"|uq={self.min_unknown_quality:.2f}|geo1"
        )


def plausible_face(bbox: np.ndarray, lms: np.ndarray) -> bool:
    """Reject detections that are not a visible face, e.g. the top of a bowed head under a
    ceiling camera: there the eyes sit at the bottom of a wide box, and 5-point pose looks fine.

    Measured on CCTV (ChokePoint): recognized faces have eyes at 0.35-0.70 of the box height
    and box width/height 0.62-1.14; the limits below cut no recognized face.
    """
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return False
    eye_y = (float(lms[0][1] + lms[1][1]) * 0.5 - y1) / h
    return eye_y <= 0.70 and 0.50 <= w / h <= 1.40


def base_quality(det_score: float, yaw: float, pitch: float, lms: np.ndarray, cfg: BestShotConfig,
                 bbox: Optional[np.ndarray] = None) -> float:
    """Quality without sharpness (no image work). 0 means unusable; max is 1 - W_SHARP."""
    eye_px = float(np.hypot(*(lms[1] - lms[0])))
    yaw_lim = cfg.max_yaw_deg or 90.0
    pitch_lim = cfg.max_pitch_deg or 90.0
    if eye_px < cfg.min_eye_px or abs(yaw) > yaw_lim or abs(pitch) > pitch_lim:
        return 0.0
    if bbox is not None and not plausible_face(bbox, lms):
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


class SceneCutDetector:
    """Detects hard cuts in edited video (TV, YouTube), where a track must not continue.

    A cut changes both the colour distribution and most of the picture. Measured: cuts in
    Friends.mp4 have Bhattacharyya > 0.30 with 42-71% of thumbnail pixels changed; fixed CCTV
    (ChokePoint, a person right in front of the lens) never changes more than 13% of pixels.
    """

    def __init__(self, hist_dist: float = 0.30, changed_frac: float = 0.30):
        self.hist_dist = hist_dist
        self.changed_frac = changed_frac
        self._prev = None

    def reset(self) -> None:
        self._prev = None

    def is_cut(self, frame: np.ndarray) -> bool:
        thumb = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY).astype(np.int16)
        prev, self._prev = self._prev, (hist, gray)
        if prev is None:
            return False
        return (cv2.compareHist(prev[0], hist, cv2.HISTCMP_BHATTACHARYYA) > self.hist_dist
                and float((np.abs(prev[1] - gray) > 25).mean()) > self.changed_frac)


@dataclass(eq=False)
class Shot:
    quality: float
    aligned: np.ndarray
    frame: np.ndarray            # shared reference to the source frame, for the snapshot
    bbox: np.ndarray
    det_score: float
    pose: Tuple[float, float, float]
    feat: Optional[np.ndarray] = None  # filled once, the first time this shot is fused
    ts: float = 0.0              # when the person was seen (events report this, not the decision time)
    feat_norm: float = 0.0       # raw feature norm (AdaFace-style models), 0 when unavailable
    frame_idx: int = -1          # source video frame index, when known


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
        # Recent reports of this camera: (name, fused feature, time). The tracker can also split one
        # walk into two track ids; the second one is the same appearance.
        self._recent: List[Tuple[str, np.ndarray, float]] = []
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
        frame_idx: int = -1,
    ) -> Tuple[List[Tuple[TrackWindow, float]], List[Tuple[TrackWindow, str]]]:
        """Process one frame.

        ``faces``: (track_id, bbox, det_score, lms, pose) per tracked face.
        Returns (one (window, shot quality) per face, finished (window, reason)).
        Finished windows are already decided; the caller reports them and then
        calls ``close``.
        """
        views = [self._observe(now, frame, f, align_fn, frame_idx) for f in faces]
        finals = self._due_final(now)
        self._evaluate(self._due_early(now) + [w for w, _ in finals], embed_fn, match_fn, now)
        return views, finals

    def flush(self, now: float, embed_fn: EmbedFn, match_fn: MatchFn,
              same_video: bool = False) -> List[Tuple[TrackWindow, str]]:
        """Decide and hand back every open window (new video item, tracker reset, scene cut).

        ``same_video``: a cut inside one video. Track ids restart, but people reported a moment
        ago are still the same appearance, so the cross-track dedupe memory is kept.
        """
        finals = [(w, "lost") for w in self.windows.values()]
        self._evaluate([w for w, _ in finals], embed_fn, match_fn, now)
        self._reported.clear()  # track ids restart after a reset
        if not same_video:
            self._recent.clear()  # a different video item is a different scene
        return finals

    # -- per frame ---------------------------------------------------------

    def _observe(
        self, now: float, frame: np.ndarray, face: tuple, align_fn: AlignFn, frame_idx: int = -1
    ) -> Tuple[TrackWindow, float]:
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
        q = base_quality(det_score, pose[0], pose[1], lms, self.cfg, bbox)
        if q <= 0.0:
            return win, q

        full = len(win.shots) >= self.cfg.top_k
        gap = self.cfg.min_shot_gap_sec
        nearby = [s for s in win.shots if abs(now - s.ts) < gap] if (gap > 0.0 and win.shots) else []

        if nearby:
            closest = min(nearby, key=lambda s: abs(now - s.ts))
            can_replace = q + W_SHARP > closest.quality
            can_override = (not full) and (q + W_SHARP >= win.best_quality + self.cfg.gap_override_margin)
            if not (can_replace or can_override):
                return win, q
            aligned = align_fn(frame, lms)
            q += W_SHARP * sharpness(aligned)
            if q > closest.quality:
                win.shots.remove(closest)
                win.shots.append(Shot(q, aligned, frame, bbox, float(det_score), pose, ts=now, frame_idx=frame_idx))
                win.shots.sort(key=lambda s: s.quality, reverse=True)
            elif not full and q >= win.best_quality + self.cfg.gap_override_margin:
                win.shots.append(Shot(q, aligned, frame, bbox, float(det_score), pose, ts=now, frame_idx=frame_idx))
                win.shots.sort(key=lambda s: s.quality, reverse=True)
                del win.shots[self.cfg.top_k:]
            return win, q

        # Sharpness can add at most W_SHARP: skip the image work when the shot cannot get in.
        if full and q + W_SHARP <= win.shots[-1].quality:
            return win, q
        aligned = align_fn(frame, lms)
        q += W_SHARP * sharpness(aligned)
        if not full or q > win.shots[-1].quality:
            win.shots.append(Shot(q, aligned, frame, bbox, float(det_score), pose, ts=now, frame_idx=frame_idx))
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
            res = embed_fn([s.aligned for s in pending])
            if isinstance(res, tuple):
                raw_feats, raw_norms = res
                norms = np.asarray(raw_norms, dtype=np.float32) if raw_norms is not None else None
            else:
                raw_feats, norms = res, None
            feats = np.asarray(raw_feats, dtype=np.float32)
            for idx, (s, f) in enumerate(zip(pending, feats)):
                s.feat = f
                if norms is not None and idx < len(norms):
                    s.feat_norm = float(norms[idx])
            self.embedded += len(pending)
        for w in wins:
            w.rep_feat = self._fuse(w.shots)
            w.name, w.sim = match_fn(w.rep_feat)
            w.evaluated = True
            w.evaluated_quality = w.best_quality
            w.stale = False

    def _fuse(self, shots: List[Shot]) -> np.ndarray:
        """Quality-weighted fusion using an anchor-based outlier filter.

        When AdaFace feature norms are present (> 1.5), they modulate the heuristic
        quality weight because noisy/blurry crops have lower feature norms even if
        Laplacian variance looks high. Outlier pruning compares against the
        weighted-medoid anchor shot so two intruder frames cannot pull the mean away.
        """
        feats = np.stack([s.feat for s in shots]).astype(np.float32)
        w_heur = np.array([max(1e-3, float(s.quality)) for s in shots], dtype=np.float32)
        if self.cfg.use_feat_norm_weight and all(s.feat_norm > 1.5 for s in shots):
            norms = np.array([s.feat_norm for s in shots], dtype=np.float32)
            norm_w = np.clip((norms - 10.0) / 18.0, 0.10, 1.50).astype(np.float32)
            weights = (w_heur * norm_w).astype(np.float32)
        else:
            weights = w_heur

        if len(shots) == 1:
            return _unit(feats[0])

        if len(shots) >= 3:
            sim_mat = feats @ feats.T
            anchor_idx = int(np.argmax(sim_mat @ weights))
        else:
            anchor_idx = int(np.argmax(weights))

        anchor = feats[anchor_idx]
        keep = (feats @ anchor) >= self.cfg.outlier_cos
        keep[anchor_idx] = True
        return _unit(weights[keep] @ feats[keep])

    # -- reporting ----------------------------------------------------------

    def should_emit(self, win: TrackWindow, now: float) -> bool:
        name = win.name or "Unknown"
        floor = self.cfg.min_unknown_quality if name == "Unknown" else self.cfg.min_event_quality
        if not win.evaluated or win.best_quality < floor:
            return False
        horizon = now - self.cfg.presence_interval_sec
        if win.emitted_name == name:
            return win.last_emit_ts <= horizon
        # Same person just reported by another track of this camera (tracker split the walk):
        # the same enrolled name, or an Unknown with a near-identical face.
        for r_name, r_feat, r_ts in self._recent:
            if r_ts > horizon and r_name == name and (
                name != "Unknown" or float(r_feat @ win.rep_feat) >= self.cfg.same_person_cos
            ):
                return False
        return True

    def mark_emitted(self, win: TrackWindow, now: float) -> None:
        win.emitted_name = win.name or "Unknown"
        win.last_emit_ts = now
        horizon = now - self.cfg.presence_interval_sec
        self._recent = [r for r in self._recent if r[2] > horizon]
        self._recent.append((win.emitted_name, win.rep_feat, now))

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
