"""VOD Compare Mode: headless auto-run, Hungarian matching, pose OKS, tracker stability, synced playback, export."""

from __future__ import annotations

import csv
import io
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from web.engine import PersonDetectionEngine, draw_detections
from web.stream import DetectionResultCache, resize_max_dim
from web.tracker import PersonTracker

COCO_OKS_SIGMAS = np.array(
    [
        0.026, 0.025, 0.025, 0.035, 0.035,
        0.079, 0.079, 0.072, 0.072, 0.062, 0.062,
        0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
    ],
    dtype=np.float32,
)


def compute_iou_matrix(boxes_a: Sequence[Sequence[float]], boxes_b: Sequence[Sequence[float]]) -> np.ndarray:
    na, nb = len(boxes_a), len(boxes_b)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float32)
    a = np.asarray([b[:4] for b in boxes_a], dtype=np.float32)
    b = np.asarray([b[:4] for b in boxes_b], dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    area_b = np.maximum(1.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(1e-6, union), 0.0).astype(np.float32)


def compute_pair_pose_agreement(
    kp_a: Any,
    kp_b: Any,
    box_a: Sequence[float],
    box_b: Sequence[float],
    vis_thresh: float = 0.25,
) -> Optional[Tuple[float, float]]:
    """Return (oks, mean_normalized_kp_distance) for a matched person pair, or None."""
    if not kp_a or not kp_b:
        return None
    pa = np.asarray(kp_a, dtype=np.float32)
    pb = np.asarray(kp_b, dtype=np.float32)
    if pa.shape != (17, 3) or pb.shape != (17, 3):
        return None
    vis = (pa[:, 2] >= vis_thresh) & (pb[:, 2] >= vis_thresh)
    if not np.any(vis):
        return None

    area_a = max(1.0, float(box_a[2] - box_a[0]) * float(box_a[3] - box_a[1]))
    area_b = max(1.0, float(box_b[2] - box_b[0]) * float(box_b[3] - box_b[1]))
    s2 = max(16.0, 0.5 * (area_a + area_b))
    scale_len = float(np.sqrt(s2))

    diff = pa[vis, :2] - pb[vis, :2]
    d2 = np.sum(diff * diff, axis=1)
    d = np.sqrt(d2)
    norm_dist = float(np.mean(d / scale_len))

    vars_k = (2.0 * COCO_OKS_SIGMAS[vis]) ** 2
    oks = float(np.mean(np.exp(-d2 / (2.0 * s2 * vars_k))))
    return oks, norm_dist


def compute_tracker_stats(frames: Dict[int, dict], iou_thresh: float = 0.50) -> dict:
    """Compute unique track IDs, mean track length, and spatial fragmentation/switch proxy."""
    track_counts: Dict[int, int] = {}
    seen_ids: set = set()
    active_prev: Dict[int, Sequence[float]] = {}
    # recently_lost[tid] = (last_seen_idx, last_box)
    recently_lost: Dict[int, Tuple[int, Sequence[float]]] = {}
    switches = 0

    for fidx in sorted(frames.keys()):
        boxes = frames[fidx].get("boxes") or []
        cur_boxes: Dict[int, Sequence[float]] = {}
        for b in boxes:
            if len(b) > 5 and b[5] is not None:
                tid = int(b[5])
                cur_boxes[tid] = b[:4]
                track_counts[tid] = track_counts.get(tid, 0) + 1

        # Move tracks absent this frame into recently_lost
        for old_tid, old_box in active_prev.items():
            if old_tid not in cur_boxes:
                recently_lost[old_tid] = (fidx - 1, old_box)
        # Prune lost tracks older than 3 frames
        for lost_tid in [k for k, (ls_idx, _) in recently_lost.items() if fidx - ls_idx > 3]:
            del recently_lost[lost_tid]

        # Newly spawned tracks that overlap a recently lost track count as a fragmentation/switch
        for tid, box in cur_boxes.items():
            if tid not in seen_ids:
                if recently_lost:
                    lost_items = list(recently_lost.items())
                    ious = compute_iou_matrix([box], [item[1][1] for item in lost_items])[0]
                    if len(ious) > 0:
                        best_j = int(np.argmax(ious))
                        if float(ious[best_j]) >= iou_thresh:
                            switches += 1
                            del recently_lost[lost_items[best_j][0]]
                seen_ids.add(tid)

        active_prev = cur_boxes

    unique_ids = len(track_counts)
    mean_len = round(float(sum(track_counts.values()) / unique_ids), 2) if unique_ids > 0 else 0.0
    return {
        "unique_track_ids": unique_ids,
        "mean_track_length_frames": mean_len,
        "track_switches": switches,
    }


def _perf_summary(recs: Sequence[dict]) -> dict:
    if not recs:
        return {
            "mean_inference_ms": 0.0,
            "p95_inference_ms": 0.0,
            "mean_det_ms": 0.0,
            "mean_pose_ms": 0.0,
            "effective_fps": 0.0,
        }
    inf = np.array([float(r.get("inference_ms", 0.0)) for r in recs], dtype=np.float64)
    det = np.array([float(r.get("det_ms", 0.0)) for r in recs], dtype=np.float64)
    pose = np.array([float(r.get("pose_ms", 0.0)) for r in recs], dtype=np.float64)
    mean_inf = float(np.mean(inf))
    return {
        "mean_inference_ms": round(mean_inf, 3),
        "p95_inference_ms": round(float(np.percentile(inf, 95)), 3),
        "mean_det_ms": round(float(np.mean(det)), 3),
        "mean_pose_ms": round(float(np.mean(pose)), 3),
        "effective_fps": round(1000.0 / mean_inf, 2) if mean_inf > 1e-6 else 0.0,
    }


def compute_comparison(
    frames_a: Dict[int, dict],
    frames_b: Dict[int, dict],
    iou_thresh: float = 0.50,
    pose_enabled: bool = False,
    tracker_enabled: bool = True,
) -> dict:
    """Compute per-frame Hungarian matches (IoU >= 0.50) and aggregate agreement/perf/tracker/pose metrics."""
    all_indices = sorted(set(frames_a.keys()) | set(frames_b.keys()))
    per_frame: List[dict] = []
    frame_lookup: Dict[int, dict] = {}

    total_a = 0
    total_b = 0
    total_matched = 0
    total_a_only = 0
    total_b_only = 0
    all_ious: List[float] = []
    all_conf_deltas: List[float] = []
    all_oks: List[float] = []
    all_kp_dists: List[float] = []

    for fidx in all_indices:
        ra = frames_a.get(fidx) or {"boxes": [], "keypoints": [], "det_ms": 0.0, "pose_ms": 0.0, "inference_ms": 0.0}
        rb = frames_b.get(fidx) or {"boxes": [], "keypoints": [], "det_ms": 0.0, "pose_ms": 0.0, "inference_ms": 0.0}
        ba = ra.get("boxes") or []
        bb = rb.get("boxes") or []
        ka = ra.get("keypoints") or []
        kb = rb.get("keypoints") or []

        iou_mat = compute_iou_matrix(ba, bb)
        matched_pairs: List[Tuple[int, int, float]] = []
        matched_a: set = set()
        matched_b: set = set()
        if iou_mat.size > 0:
            rows, cols = linear_sum_assignment(1.0 - iou_mat)
            for r, c in zip(rows, cols):
                val = float(iou_mat[r, c])
                if val >= iou_thresh:
                    matched_pairs.append((int(r), int(c), val))
                    matched_a.add(int(r))
                    matched_b.add(int(c))

        a_only_idxs = [i for i in range(len(ba)) if i not in matched_a]
        b_only_idxs = [j for j in range(len(bb)) if j not in matched_b]

        m_cnt = len(matched_pairs)
        union_cnt = len(ba) + len(bb) - m_cnt
        agree_pct = round((m_cnt / union_cnt) * 100.0, 2) if union_cnt > 0 else 100.0

        pair_ious = [p[2] for p in matched_pairs]
        pair_deltas = [float(bb[c][4]) - float(ba[r][4]) for r, c, _ in matched_pairs]
        all_ious.extend(pair_ious)
        all_conf_deltas.extend(pair_deltas)

        frame_oks: List[float] = []
        frame_kp_d: List[float] = []
        if pose_enabled:
            for r, c, _ in matched_pairs:
                pa = ka[r] if r < len(ka) else None
                pb = kb[c] if c < len(kb) else None
                res_kp = compute_pair_pose_agreement(pa, pb, ba[r], bb[c])
                if res_kp is not None:
                    frame_oks.append(res_kp[0])
                    frame_kp_d.append(res_kp[1])
            all_oks.extend(frame_oks)
            all_kp_dists.extend(frame_kp_d)

        total_a += len(ba)
        total_b += len(bb)
        total_matched += m_cnt
        total_a_only += len(a_only_idxs)
        total_b_only += len(b_only_idxs)

        row_meta = {
            "frame_idx": int(fidx),
            "count_a": len(ba),
            "count_b": len(bb),
            "matched": m_cnt,
            "a_only": len(a_only_idxs),
            "b_only": len(b_only_idxs),
            "agreement_pct": agree_pct,
            "mean_iou": round(float(np.mean(pair_ious)), 4) if pair_ious else None,
            "conf_delta": round(float(np.mean(pair_deltas)), 4) if pair_deltas else None,
            "mean_oks": round(float(np.mean(frame_oks)), 4) if frame_oks else None,
            "mean_kp_dist": round(float(np.mean(frame_kp_d)), 4) if frame_kp_d else None,
            "det_ms_a": round(float(ra.get("det_ms", 0.0)), 3),
            "pose_ms_a": round(float(ra.get("pose_ms", 0.0)), 3),
            "inference_ms_a": round(float(ra.get("inference_ms", 0.0)), 3),
            "det_ms_b": round(float(rb.get("det_ms", 0.0)), 3),
            "pose_ms_b": round(float(rb.get("pose_ms", 0.0)), 3),
            "inference_ms_b": round(float(rb.get("inference_ms", 0.0)), 3),
            "_matched_pairs": matched_pairs,
            "_a_only_idxs": a_only_idxs,
            "_b_only_idxs": b_only_idxs,
        }
        per_frame.append(row_meta)
        frame_lookup[int(fidx)] = row_meta

    total_union = total_a + total_b - total_matched
    agreement_rate = round((total_matched / total_union) * 100.0, 2) if total_union > 0 else 100.0

    perf_a = _perf_summary([frames_a[i] for i in sorted(frames_a)])
    perf_b = _perf_summary([frames_b[i] for i in sorted(frames_b)])

    trk_a = compute_tracker_stats(frames_a, iou_thresh=iou_thresh) if tracker_enabled else None
    trk_b = compute_tracker_stats(frames_b, iou_thresh=iou_thresh) if tracker_enabled else None

    aggregate = {
        "frames_total": len(all_indices),
        "iou_threshold": iou_thresh,
        "agreement_rate_pct": agreement_rate,
        "mean_iou": round(float(np.mean(all_ious)), 4) if all_ious else 0.0,
        "total_a_detections": total_a,
        "total_b_detections": total_b,
        "total_matched": total_matched,
        "total_a_only": total_a_only,
        "total_b_only": total_b_only,
        "mean_conf_delta": round(float(np.mean(all_conf_deltas)), 4) if all_conf_deltas else 0.0,
        "perf_a": perf_a,
        "perf_b": perf_b,
        "tracker_a": trk_a,
        "tracker_b": trk_b,
        "pose_agreement": (
            {
                "matched_pose_pairs": len(all_oks),
                "mean_oks": round(float(np.mean(all_oks)), 4) if all_oks else None,
                "mean_oks_pct": round(float(np.mean(all_oks)) * 100.0, 2) if all_oks else None,
                "mean_norm_kp_dist": round(float(np.mean(all_kp_dists)), 4) if all_kp_dists else None,
            }
            if pose_enabled
            else None
        ),
    }
    return {
        "aggregate": aggregate,
        "per_frame": per_frame,
        "frame_lookup": frame_lookup,
    }


class CompareManager:
    """Runs headless cached/uncached comparison passes and renders synced frame diffs."""

    def __init__(self, engine: PersonDetectionEngine, det_cache: DetectionResultCache):
        self.engine = engine
        self.det_cache = det_cache
        self.lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._cancel = threading.Event()

        self._status: dict = {
            "state": "idle",
            "progress_pct": 0.0,
            "current_model": "",
            "frames_done": 0,
            "frames_total": 0,
            "cache_hit_a": False,
            "cache_hit_b": False,
            "eta_sec": None,
            "error": "",
        }
        self._active_run: Optional[dict] = None
        self._cap_lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._cap_path: str = ""
        self._cap_next_idx: int = 0

    def _set_status(self, **fields) -> None:
        with self.lock:
            self._status.update(fields)

    def get_status(self) -> dict:
        with self.lock:
            return dict(self._status)

    def start_compare(
        self,
        video_path: str,
        model_a: str,
        model_b: str,
        pose_enabled: bool = False,
        tracker_enabled: bool = True,
        tracker_type: str = "bytetrack",
        conf_threshold: float = 0.35,
        max_frames: int = 0,
    ) -> dict:
        p = Path(video_path)
        if not p.is_absolute():
            p = (self.engine.root / p).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Video file not found: {p}")
        for m in (model_a, model_b):
            if m not in self.engine.allowed_models:
                raise ValueError(f"Model '{m}' is not allowed under PROFILE={self.engine.profile}")

        self._cancel.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._cancel.clear()

        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
                self._cap_path = ""

        self._set_status(
            state="starting",
            progress_pct=0.0,
            current_model=model_a,
            frames_done=0,
            frames_total=0,
            cache_hit_a=False,
            cache_hit_b=False,
            eta_sec=None,
            error="",
        )
        cfg = {
            "video_path": str(p),
            "video_name": p.name,
            "model_a": model_a,
            "model_b": model_b,
            "pose_enabled": bool(pose_enabled),
            "tracker_enabled": bool(tracker_enabled),
            "tracker_type": (tracker_type or "bytetrack").lower(),
            "conf_threshold": max(0.05, min(0.95, float(conf_threshold))),
            "max_frames": max(0, int(max_frames or 0)),
        }
        self._thread = threading.Thread(target=self._run_worker, args=(cfg,), daemon=True)
        self._thread.start()
        return self.get_status()

    def _run_model_pass(
        self,
        video_path: str,
        video_key: Optional[str],
        model_name: str,
        pose_enabled: bool,
        tracker_enabled: bool,
        tracker_type: str,
        conf_threshold: float,
        max_frames: int,
        phase_state: str,
        base_pct: float,
        span_pct: float,
    ) -> Tuple[Dict[int, dict], bool, str, dict]:
        backend = self.engine.backend_for_model(model_name, pose_enabled)
        fp = DetectionResultCache.make_model_fingerprint(
            model_name=model_name,
            pose_enabled=pose_enabled,
            tracker_enabled=tracker_enabled,
            tracker_type=tracker_type,
            conf_threshold=conf_threshold,
            runtime_backend=backend,
        )
        cached = self.det_cache.load(video_key, fp)
        if cached is not None:
            frames = cached["frames"]
            if max_frames > 0:
                frames = {k: v for k, v in frames.items() if k < max_frames}
            return frames, True, backend, cached.get("meta") or {}

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if max_frames > 0 and (total <= 0 or max_frames < total):
            total = max_frames
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        tracker = PersonTracker(tracker_type=tracker_type, enabled=tracker_enabled)
        frames: Dict[int, dict] = {}
        actual_backend = backend
        t0 = time.perf_counter()
        idx = 0
        try:
            while not self._cancel.is_set():
                if max_frames > 0 and idx >= max_frames:
                    break
                ok, raw = cap.read()
                if not ok or raw is None:
                    break
                frame = resize_max_dim(raw, 960)
                res = self.engine.infer(
                    frame, model_name=model_name, pose=pose_enabled, conf_thresh=conf_threshold
                )
                actual_backend = res["backend"]
                boxes, kps = tracker.update(res["boxes"], res["keypoints"], frame)
                frames[idx] = {
                    "frame_idx": idx,
                    "det_ms": res["det_ms"],
                    "pose_ms": res["pose_ms"],
                    "inference_ms": res["inference_ms"],
                    "boxes": boxes,
                    "keypoints": kps,
                }
                idx += 1
                if idx % 5 == 0 or idx == total:
                    elapsed = max(0.001, time.perf_counter() - t0)
                    frac = min(1.0, idx / max(1, total)) if total > 0 else 0.0
                    eta = ((total - idx) / (idx / elapsed)) if (total > 0 and idx > 0) else None
                    self._set_status(
                        state=phase_state,
                        current_model=model_name,
                        frames_done=idx,
                        frames_total=total,
                        progress_pct=round(base_pct + span_pct * frac, 1),
                        eta_sec=round(eta, 1) if eta is not None else None,
                    )
        finally:
            cap.release()

        meta = {
            "video_path": video_path,
            "fps": round(raw_fps, 3),
            "width": width,
            "height": height,
            "total_frames": idx,
            "model_name": model_name,
            "pose_enabled": pose_enabled,
            "tracker_enabled": tracker_enabled,
            "tracker_type": tracker_type,
            "conf_threshold": conf_threshold,
            "backend": actual_backend,
        }
        if not self._cancel.is_set() and frames:
            fp_actual = DetectionResultCache.make_model_fingerprint(
                model_name=model_name,
                pose_enabled=pose_enabled,
                tracker_enabled=tracker_enabled,
                tracker_type=tracker_type,
                conf_threshold=conf_threshold,
                runtime_backend=actual_backend,
            )
            self.det_cache.save(video_key, fp_actual, frames, meta=meta)
        return frames, False, actual_backend, meta

    def _run_worker(self, cfg: dict) -> None:
        try:
            video_path = cfg["video_path"]
            vkey = DetectionResultCache.make_video_key(video_path)
            if vkey and cfg["max_frames"] > 0:
                vkey = f"{vkey}_n{cfg['max_frames']}"

            cap_probe = cv2.VideoCapture(video_path)
            raw_fps = float(cap_probe.get(cv2.CAP_PROP_FPS) or 25.0)
            if raw_fps < 5.0 or raw_fps > 60.0:
                raw_fps = 25.0
            vid_w = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            vid_h = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            vid_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap_probe.release()

            frames_a, hit_a, be_a, _ = self._run_model_pass(
                video_path,
                vkey,
                cfg["model_a"],
                cfg["pose_enabled"],
                cfg["tracker_enabled"],
                cfg["tracker_type"],
                cfg["conf_threshold"],
                cfg["max_frames"],
                "running_a",
                0.0,
                45.0,
            )
            if self._cancel.is_set():
                return
            self._set_status(cache_hit_a=hit_a, progress_pct=47.0)

            frames_b, hit_b, be_b, _ = self._run_model_pass(
                video_path,
                vkey,
                cfg["model_b"],
                cfg["pose_enabled"],
                cfg["tracker_enabled"],
                cfg["tracker_type"],
                cfg["conf_threshold"],
                cfg["max_frames"],
                "running_b",
                48.0,
                45.0,
            )
            if self._cancel.is_set():
                return
            self._set_status(state="computing", cache_hit_b=hit_b, progress_pct=95.0, eta_sec=0.0)

            comp = compute_comparison(
                frames_a,
                frames_b,
                iou_thresh=0.50,
                pose_enabled=cfg["pose_enabled"],
                tracker_enabled=cfg["tracker_enabled"],
            )
            run_data = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "video": {
                    "name": cfg["video_name"],
                    "path": video_path,
                    "video_key": vkey,
                    "width": vid_w,
                    "height": vid_h,
                    "fps": round(raw_fps, 3),
                    "total_frames": len(comp["per_frame"]) or vid_frames,
                },
                "hardware": {
                    "profile": self.engine.profile,
                    "gpu_name": self.engine.gpu_name,
                    "backend_a": be_a,
                    "backend_b": be_b,
                },
                "config": {
                    **cfg,
                    "cache_hit_a": hit_a,
                    "cache_hit_b": hit_b,
                },
                "frames_a": frames_a,
                "frames_b": frames_b,
                **comp,
            }
            with self.lock:
                self._active_run = run_data
            self._set_status(
                state="ready",
                progress_pct=100.0,
                current_model="",
                frames_done=run_data["video"]["total_frames"],
                frames_total=run_data["video"]["total_frames"],
                cache_hit_a=hit_a,
                cache_hit_b=hit_b,
                eta_sec=0.0,
                error="",
            )
        except Exception as exc:
            self._set_status(state="error", error=str(exc), eta_sec=None)

    def get_result(self) -> Optional[dict]:
        with self.lock:
            run = self._active_run
            if run is None:
                return None
            clean_frames = [
                {k: v for k, v in row.items() if not k.startswith("_")}
                for row in run["per_frame"]
            ]
            return {
                "created_at": run["created_at"],
                "video": run["video"],
                "hardware": run["hardware"],
                "config": run["config"],
                "aggregate": run["aggregate"],
                "per_frame": clean_frames,
            }

    def get_frame_meta(self, frame_idx: int) -> Optional[dict]:
        with self.lock:
            run = self._active_run
            if run is None:
                return None
            row = run["frame_lookup"].get(int(frame_idx))
            if row is None:
                return None
            return {k: v for k, v in row.items() if not k.startswith("_")}

    def _read_video_frame(self, video_path: str, frame_idx: int) -> Optional[np.ndarray]:
        with self._cap_lock:
            if self._cap is None or self._cap_path != video_path or not self._cap.isOpened():
                if self._cap is not None:
                    self._cap.release()
                self._cap = cv2.VideoCapture(video_path)
                self._cap_path = video_path
                self._cap_next_idx = 0
            if frame_idx != self._cap_next_idx:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, raw = self._cap.read()
            if not ok or raw is None:
                return None
            self._cap_next_idx = int(frame_idx) + 1
            return resize_max_dim(raw, 960)

    def render_frame(self, frame_idx: int, mode: str = "side_by_side") -> Optional[bytes]:
        with self.lock:
            run = self._active_run
            if run is None:
                return None
            video_path = run["video"]["path"]
            ra = run["frames_a"].get(frame_idx) or {"boxes": [], "keypoints": [], "inference_ms": 0.0}
            rb = run["frames_b"].get(frame_idx) or {"boxes": [], "keypoints": [], "inference_ms": 0.0}
            meta = run["frame_lookup"].get(frame_idx) or {}
            cfg = run["config"]

        base = self._read_video_frame(video_path, frame_idx)
        if base is None:
            return None

        pose_on = bool(cfg["pose_enabled"])
        ba = ra.get("boxes") or []
        bb = rb.get("boxes") or []
        ka = ra.get("keypoints") or []
        kb = rb.get("keypoints") or []
        matched_pairs = meta.get("_matched_pairs") or []
        matched_a_idxs = {p[0] for p in matched_pairs}
        matched_b_idxs = {p[1] for p in matched_pairs}

        if mode == "overlay_diff":
            canvas = base.copy()
            # Matched pairs from A (emerald), A-only (amber), B-only (cyan)
            m_boxes = [ba[i] for i in sorted(matched_a_idxs) if i < len(ba)]
            m_kps = [ka[i] if i < len(ka) else None for i in sorted(matched_a_idxs)]
            a_boxes = [ba[i] for i in range(len(ba)) if i not in matched_a_idxs]
            a_kps = [ka[i] if i < len(ka) else None for i in range(len(ba)) if i not in matched_a_idxs]
            b_boxes = [bb[j] for j in range(len(bb)) if j not in matched_b_idxs]
            b_kps = [kb[j] if j < len(kb) else None for j in range(len(bb)) if j not in matched_b_idxs]

            draw_detections(canvas, m_boxes, m_kps, color=(46, 204, 113), label_prefix="MATCH ", draw_skeleton=pose_on)
            draw_detections(canvas, a_boxes, a_kps, color=(11, 158, 245), kp_color=(11, 158, 245), label_prefix="A-ONLY ", draw_skeleton=pose_on)
            draw_detections(canvas, b_boxes, b_kps, color=(238, 211, 34), kp_color=(238, 211, 34), label_prefix="B-ONLY ", draw_skeleton=pose_on)

            hud = (
                f"F#{frame_idx} | Match:{len(m_boxes)}  A-only:{len(a_boxes)}  "
                f"B-only:{len(b_boxes)} | Agree:{meta.get('agreement_pct', 100.0):.1f}%"
            )
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (15, 23, 42), -1)
            cv2.putText(canvas, hud, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (241, 245, 249), 1, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            return buf.tobytes() if ok else None

        # Side-by-side: resize panels so combined width stays <= 1280 for responsive MJPEG/frame scrubbing
        ph, pw = base.shape[:2]
        panel_scale = min(1.0, 640.0 / max(1, pw))
        sw, sh = max(1, int(pw * panel_scale)), max(1, int(ph * panel_scale))

        left = base.copy()
        draw_detections(
            left,
            [ba[i] for i in range(len(ba)) if i in matched_a_idxs],
            [ka[i] if i < len(ka) else None for i in range(len(ba)) if i in matched_a_idxs],
            color=(46, 204, 113),
            draw_skeleton=pose_on,
        )
        draw_detections(
            left,
            [ba[i] for i in range(len(ba)) if i not in matched_a_idxs],
            [ka[i] if i < len(ka) else None for i in range(len(ba)) if i not in matched_a_idxs],
            color=(11, 158, 245),
            label_prefix="A-ONLY ",
            draw_skeleton=pose_on,
        )
        if panel_scale < 1.0:
            left = cv2.resize(left, (sw, sh))
        cv2.rectangle(left, (0, 0), (sw, 26), (15, 23, 42), -1)
        cv2.putText(
            left,
            f"A: {cfg['model_a']} | {len(ba)} det | {ra.get('inference_ms', 0):.1f}ms",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )

        right = base.copy()
        draw_detections(
            right,
            [bb[j] for j in range(len(bb)) if j in matched_b_idxs],
            [kb[j] if j < len(kb) else None for j in range(len(bb)) if j in matched_b_idxs],
            color=(46, 204, 113),
            draw_skeleton=pose_on,
        )
        draw_detections(
            right,
            [bb[j] for j in range(len(bb)) if j not in matched_b_idxs],
            [kb[j] if j < len(kb) else None for j in range(len(bb)) if j not in matched_b_idxs],
            color=(238, 211, 34),
            label_prefix="B-ONLY ",
            draw_skeleton=pose_on,
        )
        if panel_scale < 1.0:
            right = cv2.resize(right, (sw, sh))
        cv2.rectangle(right, (0, 0), (sw, 26), (15, 23, 42), -1)
        cv2.putText(
            right,
            f"B: {cfg['model_b']} | {len(bb)} det | {rb.get('inference_ms', 0):.1f}ms",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )

        divider = np.full((sh, 2, 3), (51, 65, 85), dtype=np.uint8)
        combined = np.hstack([left, divider, right])
        ok, buf = cv2.imencode(".jpg", combined, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return buf.tobytes() if ok else None

    def export_json(self) -> Optional[str]:
        res = self.get_result()
        if res is None:
            return None
        return json.dumps(res, indent=2)

    def export_csv(self) -> Optional[str]:
        res = self.get_result()
        if res is None:
            return None
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["# video", res["video"]["name"], "fps", res["video"]["fps"], "frames", res["video"]["total_frames"]])
        writer.writerow(["# hardware", res["hardware"]["gpu_name"], "profile", res["hardware"]["profile"], "backend_a", res["hardware"]["backend_a"], "backend_b", res["hardware"]["backend_b"]])
        writer.writerow(["# models", res["config"]["model_a"], "vs", res["config"]["model_b"], "pose", res["config"]["pose_enabled"], "tracker", res["config"]["tracker_enabled"], "conf", res["config"]["conf_threshold"]])
        writer.writerow(
            [
                "frame_idx",
                "count_a",
                "count_b",
                "matched",
                "a_only",
                "b_only",
                "agreement_pct",
                "mean_iou",
                "conf_delta",
                "mean_oks",
                "mean_kp_dist",
                "det_ms_a",
                "pose_ms_a",
                "inference_ms_a",
                "det_ms_b",
                "pose_ms_b",
                "inference_ms_b",
            ]
        )
        for row in res["per_frame"]:
            writer.writerow(
                [
                    row["frame_idx"],
                    row["count_a"],
                    row["count_b"],
                    row["matched"],
                    row["a_only"],
                    row["b_only"],
                    row["agreement_pct"],
                    row["mean_iou"] if row["mean_iou"] is not None else "",
                    row["conf_delta"] if row["conf_delta"] is not None else "",
                    row["mean_oks"] if row["mean_oks"] is not None else "",
                    row["mean_kp_dist"] if row["mean_kp_dist"] is not None else "",
                    row["det_ms_a"],
                    row["pose_ms_a"],
                    row["inference_ms_a"],
                    row["det_ms_b"],
                    row["pose_ms_b"],
                    row["inference_ms_b"],
                ]
            )
        return buf.getvalue()
