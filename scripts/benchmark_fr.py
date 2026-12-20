#!/usr/bin/env python3
"""Deterministic offline FR benchmark & comparison harness.

Replays local/cached preset videos frame-by-frame through the production
detection -> ByteTrack -> BestShotSelector -> FaceRecognitionEngine pipeline
using deterministic video-clock timestamps (frame_idx / fps).

Usage:
  python3 scripts/benchmark_fr.py run --name rafhan-01 --preset friends_cast
  python3 scripts/benchmark_fr.py compare rafhan-01 rafhan-01-enhanced-01
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import html
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from web.best_shot import BestShotConfig, BestShotSelector  # noqa: E402
from web.engine import FaceRecognitionEngine  # noqa: E402
from web.stream import (  # noqa: E402
    YouTubeVideoCache,
    extract_youtube_video_id,
    is_youtube_url,
)
from web.tracker import FaceTracker  # noqa: E402

DEFAULT_FRIENDS_CAST = ["Rachel", "Ross", "Monica", "Chandler", "Joey", "Phoebe"]
BENCHMARKS_ROOT = PROJECT_ROOT / "outputs" / "benchmarks"


def _git_info() -> Tuple[str, bool]:
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=PROJECT_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        dirty_out = (
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=PROJECT_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        return commit, bool(dirty_out)
    except Exception:
        return "unknown", False


def _pct(num: float, den: float) -> float:
    return round((num / den) * 100.0, 2) if den > 0 else 0.0


def _dist_stats(vals: List[float]) -> dict:
    if not vals:
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def _load_preset(preset_id: str) -> dict:
    presets_path = PROJECT_ROOT / "outputs" / "stream_presets.json"
    if not presets_path.exists():
        raise FileNotFoundError(f"Missing presets file: {presets_path}")
    data = json.loads(presets_path.read_text(encoding="utf-8"))
    for p in data.get("presets", []):
        if p.get("id") == preset_id:
            return p
    raise KeyError(f"Preset not found in {presets_path}: {preset_id}")


def _resolve_local_video(source: str, yt_cache: YouTubeVideoCache) -> Tuple[str, str]:
    """Return (video_key, local_file_path), downloading YouTube VOD into yt_cache if needed."""
    src = (source or "").strip()
    if is_youtube_url(src):
        vid = extract_youtube_video_id(src)
        if not vid:
            raise ValueError(f"Could not extract YouTube video id from: {src}")
        cached = yt_cache.get_cached_path(src)
        if not cached:
            print(f"[cache] Downloading YouTube VOD {vid} ({src}) -> outputs/yt_cache/{vid}.mp4 ...", flush=True)
            yt_cache._download_one(vid, src)
            cached = yt_cache.get_cached_path(src)
        if not cached or not Path(cached).exists():
            raise RuntimeError(f"Failed to download YouTube VOD {vid}: {src}")
        return f"yt_{vid}", str(Path(cached).resolve())

    p = Path(src)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Local video file not found: {p}")
    st = p.stat()
    sig = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    vkey = f"file_{hashlib.sha1(sig.encode('utf-8')).hexdigest()[:16]}"
    return vkey, str(p.resolve())


def _is_known_name(name: str) -> bool:
    return bool(name) and name != "Unknown"


def _compute_video_metrics(
    video_meta: dict,
    frame_records: Dict[int, List[dict]],
    tracks: Dict[int, dict],
    events: List[dict],
    selector_stats: dict,
    expected_cast: Set[str],
    video_fps: float,
    elapsed_sec: float,
) -> dict:
    frames_total = int(video_meta["frames_total"])
    detections_total = 0
    buffering_frames = 0
    unknown_frames = 0
    known_frames = 0
    known_sims: List[float] = []
    expected_frame_hits = 0
    wrong_cast_fp_frames = 0
    wrong_cast_counter: Counter = Counter()
    char_frame_counts: Counter = Counter()
    char_sims: Dict[str, List[float]] = defaultdict(list)

    for _fidx, entries in frame_records.items():
        for e in entries:
            detections_total += 1
            if e["buf"]:
                buffering_frames += 1
            elif e["n"] == "Unknown" or not e["n"]:
                unknown_frames += 1
            else:
                known_frames += 1
                sim = float(e["s"])
                name = e["n"]
                known_sims.append(sim)
                char_frame_counts[name] += 1
                char_sims[name].append(sim)
                if expected_cast:
                    if name in expected_cast:
                        expected_frame_hits += 1
                    else:
                        wrong_cast_fp_frames += 1
                        wrong_cast_counter[name] += 1

    unique_tracks = len(tracks)
    tracks_recognized = 0
    tracks_unknown = 0
    tracks_never_evaluated = 0
    wrong_cast_fp_tracks = 0
    tracks_with_flips = 0
    total_identity_flips = 0
    tt_id_frames: List[float] = []
    tt_eval_frames: List[float] = []
    track_known_sims: List[float] = []
    char_track_counts: Counter = Counter()

    for _tid, tr in tracks.items():
        fname = tr["final_name"]
        if not tr["ever_evaluated"]:
            tracks_never_evaluated += 1
        elif _is_known_name(fname):
            tracks_recognized += 1
            char_track_counts[fname] += 1
            if tr["max_sim"] > 0:
                track_known_sims.append(float(tr["max_sim"]))
            if expected_cast and fname not in expected_cast:
                wrong_cast_fp_tracks += 1
        else:
            tracks_unknown += 1

        flips = max(0, len(tr["known_sequence"]) - 1)
        if flips > 0:
            tracks_with_flips += 1
            total_identity_flips += flips

        if tr["first_eval_frame"] is not None:
            tt_eval_frames.append(float(tr["first_eval_frame"] - tr["first_frame"]))
        if tr["first_known_frame"] is not None:
            tt_id_frames.append(float(tr["first_known_frame"] - tr["first_frame"]))

    emitted_events = [ev for ev in events if ev.get("emitted")]
    wrong_cast_fp_events = sum(
        1
        for ev in events
        if expected_cast and _is_known_name(ev.get("name", "")) and ev["name"] not in expected_cast
    )
    char_event_counts: Counter = Counter(
        ev["name"] for ev in events if _is_known_name(ev.get("name", ""))
    )

    all_chars = sorted(set(expected_cast) | set(char_frame_counts.keys()) | set(char_track_counts.keys()))
    per_character = {}
    for ch in all_chars:
        sdist = _dist_stats(char_sims.get(ch, []))
        per_character[ch] = {
            "frames": int(char_frame_counts.get(ch, 0)),
            "tracks": int(char_track_counts.get(ch, 0)),
            "events": int(char_event_counts.get(ch, 0)),
            "is_expected": (ch in expected_cast) if expected_cast else True,
            "mean_sim": sdist["mean"],
            "median_sim": sdist["median"],
            "p10_sim": sdist["p10"],
            "p90_sim": sdist["p90"],
        }

    mean_tt_id_f = round(float(statistics.mean(tt_id_frames)), 2) if tt_id_frames else None
    med_tt_id_f = round(float(statistics.median(tt_id_frames)), 2) if tt_id_frames else None

    return {
        **video_meta,
        "elapsed_sec": round(elapsed_sec, 2),
        "throughput_fps": round(frames_total / elapsed_sec, 2) if elapsed_sec > 0 else 0.0,
        "detections_total": detections_total,
        "known_frames": known_frames,
        "unknown_frames": unknown_frames,
        "buffering_frames": buffering_frames,
        "known_frames_pct": _pct(known_frames, detections_total),
        "unknown_frames_pct": _pct(unknown_frames, detections_total),
        "buffering_frames_pct": _pct(buffering_frames, detections_total),
        "unique_tracks": unique_tracks,
        "tracks_recognized": tracks_recognized,
        "tracks_unknown": tracks_unknown,
        "tracks_never_evaluated": tracks_never_evaluated,
        "track_recognition_rate_pct": _pct(tracks_recognized, unique_tracks),
        "expected_cast_frame_hits": expected_frame_hits,
        "expected_cast_frames_pct": _pct(expected_frame_hits, detections_total),
        "wrong_cast_fp_frames": wrong_cast_fp_frames,
        "wrong_cast_fp_frames_pct": _pct(wrong_cast_fp_frames, detections_total),
        "wrong_cast_fp_tracks": wrong_cast_fp_tracks,
        "wrong_cast_fp_events": wrong_cast_fp_events,
        "wrong_cast_names": dict(wrong_cast_counter.most_common()),
        "finalized_events": len(events),
        "emitted_events": len(emitted_events),
        "tracks_with_flips": tracks_with_flips,
        "total_identity_flips": total_identity_flips,
        "time_to_id_frames": {
            "count": len(tt_id_frames),
            "mean": mean_tt_id_f,
            "median": med_tt_id_f,
        },
        "time_to_id_sec": {
            "mean": round(mean_tt_id_f / video_fps, 3) if mean_tt_id_f is not None else None,
            "median": round(med_tt_id_f / video_fps, 3) if med_tt_id_f is not None else None,
        },
        "time_to_eval_frames": {
            "count": len(tt_eval_frames),
            "mean": round(float(statistics.mean(tt_eval_frames)), 2) if tt_eval_frames else None,
            "median": round(float(statistics.median(tt_eval_frames)), 2) if tt_eval_frames else None,
        },
        "frame_similarity": _dist_stats(known_sims),
        "track_max_similarity": _dist_stats(track_known_sims),
        "fr_run": int(selector_stats.get("fr_run", 0)),
        "fr_skipped": int(selector_stats.get("fr_skipped", 0)),
        "fr_saved_pct": float(selector_stats.get("fr_saved_pct", 0.0)),
        "per_character": per_character,
    }


def _run_single_video(
    engine: FaceRecognitionEngine,
    source_cfg: dict,
    video_key: str,
    local_path: str,
    threshold: float,
    fr_det_conf: float,
    cfg: BestShotConfig,
    expected_cast: Set[str],
    max_frames: int = 0,
) -> Tuple[dict, dict]:
    cap = cv2.VideoCapture(local_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open cached video: {local_path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if raw_fps < 5.0 or raw_fps > 60.0:
        raw_fps = 25.0
    total_cap_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    tracker = FaceTracker(tracker_type="bytetrack")
    selector = BestShotSelector(cfg)
    embed = engine.extract_embeddings_with_norms
    match = lambda feat: engine._match_embedding_impl(feat, threshold)
    use_native_crop = os.getenv("FR_NATIVE_CROP", "true").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )

    frame_records: Dict[int, List[dict]] = {}
    tracks: Dict[int, dict] = {}
    events: List[dict] = []
    shot_frame_idx: Dict[int, int] = {}

    def _record_window_outcome(win, reason: str, now_ts: float, emitted: bool):
        tid = int(win.track_id)
        best = win.best
        b_fidx = shot_frame_idx.get(id(best), tracks[tid]["last_frame"]) if best is not None else tracks[tid]["last_frame"]
        b_box = [int(v) for v in best.bbox] if best is not None else list(tracks[tid]["best_bbox"])
        b_pose = [round(float(x), 1) for x in best.pose] if best is not None else [0.0, 0.0, 0.0]
        w_name = (win.name or "Unknown") if win.evaluated else ""

        tr = tracks.get(tid)
        if tr is not None and win.evaluated:
            tr["ever_evaluated"] = True
            tr["final_name"] = w_name or "Unknown"
            tr["final_sim"] = round(float(win.sim), 4)
            if float(win.best_quality) >= tr["best_quality"]:
                tr["best_quality"] = float(win.best_quality)
                tr["best_frame_idx"] = int(b_fidx)
                tr["best_bbox"] = b_box
            if _is_known_name(w_name):
                tr["max_sim"] = max(tr["max_sim"], float(win.sim))
                if not tr["known_sequence"] or tr["known_sequence"][-1] != w_name:
                    tr["known_sequence"].append(w_name)

        events.append(
            {
                "track_id": tid,
                "name": w_name,
                "evaluated": bool(win.evaluated),
                "similarity": round(float(win.sim), 4),
                "quality": round(float(win.best_quality), 3),
                "reason": reason,
                "emitted": bool(emitted),
                "observations": int(win.observations),
                "best_frame_idx": int(b_fidx),
                "bbox": b_box,
                "pose": b_pose,
            }
        )

    t0 = time.perf_counter()
    frame_idx = 0
    last_ts = 0.0

    try:
        while True:
            if max_frames > 0 and frame_idx >= max_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            h, w = frame.shape[:2]
            max_dim = max(w, h)
            native_frame = None
            if max_dim > 960:
                if use_native_crop:
                    native_frame = frame
                scale = 960.0 / max_dim
                frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))

            if native_frame is not None:
                sx = native_frame.shape[1] / float(frame.shape[1])
                sy = native_frame.shape[0] / float(frame.shape[0])

                def align_fn(_src_frame, lms):
                    nlms = np.asarray(lms, dtype=np.float32).copy()
                    nlms[:, 0] *= sx
                    nlms[:, 1] *= sy
                    return engine.align_face(native_frame, nlms)
            else:
                align_fn = engine.align_face

            now_ts = frame_idx / raw_fps
            last_ts = now_ts

            dets = engine.detect_faces(frame, conf_thresh=fr_det_conf)
            tracked = [t for t in tracker.update(dets, frame) if t[0] is not None]

            with engine.lock:
                faces_in = [
                    (int(tid), bbox, det, lms, engine.estimate_head_pose(lms))
                    for tid, bbox, det, lms in tracked
                ]
                views, finals = selector.step(now_ts, frame, faces_in, align_fn, embed, match)

                f_entries = []
                for (tid, bbox, det, _lms, pose), (win, quality) in zip(faces_in, views):
                    for s in win.shots:
                        sid = id(s)
                        if sid not in shot_frame_idx:
                            shot_frame_idx[sid] = frame_idx

                    buffering = not win.evaluated
                    pred_name = "" if buffering else (win.name or "Unknown")
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    sim_val = round(float(win.sim), 4)
                    q_val = round(float(quality), 3)
                    yaw, pitch, roll = [round(float(v), 1) for v in pose]

                    f_entries.append(
                        {
                            "t": tid,
                            "n": pred_name,
                            "s": sim_val,
                            "d": round(float(det), 4),
                            "q": q_val,
                            "b": [x1, y1, x2, y2],
                            "buf": buffering,
                            "y": yaw,
                            "p": pitch,
                            "r": roll,
                        }
                    )

                    tr = tracks.get(tid)
                    if tr is None:
                        tr = {
                            "track_id": tid,
                            "first_frame": frame_idx,
                            "last_frame": frame_idx,
                            "frame_count": 0,
                            "first_eval_frame": None,
                            "first_known_frame": None,
                            "ever_evaluated": False,
                            "final_name": "Unknown",
                            "final_sim": 0.0,
                            "max_sim": 0.0,
                            "best_quality": -1.0,
                            "best_frame_idx": frame_idx,
                            "best_bbox": [x1, y1, x2, y2],
                            "known_sequence": [],
                        }
                        tracks[tid] = tr

                    tr["last_frame"] = frame_idx
                    tr["frame_count"] += 1
                    if q_val >= tr["best_quality"]:
                        tr["best_quality"] = q_val
                        tr["best_frame_idx"] = frame_idx
                        tr["best_bbox"] = [x1, y1, x2, y2]
                    if not buffering:
                        tr["ever_evaluated"] = True
                        if tr["first_eval_frame"] is None:
                            tr["first_eval_frame"] = frame_idx
                        tr["final_name"] = pred_name
                        tr["final_sim"] = sim_val
                        if _is_known_name(pred_name):
                            if tr["first_known_frame"] is None:
                                tr["first_known_frame"] = frame_idx
                            tr["max_sim"] = max(tr["max_sim"], sim_val)
                            if not tr["known_sequence"] or tr["known_sequence"][-1] != pred_name:
                                tr["known_sequence"].append(pred_name)

                if f_entries:
                    frame_records[frame_idx] = f_entries

                for win, reason in finals:
                    emitted = selector.should_emit(win, now_ts)
                    _record_window_outcome(win, reason, now_ts, emitted)
                    if emitted:
                        selector.mark_emitted(win, now_ts)
                    selector.close(win, reason, now_ts)

            frame_idx += 1
            if frame_idx % 1000 == 0:
                dt = max(0.01, time.perf_counter() - t0)
                print(
                    f"  [{video_key}] {frame_idx}/{total_cap_frames or '?'} frames "
                    f"({frame_idx / dt:.1f} FPS, tracks={len(tracks)})",
                    flush=True,
                )

        # Flush remaining open track windows cleanly at EOF
        flush_ts = last_ts + cfg.track_lost_sec + 0.2
        with engine.lock:
            flushed = selector.flush(flush_ts, embed, match)
            for win, reason in flushed:
                emitted = selector.should_emit(win, flush_ts)
                _record_window_outcome(win, "eof_flush", flush_ts, emitted)
                if emitted:
                    selector.mark_emitted(win, flush_ts)
                selector.close(win, reason, flush_ts)
    finally:
        cap.release()

    elapsed_sec = time.perf_counter() - t0
    video_meta = {
        "slot_id": source_cfg.get("slot_id"),
        "label": source_cfg.get("label") or video_key,
        "source": source_cfg.get("source"),
        "video_key": video_key,
        "video_path": local_path,
        "video_fps": round(raw_fps, 3),
        "frames_total": frame_idx,
    }
    summary = _compute_video_metrics(
        video_meta=video_meta,
        frame_records=frame_records,
        tracks=tracks,
        events=events,
        selector_stats=selector.stats(),
        expected_cast=expected_cast,
        video_fps=raw_fps,
        elapsed_sec=elapsed_sec,
    )
    payload = {
        "video_key": video_key,
        "label": video_meta["label"],
        "video_path": local_path,
        "fps": round(raw_fps, 3),
        "frames_total": frame_idx,
        "frames": {str(k): v for k, v in frame_records.items()},
        "tracks": {str(k): v for k, v in tracks.items()},
        "events": events,
    }
    return summary, payload


def _aggregate_run(video_summaries: List[dict], expected_cast: Set[str]) -> dict:
    frames_total = sum(v["frames_total"] for v in video_summaries)
    elapsed_sec = sum(v["elapsed_sec"] for v in video_summaries)
    detections_total = sum(v["detections_total"] for v in video_summaries)
    known_frames = sum(v["known_frames"] for v in video_summaries)
    unknown_frames = sum(v["unknown_frames"] for v in video_summaries)
    buffering_frames = sum(v["buffering_frames"] for v in video_summaries)
    unique_tracks = sum(v["unique_tracks"] for v in video_summaries)
    tracks_recognized = sum(v["tracks_recognized"] for v in video_summaries)
    tracks_unknown = sum(v["tracks_unknown"] for v in video_summaries)
    tracks_never_evaluated = sum(v["tracks_never_evaluated"] for v in video_summaries)
    expected_cast_frame_hits = sum(v["expected_cast_frame_hits"] for v in video_summaries)
    wrong_cast_fp_frames = sum(v["wrong_cast_fp_frames"] for v in video_summaries)
    wrong_cast_fp_tracks = sum(v["wrong_cast_fp_tracks"] for v in video_summaries)
    wrong_cast_fp_events = sum(v["wrong_cast_fp_events"] for v in video_summaries)
    finalized_events = sum(v["finalized_events"] for v in video_summaries)
    emitted_events = sum(v["emitted_events"] for v in video_summaries)
    tracks_with_flips = sum(v["tracks_with_flips"] for v in video_summaries)
    total_identity_flips = sum(v["total_identity_flips"] for v in video_summaries)
    fr_run = sum(v["fr_run"] for v in video_summaries)
    fr_skipped = sum(v["fr_skipped"] for v in video_summaries)

    wrong_names: Counter = Counter()
    char_agg: Dict[str, dict] = {}
    for v in video_summaries:
        wrong_names.update(v.get("wrong_cast_names", {}))
        for ch, cd in v.get("per_character", {}).items():
            cur = char_agg.setdefault(
                ch,
                {"frames": 0, "tracks": 0, "events": 0, "is_expected": cd["is_expected"], "_wsim": []},
            )
            cur["frames"] += cd["frames"]
            cur["tracks"] += cd["tracks"]
            cur["events"] += cd["events"]
            if cd["mean_sim"] is not None and cd["frames"] > 0:
                cur["_wsim"].append((cd["mean_sim"], cd["frames"]))

    for _ch, cd in char_agg.items():
        wsum = sum(m * w for m, w in cd["_wsim"])
        wtot = sum(w for _, w in cd["_wsim"])
        cd["mean_sim"] = round(wsum / wtot, 4) if wtot > 0 else None
        del cd["_wsim"]

    # Weighted averages for distributions where raw arrays aren't merged
    sim_pairs = [
        (v["frame_similarity"]["mean"], v["frame_similarity"]["count"])
        for v in video_summaries
        if v["frame_similarity"]["mean"] is not None
    ]
    mean_frame_sim = (
        round(sum(m * c for m, c in sim_pairs) / sum(c for _, c in sim_pairs), 4)
        if sim_pairs
        else None
    )
    tsim_pairs = [
        (v["track_max_similarity"]["mean"], v["track_max_similarity"]["count"])
        for v in video_summaries
        if v["track_max_similarity"]["mean"] is not None
    ]
    mean_track_sim = (
        round(sum(m * c for m, c in tsim_pairs) / sum(c for _, c in tsim_pairs), 4)
        if tsim_pairs
        else None
    )
    tt_pairs = [
        (v["time_to_id_frames"]["mean"], v["time_to_id_frames"]["count"], v["video_fps"])
        for v in video_summaries
        if v["time_to_id_frames"]["mean"] is not None
    ]
    mean_tt_f = (
        round(sum(m * c for m, c, _ in tt_pairs) / sum(c for _, c, _ in tt_pairs), 2)
        if tt_pairs
        else None
    )
    mean_tt_s = (
        round(sum((m / fps) * c for m, c, fps in tt_pairs) / sum(c for _, c, _ in tt_pairs), 3)
        if tt_pairs
        else None
    )

    total_obs = fr_run + fr_skipped
    return {
        "frames_total": frames_total,
        "elapsed_sec": round(elapsed_sec, 2),
        "throughput_fps": round(frames_total / elapsed_sec, 2) if elapsed_sec > 0 else 0.0,
        "detections_total": detections_total,
        "known_frames": known_frames,
        "unknown_frames": unknown_frames,
        "buffering_frames": buffering_frames,
        "known_frames_pct": _pct(known_frames, detections_total),
        "unknown_frames_pct": _pct(unknown_frames, detections_total),
        "buffering_frames_pct": _pct(buffering_frames, detections_total),
        "unique_tracks": unique_tracks,
        "tracks_recognized": tracks_recognized,
        "tracks_unknown": tracks_unknown,
        "tracks_never_evaluated": tracks_never_evaluated,
        "track_recognition_rate_pct": _pct(tracks_recognized, unique_tracks),
        "expected_cast_frame_hits": expected_cast_frame_hits,
        "expected_cast_frames_pct": _pct(expected_cast_frame_hits, detections_total),
        "wrong_cast_fp_frames": wrong_cast_fp_frames,
        "wrong_cast_fp_frames_pct": _pct(wrong_cast_fp_frames, detections_total),
        "wrong_cast_fp_tracks": wrong_cast_fp_tracks,
        "wrong_cast_fp_events": wrong_cast_fp_events,
        "wrong_cast_names": dict(wrong_names.most_common()),
        "finalized_events": finalized_events,
        "emitted_events": emitted_events,
        "tracks_with_flips": tracks_with_flips,
        "total_identity_flips": total_identity_flips,
        "mean_frame_similarity": mean_frame_sim,
        "mean_track_max_similarity": mean_track_sim,
        "mean_time_to_id_frames": mean_tt_f,
        "mean_time_to_id_sec": mean_tt_s,
        "fr_run": fr_run,
        "fr_skipped": fr_skipped,
        "fr_saved_pct": round((fr_skipped / total_obs) * 100.0, 1) if total_obs > 0 else 0.0,
        "per_character": dict(sorted(char_agg.items(), key=lambda kv: (-kv[1]["frames"], kv[0]))),
    }


def _render_summary_md(summary: dict) -> str:
    agg = summary["aggregate"]
    lines = [
        f"# FR Benchmark Report: `{summary['name']}`",
        "",
        f"- **Created**: {summary['created_at']}",
        f"- **Preset**: `{summary['preset']}` ({len(summary['videos'])} videos, {agg['frames_total']} frames)",
        f"- **Git Commit**: `{summary['git_commit']}`{' (dirty)' if summary['git_dirty'] else ''}",
        f"- **Recognizer**: `{summary['recognizer']}` (threshold={summary['threshold']}, det_conf={summary['fr_det_conf']}, db_fp=`{summary['db_fingerprint']}`)",
        f"- **Strategy Config**: `{json.dumps(summary.get('strategy_config', {}))}`",
        f"- **Gallery**: {summary['enrolled_people']} people / {summary['enrolled_vectors']} vectors",
        f"- **BestShotConfig**: `{json.dumps(summary['best_shot_config'])}`",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Frames / Detections | {agg['frames_total']:,} / {agg['detections_total']:,} |",
        f"| Unique Tracks (ByteTrack) | {agg['unique_tracks']:,} |",
        f"| Track Recognition Rate | **{agg['track_recognition_rate_pct']}%** ({agg['tracks_recognized']}/{agg['unique_tracks']}) |",
        f"| Recognized Frames / Unknown / Buffering | {agg['known_frames_pct']}% / {agg['unknown_frames_pct']}% / {agg['buffering_frames_pct']}% |",
        f"| Expected Cast Frame Hits | **{agg['expected_cast_frames_pct']}%** ({agg['expected_cast_frame_hits']:,}) |",
        f"| Wrong-Cast False Positives | {agg['wrong_cast_fp_tracks']} tracks / {agg['wrong_cast_fp_frames']} frames ({agg['wrong_cast_fp_frames_pct']}%) |",
        f"| Mean Similarity (Frames / Track Max) | {agg['mean_frame_similarity']} / {agg['mean_track_max_similarity']} |",
        f"| Track Identity Flips | {agg['total_identity_flips']} flips across {agg['tracks_with_flips']} tracks |",
        f"| Mean Time-to-First-ID | {agg['mean_time_to_id_frames']} frames ({agg['mean_time_to_id_sec']}s) |",
        f"| FR Embeddings Run / Saved | {agg['fr_run']:,} run (**{agg['fr_saved_pct']}%** saved) |",
        f"| Throughput | {agg['throughput_fps']} FPS ({agg['elapsed_sec']}s total) |",
        "",
        "## Per-Video Breakdown",
        "",
        "| Video | Frames | Dets | Tracks | Track Rec % | Frame Known % | Wrong-Cast FP (Tracks/Frames) | Flips | Mean Sim | FR Saved % | FPS |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for v in summary["videos"]:
        lines.append(
            f"| {v['label']} (`{v['video_key']}`) | {v['frames_total']:,} | {v['detections_total']:,} | "
            f"{v['unique_tracks']} | {v['track_recognition_rate_pct']}% | {v['known_frames_pct']}% | "
            f"{v['wrong_cast_fp_tracks']} / {v['wrong_cast_fp_frames']} | {v['total_identity_flips']} | "
            f"{v['frame_similarity']['mean']} | {v['fr_saved_pct']}% | {v['throughput_fps']} |"
        )

    lines += [
        "",
        "## Character Breakdown",
        "",
        "| Person | Expected | Frames | Tracks | Events | Mean Sim |",
        "| :--- | :---: | ---: | ---: | ---: | ---: |",
    ]
    for ch, cd in agg["per_character"].items():
        if cd["frames"] == 0 and cd["tracks"] == 0 and not cd["is_expected"]:
            continue
        lines.append(
            f"| {ch} | {'Yes' if cd['is_expected'] else 'NO (FP)'} | {cd['frames']:,} | {cd['tracks']} | {cd['events']} | {cd['mean_sim']} |"
        )

    if agg["wrong_cast_names"]:
        lines += ["", "## Wrong-Cast False Positive Names", ""]
        for name, cnt in agg["wrong_cast_names"].items():
            lines.append(f"- `{name}`: {cnt} frames")
    lines.append("")
    return "\n".join(lines)


def cmd_run(args: argparse.Namespace) -> int:
    run_name = args.name.strip()
    if not run_name:
        raise ValueError("--name must not be empty")

    preset = _load_preset(args.preset)
    sources = preset.get("sources", [])
    if not sources:
        raise ValueError(f"Preset {args.preset} has no sources")

    expected_cast: Set[str] = set()
    if args.expected_cast:
        expected_cast = {x.strip() for x in args.expected_cast.split(",") if x.strip()}
    elif args.preset == "friends_cast":
        expected_cast = set(DEFAULT_FRIENDS_CAST)

    print(f"[benchmark] Loading FaceRecognitionEngine ...", flush=True)
    engine = FaceRecognitionEngine(PROJECT_ROOT)
    yt_cache = YouTubeVideoCache(PROJECT_ROOT)
    cfg = BestShotConfig.from_env()
    threshold = float(args.threshold) if args.threshold is not None else float(engine.threshold)

    try:
        fr_det_conf = max(0.05, min(0.95, float(os.getenv("FR_DET_CONF", "0.20"))))
    except ValueError:
        fr_det_conf = 0.20

    # Resolve & cache all videos upfront
    resolved_items = []
    for s in sources:
        vkey, lpath = _resolve_local_video(s["source"], yt_cache)
        resolved_items.append((s, vkey, lpath))
        print(f"[ready] {s.get('label', vkey)} -> {vkey} ({lpath})", flush=True)

    run_dir = BENCHMARKS_ROOT / run_name
    frames_dir = run_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    video_summaries = []
    for s, vkey, lpath in resolved_items:
        print(f"\n[run:{run_name}] Processing {s.get('label', vkey)} ({vkey}) ...", flush=True)
        v_sum, v_payload = _run_single_video(
            engine=engine,
            source_cfg=s,
            video_key=vkey,
            local_path=lpath,
            threshold=threshold,
            fr_det_conf=fr_det_conf,
            cfg=cfg,
            expected_cast=expected_cast,
            max_frames=args.max_frames,
        )
        video_summaries.append(v_sum)
        out_gz = frames_dir / f"{vkey}.json.gz"
        with gzip.open(out_gz, "wt", encoding="utf-8", compresslevel=5) as f:
            json.dump(v_payload, f, separators=(",", ":"))
        print(
            f"[done] {vkey}: frames={v_sum['frames_total']}, tracks={v_sum['unique_tracks']}, "
            f"track_rec={v_sum['track_recognition_rate_pct']}%, wrong_fp_tracks={v_sum['wrong_cast_fp_tracks']}, "
            f"fr_saved={v_sum['fr_saved_pct']}%, fps={v_sum['throughput_fps']}",
            flush=True,
        )

    git_commit, git_dirty = _git_info()
    with engine.lock:
        db_fp = engine.get_db_fingerprint()
        rec_id = engine.recognizer_id
        enrolled_vectors = int(len(engine.labels))
        enrolled_people = int(len(set(engine.labels)))
        strategy_cfg = {
            "detector": engine.active_detector,
            "active_provider": engine.active_provider,
            "native_crop": os.getenv("FR_NATIVE_CROP", "true").strip().lower() not in ("0", "false", "no", "off"),
            "use_trt_fp16": engine.use_trt_fp16,
            "flip_tta": engine.flip_tta,
            "match_margin": engine.match_margin,
            "multi_template_mode": engine.multi_template_mode,
            "asnorm_enabled": engine.asnorm_enabled,
            "asnorm_topk": engine.asnorm_topk,
            "min_shot_gap_sec": cfg.min_shot_gap_sec,
            "outlier_cos": cfg.outlier_cos,
            "use_feat_norm_weight": cfg.use_feat_norm_weight,
        }

    summary = {
        "name": run_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "recognizer": rec_id,
        "db_fingerprint": db_fp,
        "enrolled_people": enrolled_people,
        "enrolled_vectors": enrolled_vectors,
        "threshold": round(threshold, 4),
        "fr_det_conf": round(fr_det_conf, 4),
        "strategy_config": strategy_cfg,
        "best_shot_config": vars(cfg),
        "preset": args.preset,
        "expected_cast": sorted(expected_cast),
        "aggregate": _aggregate_run(video_summaries, expected_cast),
        "videos": video_summaries,
    }

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "summary.md").write_text(_render_summary_md(summary), encoding="utf-8")
    print(f"\n[benchmark] Saved run '{run_name}' to {run_dir}", flush=True)
    return 0


def _bbox_iou(b1: List[int], b2: List[int]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    iw = max(0, x2 - x1)
    ih = max(0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / float(a1 + a2 - inter)


def _match_tracks(tracks_a: Dict[str, dict], tracks_b: Dict[str, dict], same_ids_likely: bool) -> List[Tuple[dict, dict]]:
    pairs: List[Tuple[dict, dict]] = []
    used_b: Set[str] = set()
    unmatched_a: List[dict] = []

    for tid_s, ta in tracks_a.items():
        tb = tracks_b.get(tid_s)
        if tb is not None:
            # Verify overlap before trusting identical track_id (handles same tracker/det runs cleanly)
            ov = min(ta["last_frame"], tb["last_frame"]) - max(ta["first_frame"], tb["first_frame"]) + 1
            if ov > 0 and (same_ids_likely or _bbox_iou(ta["best_bbox"], tb["best_bbox"]) >= 0.25):
                pairs.append((ta, tb))
                used_b.add(tid_s)
                continue
        unmatched_a.append(ta)

    # Greedy fallback matching by temporal overlap + bbox IoU for unmatched tracks
    candidates = []
    for ta in unmatched_a:
        for tid_b, tb in tracks_b.items():
            if tid_b in used_b:
                continue
            ov = min(ta["last_frame"], tb["last_frame"]) - max(ta["first_frame"], tb["first_frame"]) + 1
            if ov <= 0:
                continue
            iou = _bbox_iou(ta["best_bbox"], tb["best_bbox"])
            if iou >= 0.30:
                candidates.append((iou * ov, ta, tb, tid_b))

    candidates.sort(key=lambda x: -x[0])
    seen_a: Set[int] = set()
    for _score, ta, tb, tid_b in candidates:
        if ta["track_id"] in seen_a or tid_b in used_b:
            continue
        seen_a.add(ta["track_id"])
        used_b.add(tid_b)
        pairs.append((ta, tb))
    return pairs


def _extract_crop_b64(cap: cv2.VideoCapture, frame_idx: int, bbox: List[int]) -> str:
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
    ok, frame = cap.read()
    if not ok or frame is None:
        return ""
    h, w = frame.shape[:2]
    max_dim = max(w, h)
    if max_dim > 960:
        scale = 960.0 / max_dim
        frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px, py = int(bw * 0.25), int(bh * 0.25)
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(fw, x2 + px), min(fh, y2 + py)
    if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
        return ""
    crop = cv2.resize(frame[cy1:cy2, cx1:cx2], (140, 140), interpolation=cv2.INTER_AREA)
    ok_enc, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok_enc:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _classify_disagreement(name_a: str, name_b: str, expected_cast: Set[str]) -> str:
    ka = _is_known_name(name_a)
    kb = _is_known_name(name_b)
    if expected_cast:
        fp_a = ka and name_a not in expected_cast
        fp_b = kb and name_b not in expected_cast
        if fp_b and not fp_a:
            return "fp_introduced"
        if fp_a and not fp_b:
            return "fp_fixed"
    if not ka and kb:
        return "gained_recognition"
    if ka and not kb:
        return "lost_recognition"
    return "identity_changed"


def _render_disagreements_html(run_a: str, run_b: str, items: List[dict], counts: dict) -> str:
    cards_html = []
    badge_styles = {
        "fp_introduced": ("#dc2626", "FP Introduced"),
        "fp_fixed": ("#16a34a", "FP Fixed"),
        "identity_changed": ("#d97706", "Identity Changed"),
        "gained_recognition": ("#2563eb", "Gained Recognition"),
        "lost_recognition": ("#9333ea", "Lost Recognition"),
    }
    for it in items:
        col, cat_lbl = badge_styles.get(it["category"], ("#475569", it["category"]))
        img_a = f'<img src="{it["crop_a"]}" alt="A"/>' if it["crop_a"] else '<div class="nocrop">No crop</div>'
        img_b = f'<img src="{it["crop_b"]}" alt="B"/>' if it["crop_b"] else '<div class="nocrop">No crop</div>'
        cards_html.append(
            f'<div class="card" data-cat="{html.escape(it["category"])}" data-vid="{html.escape(it["video_key"])}">'
            f'<div class="card-head"><span class="badge" style="background:{col}">{html.escape(cat_lbl)}</span>'
            f'<span class="meta">{html.escape(it["video_label"])} · frames {it["frame_range"]}</span></div>'
            f'<div class="pair">'
            f'<div class="side">{img_a}<div class="lbl a">{html.escape(run_a)}: <b>{html.escape(it["name_a"])}</b> ({it["sim_a"]:.3f})<br/><small>frame #{it["frame_a"]} · T{it["tid_a"]}</small></div></div>'
            f'<div class="side">{img_b}<div class="lbl b">{html.escape(run_b)}: <b>{html.escape(it["name_b"])}</b> ({it["sim_b"]:.3f})<br/><small>frame #{it["frame_b"]} · T{it["tid_b"]}</small></div></div>'
            f'</div></div>'
        )

    filter_btns = [f'<button class="btn active" onclick="filterCat(\'all\', this)">All ({sum(counts.values())})</button>']
    for k, (_, lbl) in badge_styles.items():
        filter_btns.append(f'<button class="btn" onclick="filterCat(\'{k}\', this)">{lbl} ({counts.get(k, 0)})</button>')

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>FR Disagreements: {html.escape(run_a)} vs {html.escape(run_b)}</title>
<style>
body{{margin:0;padding:20px;background:#0f172a;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif}}
h1{{margin:0 0 8px;font-size:20px}} .sub{{color:#94a3b8;font-size:13px;margin-bottom:14px}}
.bar{{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px}}
.btn{{background:#1e293b;color:#cbd5e1;border:1px solid #334155;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:13px}}
.btn.active{{background:#3b82f6;color:#fff;border-color:#60a5fa}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}}
.card{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:10px}}
.card-head{{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;font-size:12px}}
.badge{{padding:2px 8px;border-radius:999px;color:#fff;font-weight:600;font-size:11px;white-space:nowrap}}
.meta{{color:#94a3b8;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}
.side{{background:#0f172a;border-radius:6px;padding:6px;text-align:center}}
.side img{{width:140px;height:140px;object-fit:cover;border-radius:4px;display:block;margin:0 auto 6px}}
.nocrop{{width:140px;height:140px;display:flex;align-items:center;justify-content:center;background:#1e293b;margin:0 auto 6px;color:#64748b;font-size:12px}}
.lbl{{font-size:12px;line-height:1.35}} .lbl small{{color:#94a3b8}}
</style></head><body>
<h1>Visual Disagreements: <code>{html.escape(run_a)}</code> vs <code>{html.escape(run_b)}</code></h1>
<div class="sub">Showing up to 250 prioritized tracks where final identity differs between runs.</div>
<div class="bar">{''.join(filter_btns)}</div>
<div class="grid">{''.join(cards_html)}</div>
<script>
function filterCat(cat, btn){{
  document.querySelectorAll('.btn').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c=>{{
    c.style.display = (cat==='all' || c.dataset.cat===cat) ? '' : 'none';
  }});
}}
</script></body></html>"""


def cmd_compare(args: argparse.Namespace) -> int:
    run_a, run_b = args.run_a.strip(), args.run_b.strip()
    dir_a, dir_b = BENCHMARKS_ROOT / run_a, BENCHMARKS_ROOT / run_b
    sum_a = json.loads((dir_a / "summary.json").read_text(encoding="utf-8"))
    sum_b = json.loads((dir_b / "summary.json").read_text(encoding="utf-8"))

    expected_cast = set(sum_a.get("expected_cast") or sum_b.get("expected_cast") or [])
    aa, ab = sum_a["aggregate"], sum_b["aggregate"]

    metrics_spec = [
        ("Track Recognition Rate (%)", "track_recognition_rate_pct", True),
        ("Tracks Recognized", "tracks_recognized", True),
        ("Expected Cast Frames (%)", "expected_cast_frames_pct", True),
        ("Known Frames (%)", "known_frames_pct", True),
        ("Unknown Frames (%)", "unknown_frames_pct", False),
        ("Buffering Frames (%)", "buffering_frames_pct", False),
        ("Wrong-Cast FP Tracks", "wrong_cast_fp_tracks", False),
        ("Wrong-Cast FP Frames", "wrong_cast_fp_frames", False),
        ("Total Identity Flips", "total_identity_flips", False),
        ("Mean Frame Similarity", "mean_frame_similarity", True),
        ("Mean Track Max Similarity", "mean_track_max_similarity", True),
        ("Mean Time-to-First-ID (frames)", "mean_time_to_id_frames", False),
        ("Mean Time-to-First-ID (sec)", "mean_time_to_id_sec", False),
        ("FR Embeddings Run", "fr_run", False),
        ("FR Saved (%)", "fr_saved_pct", True),
        ("Throughput (FPS)", "throughput_fps", True),
    ]

    deltas = {}
    for label, key, _ in metrics_spec:
        va, vb = aa.get(key), ab.get(key)
        diff = round(vb - va, 4) if (isinstance(va, (int, float)) and isinstance(vb, (int, float))) else None
        deltas[key] = {"label": label, "a": va, "b": vb, "delta": diff}

    same_det_cfg = sum_a.get("fr_det_conf") == sum_b.get("fr_det_conf")
    disagreements = []
    counts: Counter = Counter()
    vmap_a = {v["video_key"]: v for v in sum_a["videos"]}
    vmap_b = {v["video_key"]: v for v in sum_b["videos"]}
    common_keys = [k for k in vmap_a if k in vmap_b]

    for vkey in common_keys:
        fa = json.load(gzip.open(dir_a / "frames" / f"{vkey}.json.gz", "rt", encoding="utf-8"))
        fb = json.load(gzip.open(dir_b / "frames" / f"{vkey}.json.gz", "rt", encoding="utf-8"))
        matched = _match_tracks(fa["tracks"], fb["tracks"], same_ids_likely=same_det_cfg)
        for ta, tb in matched:
            na = ta["final_name"] or ("Buffering" if not ta["ever_evaluated"] else "Unknown")
            nb = tb["final_name"] or ("Buffering" if not tb["ever_evaluated"] else "Unknown")
            if na != nb:
                cat = _classify_disagreement(na, nb, expected_cast)
                counts[cat] += 1
                disagreements.append(
                    {
                        "category": cat,
                        "video_key": vkey,
                        "video_label": vmap_a[vkey]["label"],
                        "video_path": fa.get("video_path") or fb.get("video_path"),
                        "tid_a": ta["track_id"],
                        "tid_b": tb["track_id"],
                        "name_a": na,
                        "name_b": nb,
                        "sim_a": float(ta["final_sim"]),
                        "sim_b": float(tb["final_sim"]),
                        "frame_a": int(ta["best_frame_idx"]),
                        "frame_b": int(tb["best_frame_idx"]),
                        "bbox_a": ta["best_bbox"],
                        "bbox_b": tb["best_bbox"],
                        "frame_range": f"{min(ta['first_frame'], tb['first_frame'])}-{max(ta['last_frame'], tb['last_frame'])}",
                    }
                )

    prio = {"fp_introduced": 0, "fp_fixed": 1, "identity_changed": 2, "gained_recognition": 3, "lost_recognition": 4}
    disagreements.sort(key=lambda d: (prio.get(d["category"], 9), -abs(d["sim_b"] - d["sim_a"])))
    shown = disagreements[:250]

    # Extract face crops grouped by video
    by_vid: Dict[str, List[dict]] = defaultdict(list)
    for d in shown:
        by_vid[d["video_path"]].append(d)
    for vpath, items in by_vid.items():
        cap = cv2.VideoCapture(vpath) if vpath and Path(vpath).exists() else None
        try:
            for d in items:
                d["crop_a"] = _extract_crop_b64(cap, d["frame_a"], d["bbox_a"]) if cap and cap.isOpened() else ""
                d["crop_b"] = _extract_crop_b64(cap, d["frame_b"], d["bbox_b"]) if cap and cap.isOpened() else ""
        finally:
            if cap is not None:
                cap.release()

    out_dir = BENCHMARKS_ROOT / f"compare_{run_a}_vs_{run_b}"
    out_dir.mkdir(parents=True, exist_ok=True)

    comp_json = {
        "run_a": run_a,
        "run_b": run_b,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "deltas": deltas,
        "disagreement_counts": dict(counts),
        "total_disagreements": len(disagreements),
    }
    (out_dir / "comparison.json").write_text(json.dumps(comp_json, indent=2), encoding="utf-8")

    md = [
        f"# FR Comparison: `{run_a}` vs `{run_b}`",
        "",
        f"| Metric | `{run_a}` | `{run_b}` | Delta (`{run_b} - {run_a}`) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for _k, info in deltas.items():
        dval = info["delta"]
        dstr = f"{dval:+}" if isinstance(dval, (int, float)) else "—"
        md.append(f"| {info['label']} | {info['a']} | {info['b']} | **{dstr}** |")

    md += ["", "## Disagreement Summary (Matched Tracks)", ""]
    for k, cnt in sorted(counts.items()):
        md.append(f"- **{k}**: {cnt}")
    md += [
        "",
        f"Visual side-by-side face crop audit: [disagreements.html](./disagreements.html) ({len(shown)} of {len(disagreements)} shown).",
        "",
    ]
    (out_dir / "comparison.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "disagreements.html").write_text(
        _render_disagreements_html(run_a, run_b, shown, dict(counts)), encoding="utf-8"
    )
    print(f"[compare] Saved comparison report & visual audit to {out_dir}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic FR benchmark & comparison tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Collect FR benchmark data on a preset")
    p_run.add_argument("--name", required=True, help="Run name (e.g., rafhan-01)")
    p_run.add_argument("--preset", default="friends_cast", help="Preset ID from stream_presets.json")
    p_run.add_argument("--threshold", type=float, default=None, help="Override match threshold")
    p_run.add_argument("--expected-cast", default="", help="Comma-separated expected person names")
    p_run.add_argument("--max-frames", type=int, default=0, help="Limit frames per video (0 = full video)")

    p_cmp = sub.add_parser("compare", help="Compare two saved benchmark runs")
    p_cmp.add_argument("run_a", help="Baseline run name (e.g., rafhan-01)")
    p_cmp.add_argument("run_b", help="Candidate run name (e.g., rafhan-01-enhanced-01)")

    args = parser.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    return cmd_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
