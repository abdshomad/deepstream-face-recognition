"""Tests for Person Detection & Model Comparison Demo (tracker, cache, engine, compare)."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from web.compare import (  # noqa: E402
    CompareManager,
    compute_comparison,
    compute_iou_matrix,
    compute_pair_pose_agreement,
    compute_tracker_stats,
)
from web.engine import (  # noqa: E402
    PersonDetectionEngine,
    map_crop_keypoints_to_frame,
    render_pose_canvas,
)
from web.stream import (  # noqa: E402
    DetectionResultCache,
    LiveStreamManager,
    MultiStreamManager,
)
from web.tracker import PersonTracker  # noqa: E402


def test_person_tracker_on_and_off_preserves_keypoints():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    kps = [[[110.0, 120.0, 0.9]] * 17, [[310.0, 130.0, 0.85]] * 17]
    boxes = [[100.0, 50.0, 200.0, 300.0, 0.92], [300.0, 60.0, 390.0, 310.0, 0.88]]

    # Tracker OFF
    trk_off = PersonTracker(tracker_type="bytetrack", enabled=False)
    out_b, out_k = trk_off.update(boxes, kps, frame)
    assert len(out_b) == 2 and all(b[5] is None for b in out_b)
    assert len(out_k) == 2 and out_k[0][0][0] == 110.0

    # Tracker ON (ByteTrack + BoT-SORT)
    for ttype in ("bytetrack", "botsort"):
        trk = PersonTracker(tracker_type=ttype, enabled=True)
        out_b1, out_k1 = trk.update(boxes, kps, frame)
        assert len(out_b1) == 2 and all(b[5] is not None for b in out_b1)
        assert len(out_k1) == 2 and out_k1[1][0][0] == 310.0
        # Shift slightly next frame -> keeps IDs
        shifted = [[b[0] + 4, b[1], b[2] + 4, b[3], b[4]] for b in boxes]
        out_b2, _ = trk.update(shifted, kps, frame)
        assert [b[5] for b in out_b1] == [b[5] for b in out_b2]


def test_detection_result_cache_fingerprint_and_roundtrip():
    fps = {
        DetectionResultCache.make_model_fingerprint("yolo26n", True, True, "bytetrack", 0.35, "TensorRT FP16"),
        DetectionResultCache.make_model_fingerprint("yolo26s", True, True, "bytetrack", 0.35, "TensorRT FP16"),
        DetectionResultCache.make_model_fingerprint("yolo26n", False, True, "bytetrack", 0.35, "TensorRT FP16"),
        DetectionResultCache.make_model_fingerprint("yolo26n", True, False, "bytetrack", 0.35, "TensorRT FP16"),
        DetectionResultCache.make_model_fingerprint("yolo26n", True, True, "botsort", 0.35, "TensorRT FP16"),
        DetectionResultCache.make_model_fingerprint("yolo26n", True, True, "bytetrack", 0.45, "TensorRT FP16"),
        DetectionResultCache.make_model_fingerprint("yolo26n", True, True, "bytetrack", 0.35, "ORT CUDA"),
    }
    assert len(fps) == 7

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ["DET_CACHE_ENABLED"] = "true"
        cache = DetectionResultCache(root)
        fp = DetectionResultCache.make_model_fingerprint("yolo26n", True, True, "bytetrack", 0.35, "TensorRT FP16")
        frames = {
            0: {
                "frame_idx": 0,
                "det_ms": 2.1,
                "pose_ms": 0.0,
                "inference_ms": 2.1,
                "boxes": [[10.0, 20.0, 110.0, 220.0, 0.91, 1]],
                "keypoints": [[[50.0, 60.0, 0.95]] * 17],
            }
        }
        assert cache.save("test_vid", fp, frames, meta={"fps": 25.0})
        loaded = cache.load("test_vid", fp)
        assert loaded is not None and loaded["frames"][0]["boxes"][0][5] == 1
        assert cache.load("test_vid", fp + "_other") is None


def test_hungarian_compare_metrics_pose_oks_and_tracker_stability():
    kp_a = [[50.0 + k, 60.0 + k, 0.9] for k in range(17)]
    kp_b = [[51.0 + k, 60.0 + k, 0.9] for k in range(17)]

    frames_a = {
        0: {
            "frame_idx": 0, "det_ms": 2.0, "pose_ms": 0.0, "inference_ms": 2.0,
            "boxes": [[10, 10, 110, 210, 0.90, 1], [200, 10, 260, 150, 0.70, 2]],
            "keypoints": [kp_a, kp_a],
        },
        1: {
            "frame_idx": 1, "det_ms": 3.0, "pose_ms": 0.0, "inference_ms": 3.0,
            "boxes": [[12, 10, 112, 210, 0.88, 1]],
            "keypoints": [kp_a],
        },
        2: {
            "frame_idx": 2, "det_ms": 2.5, "pose_ms": 0.0, "inference_ms": 2.5,
            # Track 1 vanished at frame 2 and track 99 spawned at same location -> switch=1
            "boxes": [[13, 10, 113, 210, 0.87, 99]],
            "keypoints": [kp_a],
        },
    }
    frames_b = {
        0: {
            "frame_idx": 0, "det_ms": 5.0, "pose_ms": 2.0, "inference_ms": 7.0,
            "boxes": [[12, 12, 112, 212, 0.95, 10], [400, 20, 480, 180, 0.80, 11]],
            "keypoints": [kp_b, kp_b],
        },
        1: {
            "frame_idx": 1, "det_ms": 6.0, "pose_ms": 2.0, "inference_ms": 8.0,
            "boxes": [[13, 11, 113, 211, 0.91, 10]],
            "keypoints": [kp_b],
        },
        2: {
            "frame_idx": 2, "det_ms": 5.5, "pose_ms": 2.0, "inference_ms": 7.5,
            "boxes": [[14, 11, 114, 211, 0.90, 10]],
            "keypoints": [kp_b],
        },
    }

    comp = compute_comparison(frames_a, frames_b, iou_thresh=0.50, pose_enabled=True, tracker_enabled=True)
    agg = comp["aggregate"]
    assert agg["total_matched"] == 3
    assert agg["total_a_only"] == 1
    assert agg["total_b_only"] == 1
    assert agg["agreement_rate_pct"] == 60.0  # 3 / (3+1+1)
    assert agg["mean_iou"] > 0.90
    assert abs(agg["mean_conf_delta"] - ((0.05 + 0.03 + 0.03) / 3.0)) < 1e-3
    assert agg["perf_a"]["mean_inference_ms"] == 2.5
    assert agg["perf_b"]["mean_pose_ms"] == 2.0
    assert agg["tracker_a"]["track_switches"] == 1
    assert agg["tracker_b"]["track_switches"] == 0
    assert agg["pose_agreement"]["matched_pose_pairs"] == 3
    assert agg["pose_agreement"]["mean_oks"] > 0.98

    # Check export serialization format
    mgr = CompareManager.__new__(CompareManager)
    mgr.lock = __import__("threading").RLock()
    mgr._active_run = {
        "created_at": "2026-01-01T00:00:00Z",
        "video": {"name": "clip.mp4", "path": "clip.mp4", "fps": 25.0, "total_frames": 3},
        "hardware": {"profile": "server", "gpu_name": "L40", "backend_a": "TensorRT FP16", "backend_b": "TensorRT FP16"},
        "config": {"model_a": "yolo26n", "model_b": "rf-detr-base", "pose_enabled": True, "tracker_enabled": True, "conf_threshold": 0.35},
        **comp,
    }
    j = json.loads(mgr.export_json())
    assert j["aggregate"]["agreement_rate_pct"] == 60.0
    csv_rows = list(csv.reader(io.StringIO(mgr.export_csv())))
    assert len(csv_rows) == 7  # 3 comment rows + header + 3 frame rows


def test_engine_profiles_rfdetr_person_filter_and_crop_kp_mapping():
    old_prof = os.environ.get("PROFILE")
    try:
        os.environ["PROFILE"] = "edge"
        with tempfile.TemporaryDirectory() as tmp:
            eng = PersonDetectionEngine(Path(tmp))
            assert eng.allowed_models == ["yolo26n", "yolo26s", "rf-detr-nano", "rf-detr-small"]
        os.environ["PROFILE"] = "server"
        with tempfile.TemporaryDirectory() as tmp:
            eng = PersonDetectionEngine(Path(tmp))
            assert eng.allowed_models == ["yolo26n", "yolo26s", "yolo26m", "rf-detr-base"]
    finally:
        if old_prof is None:
            os.environ.pop("PROFILE", None)
        else:
            os.environ["PROFILE"] = old_prof

    # RF-DETR 1-indexed COCO class filtering: index 1 is person, index 3 is car
    pred_boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.2, 0.2, 0.1, 0.1]], dtype=np.float32)
    pred_logits = np.full((2, 91), -10.0, dtype=np.float32)
    pred_logits[0, 1] = 3.0   # person ~0.95
    pred_logits[1, 3] = 4.0   # car -> must be filtered out!
    boxes = PersonDetectionEngine._decode_rfdetr_person(pred_boxes, pred_logits, 1000, 500, conf_thresh=0.35)
    assert len(boxes) == 1 and abs(boxes[0][0] - 400.0) < 1.0 and abs(boxes[0][3] - 350.0) < 1.0

    # Two-stage crop -> frame keypoint mapping
    crop_kps = np.array([[100.0, 200.0, 0.9]] * 17, dtype=np.float32)
    mapped = map_crop_keypoints_to_frame(crop_kps, (50, 40, 250, 440), scale=2.0, pad=(20.0, 40.0), frame_w=960, frame_h=540)
    assert abs(mapped[0][0] - 90.0) < 1e-3 and abs(mapped[0][1] - 120.0) < 1e-3


def test_render_pose_canvas_with_and_without_keypoints():
    box = [100.0, 50.0, 220.0, 350.0]
    kps = [
        [160.0, 80.0, 0.9],   # 0 nose
        [152.0, 72.0, 0.9],   # 1 l-eye
        [168.0, 72.0, 0.9],   # 2 r-eye
        [145.0, 76.0, 0.8],   # 3 l-ear
        [175.0, 76.0, 0.8],   # 4 r-ear
        [135.0, 125.0, 0.9],  # 5 l-shoulder
        [185.0, 125.0, 0.9],  # 6 r-shoulder
        [120.0, 175.0, 0.85], # 7 l-elbow
        [200.0, 175.0, 0.85], # 8 r-elbow
        [115.0, 220.0, 0.8],  # 9 l-wrist
        [205.0, 220.0, 0.8],  # 10 r-wrist
        [142.0, 210.0, 0.9],  # 11 l-hip
        [178.0, 210.0, 0.9],  # 12 r-hip
        [140.0, 275.0, 0.85], # 13 l-knee
        [180.0, 275.0, 0.85], # 14 r-knee
        [138.0, 335.0, 0.8],  # 15 l-ankle
        [182.0, 335.0, 0.8],  # 16 r-ankle
    ]
    canvas_pose = render_pose_canvas(box, kps, canvas_size=(160, 220), kp_conf_thresh=0.25)
    assert canvas_pose.shape == (220, 160, 3)
    assert canvas_pose.dtype == np.uint8
    # Skeleton lines/joints should add brighter pixels beyond the dark #0F172A background
    assert int(canvas_pose.max()) > 100

    canvas_empty = render_pose_canvas(box, None, canvas_size=(160, 220), kp_conf_thresh=0.25)
    assert canvas_empty.shape == (220, 160, 3)
    assert canvas_empty.dtype == np.uint8
    assert not np.array_equal(canvas_pose, canvas_empty)


def test_per_track_snapshot_emission_and_inplace_upgrade():
    import threading
    import time

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        eng = PersonDetectionEngine(root)
        det_cache = DetectionResultCache(root)
        multi = MultiStreamManager(eng, det_cache)
        slot = multi.slots[0]
        slot.captures_dir = root / "captures"
        slot.captures_dir.mkdir(parents=True, exist_ok=True)
        slot.stop_event.clear()
        io_thread = threading.Thread(target=slot._io_worker, daemon=True)
        io_thread.start()

        try:
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            frame[40:280, 120:220] = (90, 140, 200)
            kps_low = [[170.0, 70.0 + i * 10.0, 0.85] if i < 6 else [0.0, 0.0, 0.0] for i in range(17)]

            slot._consider_snapshots(
                frame=frame,
                boxes=[[120.0, 40.0, 220.0, 280.0, 0.52, 7]],
                kps=[kps_low],
                cam_title="CAM 1",
                model_name="yolo26n",
                backend="ORT",
                det_ms=3.1,
                pose_ms=1.4,
                run_id=1,
                epoch=0,
            )

            deadline = time.time() + 3.0
            while time.time() < deadline and len(slot.tracked_persons) < 1:
                time.sleep(0.05)

            assert len(slot.tracked_persons) == 1
            first = slot.tracked_persons[0]
            assert first["track_id"] == 7
            assert first["rev"] == 1
            assert first["vis_keypoints"] == 6
            assert "?v=1" in first["crop_url"]
            rec_id = first["id"]
            assert (slot.captures_dir / f"crop_{rec_id}.jpg").exists()
            assert (slot.captures_dir / f"pose_{rec_id}.jpg").exists()
            assert (slot.captures_dir / f"pano_{rec_id}.jpg").exists()

            # Wait past 0.50s cooldown and push a richer detection for the same Track ID 7
            time.sleep(0.55)
            kps_rich = [[170.0, 65.0 + i * 11.0, 0.92] if i < 14 else [0.0, 0.0, 0.0] for i in range(17)]
            slot._consider_snapshots(
                frame=frame,
                boxes=[[120.0, 40.0, 220.0, 280.0, 0.88, 7]],
                kps=[kps_rich],
                cam_title="CAM 1",
                model_name="yolo26n",
                backend="ORT",
                det_ms=3.0,
                pose_ms=1.5,
                run_id=1,
                epoch=0,
            )

            deadline = time.time() + 3.0
            while time.time() < deadline and slot.tracked_persons[0]["rev"] < 2:
                time.sleep(0.05)

            assert len(slot.tracked_persons) == 1
            upgraded = slot.tracked_persons[0]
            assert upgraded["id"] == rec_id
            assert upgraded["track_id"] == 7
            assert upgraded["rev"] == 2
            assert upgraded["vis_keypoints"] == 14
            assert "?v=2" in upgraded["crop_url"]
            assert "?v=2" in upgraded["pose_url"]

            status = multi.get_all_status()
            assert status["total_persons_today"] == 1
            assert len(status["tracked_persons"]) == 1
            assert len(status["recent_captures"]) == 1
        finally:
            slot.stop_event.set()
            io_thread.join(timeout=2.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
