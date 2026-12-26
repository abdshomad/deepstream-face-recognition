"""Tests for 2-Stage PPE Violation Detection, Consensus Pooling, TRT Parity, and Per-Track Snapshots."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from web.engine import PersonDetectionEngine  # noqa: E402
from web.ppe import (  # noqa: E402
    PPE_KEYS,
    PPEClassifierEngine,
    PPEConfig,
    PPEStreamEvaluator,
    compute_verdict,
    draw_ppe_hud_overlay,
    extract_region_crops,
    overall_status_for,
    preprocess_video_ppe,
    recompute_track_summary_for_rules,
)
from web.stream import DetectionResultCache, MultiStreamManager, _upsert_deque  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sample_keypoints(offset_x: float = 0.0) -> np.ndarray:
    return np.array(
        [
            [200.0 + offset_x, 80.0, 0.95],   # 0 nose
            [190.0 + offset_x, 72.0, 0.95],   # 1 l_eye
            [210.0 + offset_x, 72.0, 0.95],   # 2 r_eye
            [180.0 + offset_x, 78.0, 0.90],   # 3 l_ear
            [220.0 + offset_x, 78.0, 0.90],   # 4 r_ear
            [165.0 + offset_x, 140.0, 0.95],  # 5 l_sh
            [235.0 + offset_x, 140.0, 0.95],  # 6 r_sh
            [150.0 + offset_x, 200.0, 0.90],  # 7 l_elbow
            [250.0 + offset_x, 200.0, 0.90],  # 8 r_elbow
            [140.0 + offset_x, 250.0, 0.90],  # 9 l_wrist
            [260.0 + offset_x, 250.0, 0.90],  # 10 r_wrist
            [175.0 + offset_x, 260.0, 0.90],  # 11 l_hip
            [225.0 + offset_x, 260.0, 0.90],  # 12 r_hip
            [172.0 + offset_x, 340.0, 0.88],  # 13 l_knee
            [228.0 + offset_x, 340.0, 0.88],  # 14 r_knee
            [170.0 + offset_x, 420.0, 0.85],  # 15 l_ankle
            [230.0 + offset_x, 420.0, 0.85],  # 16 r_ankle
        ],
        dtype=np.float32,
    )


def test_extract_region_crops_with_without_kpts_and_ankle_cutoff():
    frame = np.full((540, 640, 3), 120, dtype=np.uint8)
    kps = _sample_keypoints()
    crops = extract_region_crops(frame, (130.0, 40.0, 270.0, 470.0), kps)
    for k in ("helmet", "mask", "vest", "harness"):
        assert crops[k] is not None and crops[k].shape[0] >= 20 and crops[k].shape[1] >= 20
    assert isinstance(crops["gloves"], list) and len(crops["gloves"]) == 2
    assert isinstance(crops["boots"], list) and len(crops["boots"]) == 2

    # When py2 touches frame bottom edge (fh - 2 = 538), boots must stay excluded (None)
    crops_floor = extract_region_crops(frame, (130.0, 40.0, 270.0, 539.0), kps)
    assert crops_floor["boots"] is None

    # Fallback geometry without keypoints still produces head/face/torso crops
    crops_geom = extract_region_crops(frame, (130.0, 40.0, 270.0, 470.0), None)
    assert crops_geom["helmet"] is not None
    assert crops_geom["mask"] is not None
    assert crops_geom["vest"] is not None
    assert crops_geom["harness"] is not None
    assert crops_geom["gloves"] is None
    assert crops_geom["boots"] is None


def test_compute_verdict_pooling_ratio_mask_improper_and_repoll():
    # Pooling before pool_size=19
    dq = deque([("no_helmet", 0.95)] * 18, maxlen=19)
    v, s = compute_verdict(dq, "helmet", pool_size=19, violation_ratio=0.60, confirmed=False, repoll_window=5)
    assert v == "pooling" and s == 0.0

    # At 19 samples: 12 bad (0.95), 7 good (0.90) -> weighted ratio > 0.60 -> violation
    dq.extend([("no_helmet", 0.95)] * 12)
    dq_full = deque([("no_helmet", 0.95)] * 12 + [("helmet", 0.90)] * 7, maxlen=19)
    v, s = compute_verdict(dq_full, "helmet", pool_size=19, violation_ratio=0.60, confirmed=False, repoll_window=5)
    assert v == "violation" and s >= 0.60

    # Mask improper vs no_mask disambiguation
    dq_impr = deque([("improper", 0.90)] * 10 + [("no_mask", 0.85)] * 4 + [("mask", 0.85)] * 5, maxlen=19)
    v_m, _ = compute_verdict(dq_impr, "mask", pool_size=19, violation_ratio=0.60, confirmed=False, repoll_window=5)
    assert v_m == "improper"

    # Re-poll window=5 flips confirmed violation back to compliant once recent 5 samples pass
    for _ in range(5):
        dq_full.append(("helmet", 0.95))
    v_flip, _ = compute_verdict(dq_full, "helmet", pool_size=19, violation_ratio=0.60, confirmed=True, repoll_window=5)
    assert v_flip == "compliant"

    assert overall_status_for({"helmet": "compliant", "mask": "improper"}, ("helmet", "mask")) == "improper"
    assert overall_status_for({"helmet": "violation", "mask": "improper"}, ("helmet", "mask")) == "violation"
    assert overall_status_for({"helmet": "pooling", "mask": "na"}, ("helmet", "mask")) == "pooling"


def test_ppe_classifier_engine_trt_parity_vs_pytorch():
    from ultralytics import YOLO

    ppe_engine = PPEClassifierEngine(PROJECT_ROOT)
    assert ppe_engine.is_ready(), "PPE classifiers not ready"
    assert ppe_engine.active_backend == "TensorRT FP16", f"Expected TensorRT FP16, got {ppe_engine.active_backend}"

    # Build real crops from Friends.mp4 frame 0 if available, plus synthetic crop
    test_crops = [np.full((128, 96, 3), 128, dtype=np.uint8)]
    vid = PROJECT_ROOT / "samples" / "videos" / "Friends.mp4"
    if vid.exists():
        cap = cv2.VideoCapture(str(vid))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            fh, fw = frame.shape[:2]
            test_crops.append(frame[0 : fh // 2, fw // 4 : (3 * fw) // 4].copy())

    for k in PPE_KEYS:
        pt_path = ppe_engine._find_pt_path(k)
        assert pt_path is not None, f"Missing .pt for {k}"
        pt_model = YOLO(str(pt_path))
        pt_preds = pt_model.predict(test_crops, imgsz=224, verbose=False)
        trt_preds, elapsed_ms, be = ppe_engine.classify_batch(k, test_crops)
        assert be == "TensorRT FP16", f"Expected TensorRT FP16 for {k}, got {be}"
        assert len(trt_preds) == len(pt_preds)
        for pt_pr, (trt_lbl, trt_conf) in zip(pt_preds, trt_preds):
            pt_lbl = str(pt_model.names[int(pt_pr.probs.top1)]).strip().lower()
            pt_conf = float(pt_pr.probs.top1conf)
            assert trt_lbl == pt_lbl, f"{k} label mismatch: TRT={trt_lbl} vs PT={pt_lbl}"
            assert abs(trt_conf - pt_conf) < 0.05, f"{k} conf divergence: TRT={trt_conf} vs PT={pt_conf}"


class _StubPpeEngine:
    active_backend = "Stub TRT FP16"

    def available_keys(self):
        return PPE_KEYS

    def classify_batch(self, ppe_key, crops):
        if ppe_key == "helmet":
            return [("no_helmet", 0.94) for _ in crops], 0.5, self.active_backend
        if ppe_key == "mask":
            return [("improper", 0.88) for _ in crops], 0.5, self.active_backend
        return [(ppe_key, 0.92) for _ in crops], 0.5, self.active_backend


def test_ppe_stream_evaluator_inplace_upgrade_and_jsonl_dedup():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        det_eng = PersonDetectionEngine(root)
        det_cache = DetectionResultCache(root)
        stub_ppe = _StubPpeEngine()
        multi = MultiStreamManager(det_eng, det_cache, ppe_engine=stub_ppe)
        slot = multi.slots[0]
        slot.ppe_config = PPEConfig(pool_size=4, poll_interval=2, repoll_window=3, violation_ratio=0.60, cooldown_sec=30.0)
        slot._ppe_eval = PPEStreamEvaluator(stub_ppe, root, config=slot.ppe_config)
        slot.stop_event.clear()
        io_thread = threading.Thread(target=slot._io_worker, daemon=True)
        io_thread.start()

        try:
            frame = np.full((540, 640, 3), 110, dtype=np.uint8)
            frame[40:470, 130:270] = (90, 140, 200)
            kps = _sample_keypoints().tolist()
            boxes = [[130.0, 40.0, 270.0, 470.0, 0.91, 7]]

            # Frames 0..2: still pooling (pool_size=4)
            for fidx in range(3):
                res = slot._ppe_eval.evaluate_frame(frame, boxes, [kps], fidx, fidx * 0.04, "CAM 1", 0)
                slot._consider_snapshots(
                    frame, boxes, [kps], "CAM 1", "yolo26n", "TRT", 3.5, 1.2, 1, 0,
                    ppe_tracks=res["tracks"], ppe_ms=res["ppe_ms"], ppe_backend="Stub",
                )
            time.sleep(0.2)
            assert len(slot.tracked_persons) == 1
            assert slot.tracked_persons[0]["overall_status"] == "pooling"
            assert slot.tracked_persons[0]["is_violation"] is False

            # Frames 3..6: 4th sample triggers confirmed helmet violation + mask improper; cooldown blocks 2nd JSONL event
            for fidx in range(3, 7):
                res = slot._ppe_eval.evaluate_frame(frame, boxes, [kps], fidx, fidx * 0.04, "CAM 1", 0)
                slot._consider_snapshots(
                    frame, boxes, [kps], "CAM 1", "yolo26n", "TRT", 3.5, 1.2, 1, 0,
                    ppe_tracks=res["tracks"], ppe_ms=res["ppe_ms"], ppe_backend="Stub",
                )

            deadline = time.time() + 3.0
            while time.time() < deadline and not slot.tracked_persons[0]["is_violation"]:
                time.sleep(0.05)

            assert len(slot.tracked_persons) == 1, "Must update Track ID #7 in-place, never duplicate"
            card = slot.tracked_persons[0]
            assert card["track_id"] == 7
            assert card["rev"] >= 2
            assert card["overall_status"] == "violation"
            assert card["is_violation"] is True
            assert "helmet" in card["violated_keys"] and "mask" in card["violated_keys"]
            assert card["ppe_status"]["mask"] == "improper"
            assert card["primary_violation_crop_url"].startswith("/outputs/")
            part_helmet = slot.captures_dir / f"part_{card['id']}_helmet.jpg"
            assert part_helmet.exists()

            status = multi.get_all_status()
            assert status["total_violations_today"] == 1
            assert status["total_persons_today"] == 1

            events_file = root / "outputs" / "ppe_violations.jsonl"
            lines = [ln for ln in events_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == 1, f"Expected 1 deduplicated event due to cooldown, got {len(lines)}"
            ev = json.loads(lines[0])
            assert ev["track_id"] == 7 and "helmet" in ev["violated_ppe"]
        finally:
            slot.stop_event.set()
            io_thread.join(timeout=2.0)


def test_recompute_rules_and_preprocess_roundtrip():
    # 1. Zero-GPU rule toggling over stored 6-item pre-processed state
    stored = {
        "ppe_status": {
            "helmet": "violation",
            "mask": "compliant",
            "vest": "compliant",
            "gloves": "na",
            "boots": "na",
            "harness": "violation",
        },
        "ppe_scores": {
            "helmet": 0.95,
            "mask": 0.92,
            "vest": 0.90,
            "gloves": 0.0,
            "boots": 0.0,
            "harness": 0.85,
        },
        "ppe_raw": {"helmet": {"label": "no_helmet", "conf": 0.95}},
        "sample_counts": {k: 19 for k in PPE_KEYS},
        "pool_size": 19,
    }
    full = recompute_track_summary_for_rules(stored, PPE_KEYS, track_id=3)
    assert full["is_violation"] is True
    assert full["violated_keys"] == ["helmet", "harness"]
    assert full["primary_violation_key"] == "helmet"

    # Toggle off helmet & harness -> becomes compliant at 0 GPU cost
    filtered = recompute_track_summary_for_rules(stored, ["mask", "vest"], track_id=3)
    assert filtered["is_violation"] is False
    assert filtered["overall_status"] == "compliant"
    assert filtered["ppe_status"]["helmet"] == "disabled"
    assert filtered["violated_keys"] == []

    # 2. Offline preprocess_video_ppe + on-the-fly part_*.jpg extraction in _io_worker (no last_crops in cache)
    class _MockDetEngine:
        def __init__(self, root: Path):
            self.root = root
            self.profile = "server"
            self.allowed_models = ["yolo26n"]
            self.default_model = "yolo26n"
            self.active_backend = "TensorRT FP16"
            self.gpu_name = "Test"

        def backend_for_model(self, model_name: str, pose: bool = True) -> str:
            return "TensorRT FP16"

        def infer(self, frame, model_name="yolo26n", pose=True, conf_thresh=0.35):
            return {
                "boxes": [[130.0, 40.0, 270.0, 470.0, 0.92]],
                "keypoints": [_sample_keypoints().tolist()],
                "det_ms": 2.0,
                "pose_ms": 1.0,
                "inference_ms": 3.0,
                "backend": "TensorRT FP16",
            }

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        vid = root / "sample.mp4"
        writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 540))
        frame = np.full((540, 640, 3), 115, dtype=np.uint8)
        frame[40:470, 130:270] = (90, 150, 210)
        for _ in range(8):
            writer.write(frame)
        writer.release()

        det_eng = _MockDetEngine(root)
        det_cache = DetectionResultCache(root)
        stub_ppe = _StubPpeEngine()
        cfg = PPEConfig(pool_size=3, poll_interval=2, repoll_window=2, violation_ratio=0.60, cooldown_sec=30.0)
        summary = preprocess_video_ppe(
            video_path=vid,
            video_key="test_clip",
            engine=det_eng,
            ppe_engine=stub_ppe,
            det_cache=det_cache,
            model_name="yolo26n",
            config=cfg,
        )
        assert summary["saved"] is True and summary["frames"] == 8
        assert summary["violated_tracks"] == 1

        fp = det_cache.make_model_fingerprint("yolo26n", True, True, "bytetrack", 0.35, "TensorRT FP16")
        loaded = det_cache.load("test_clip", fp)
        assert loaded is not None and loaded["meta"]["ppe_preprocessed"] is True
        # Offline preprocessing must NOT write live JSONL events
        assert not (root / "outputs" / "ppe_violations.jsonl").exists()

        # Simulate 0-GPU playback emission using recompute_track_summary_for_rules (no last_crops)
        rec_last = loaded["frames"][7]
        tid_s, tdata = next(iter(rec_last["ppe_tracks"].items()))
        recomp = recompute_track_summary_for_rules(tdata, PPE_KEYS, track_id=int(tid_s))
        assert recomp["is_violation"] is True and "last_crops" not in recomp

        multi = MultiStreamManager(det_eng, det_cache, ppe_engine=stub_ppe)
        slot = multi.slots[0]
        slot.stop_event.clear()
        io_thread = threading.Thread(target=slot._io_worker, daemon=True)
        io_thread.start()
        try:
            slot._consider_snapshots(
                frame, rec_last["boxes"], rec_last["keypoints"], "CAM 1", "yolo26n", "TRT",
                2.0, 1.0, 1, 0, ppe_tracks={int(tid_s): recomp}, ppe_ms=0.5, ppe_backend="Stub",
            )
            deadline = time.time() + 3.0
            while time.time() < deadline and len(slot.tracked_persons) < 1:
                time.sleep(0.05)
            assert len(slot.tracked_persons) == 1
            card = slot.tracked_persons[0]
            assert card["primary_violation_key"] == "helmet"
            assert card["ppe_crop_urls"].get("helmet")
            assert (slot.captures_dir / f"part_{card['id']}_helmet.jpg").exists()
        finally:
            slot.stop_event.set()
            io_thread.join(timeout=2.0)


def test_draw_ppe_hud_overlay_text_and_icons_and_bump_top():
    base = np.full((540, 960, 3), 80, dtype=np.uint8)
    boxes = [[200.0, 160.0, 360.0, 480.0, 0.92, 11]]
    tmap_pooling = {
        11: {
            "track_id": 11,
            "overall_status": "pooling",
            "ppe_status": {k: "pooling" for k in PPE_KEYS},
            "sample_counts": {k: 12 for k in PPE_KEYS},
            "pool_size": 19,
            "dwell_sec": 3.4,
        }
    }
    img_text_pool = draw_ppe_hud_overlay(base.copy(), boxes, tmap_pooling, hud_style="text")
    assert not np.array_equal(img_text_pool, base)

    tmap_viol = {
        11: {
            "track_id": 11,
            "overall_status": "violation",
            "ppe_status": {
                "helmet": "violation",
                "vest": "compliant",
                "mask": "improper",
                "gloves": "violation",
                "boots": "na",
                "harness": "compliant",
            },
            "sample_counts": {k: 19 for k in PPE_KEYS},
            "pool_size": 19,
            "dwell_sec": 12.0,
        }
    }
    img_text_viol = draw_ppe_hud_overlay(base.copy(), boxes, tmap_viol, hud_style="text")
    img_icons_viol = draw_ppe_hud_overlay(base.copy(), boxes, tmap_viol, hud_style="icons")
    assert not np.array_equal(img_text_viol, base)
    assert not np.array_equal(img_icons_viol, base)
    assert not np.array_equal(img_text_viol, img_icons_viol)

    # Also test compact 360p sizing
    small = np.full((360, 640, 3), 80, dtype=np.uint8)
    small_hud = draw_ppe_hud_overlay(small.copy(), [[150.0, 120.0, 260.0, 340.0, 0.9, 5]], tmap_viol, hud_style="text")
    assert not np.array_equal(small_hud, small)

    # Verify _upsert_deque bump_top moves upgraded Track ID to index 0 without duplicates
    dq = deque([{"id": "a", "rev": 1}, {"id": "b", "rev": 1}, {"id": "c", "rev": 1}])
    _upsert_deque(dq, {"id": "c", "rev": 2}, bump_top=True)
    assert [x["id"] for x in dq] == ["c", "a", "b"]
    assert dq[0]["rev"] == 2
    _upsert_deque(dq, {"id": "b", "rev": 2}, bump_top=False)
    assert [x["id"] for x in dq] == ["c", "a", "b"]
    assert dq[2]["rev"] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
