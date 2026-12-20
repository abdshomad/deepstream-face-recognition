"""Tests for web/best_shot.py. Run: python -m pytest tests/ (or python tests/test_best_shot.py)."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from web.best_shot import W_SHARP, BestShotConfig, BestShotSelector, Shot, base_quality, sharpness  # noqa: E402

RNG = np.random.default_rng(0)
PERSON = RNG.normal(size=512).astype(np.float32)
PERSON /= np.linalg.norm(PERSON)
CROP = RNG.random((3, 112, 112)).astype(np.float32) * 2 - 1


def _embed(calls):
    def fn(crops):
        calls.append(len(crops))
        v = PERSON + RNG.normal(scale=0.02, size=(len(crops), 512)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    return fn


def _match(feat):
    sim = float(feat @ PERSON)
    return ("Alice" if sim >= 0.4 else "Unknown"), sim


def _align(frame, lms):
    return CROP


def _face(tid, eye_px, yaw=0.0, det=0.9):
    lms = np.array([[0, 0], [eye_px, 0], [0, 0], [0, 0], [0, 0]], np.float32)
    return (tid, np.zeros(4), det, lms, (yaw, 0.0, 0.0))


def test_200_frames_recognized_from_top_k_only():
    sel, calls = BestShotSelector(BestShotConfig(top_k=3)), []
    for i in range(200):  # face grows as the person walks toward the camera
        _, finals = sel.step(i * 0.05, None, [_face(7, 8 + i * 0.2)], _align, _embed(calls), _match)
        assert not finals
    win = sel.windows[7]
    assert win.name == "Alice" and len(win.shots) == 3
    assert sum(calls) < 20, calls  # a handful of crops, not 200


def test_one_event_per_appearance_and_window_roll():
    sel, calls = BestShotSelector(BestShotConfig(top_k=3)), []
    embed = _embed(calls)
    sel.step(0.0, None, [_face(7, 40)], _align, embed, _match)
    _, finals = sel.step(10.0, None, [_face(7, 40)], _align, embed, _match)
    (win, reason), = finals
    assert reason == "window" and sel.should_emit(win, 10.0)
    sel.mark_emitted(win, 10.0)
    sel.close(win, reason, 10.0)
    sel.step(10.5, None, [_face(7, 40)], _align, embed, _match)
    assert win.name == "Alice" and not sel.should_emit(win, 11.0)  # same person: no repeat
    assert sel.should_emit(win, 10.0 + sel.cfg.presence_interval_sec)
    _, finals = sel.step(13.0, None, [], _align, embed, _match)
    assert finals[0][1] == "lost"
    sel.close(finals[0][0], "lost", 13.0)
    assert 7 not in sel.windows


def test_revived_track_id_is_not_reported_twice():
    sel, calls = BestShotSelector(BestShotConfig(top_k=3)), []
    embed = _embed(calls)
    sel.step(0.0, None, [_face(5, 40)], _align, embed, _match)
    _, finals = sel.step(2.0, None, [], _align, embed, _match)  # unseen > track_lost_sec
    (win, reason), = finals
    assert sel.should_emit(win, 2.0)
    sel.mark_emitted(win, 2.0)
    sel.close(win, reason, 2.0)
    sel.step(2.2, None, [_face(5, 40)], _align, embed, _match)  # tracker revives id 5
    _, finals = sel.step(4.0, None, [], _align, embed, _match)
    assert not sel.should_emit(finals[0][0], 4.0)
    sel.close(finals[0][0], "lost", 4.0)
    sel.flush(5.0, embed, _match)
    sel.step(5.1, None, [_face(5, 40)], _align, embed, _match)  # after a reset, id 5 is a new person
    assert sel.windows[5].emitted_name is None


def test_unusable_faces_are_never_aligned_or_reported():
    sel, aligned = BestShotSelector(), []
    for i in range(50):
        sel.step(i * 0.05, None, [_face(9, 30, yaw=60)], lambda f, l: aligned.append(1) or CROP,
                 _embed([]), _match)
    assert not aligned and not sel.windows[9].evaluated
    assert not sel.should_emit(sel.windows[9], 5.0)


def test_invalidate_rematches_without_reembedding():
    sel, calls = BestShotSelector(), []
    embed = _embed(calls)
    sel.step(0.0, None, [_face(10, 40)], _align, embed, _match)
    n = sum(calls)
    sel.invalidate()
    sel.step(0.05, None, [], _align, embed, _match)
    assert sum(calls) == n and not sel.windows[10].stale


def test_fuse_drops_shot_from_another_person():
    sel = BestShotSelector()
    shots = [Shot(q, None, None, None, 0.9, (0, 0, 0), f) for q, f in ((0.9, PERSON), (0.8, PERSON), (0.85, -PERSON))]
    assert sel._fuse(shots) @ PERSON > 0.99


def test_lazy_alignment_keeps_exactly_the_eager_top_k():
    cfg = BestShotConfig(top_k=5, min_shot_gap_sec=0.0)
    rng = np.random.default_rng(1)
    for _ in range(10):
        sel, eager, cur = BestShotSelector(cfg), [], {}
        for _ in range(200):
            lms = np.array([[0, 0], [rng.uniform(5, 60), 0], [0, 0], [0, 0], [0, 0]], np.float32)
            img = cv2.GaussianBlur((rng.random((112, 112, 3)) * 255).astype(np.uint8), (0, 0), rng.uniform(0.3, 4))
            cur["a"] = (img.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
            det, yaw, pitch = rng.uniform(0.2, 1), rng.uniform(-60, 60), rng.uniform(-40, 40)
            bq = base_quality(det, yaw, pitch, lms, cfg)
            if bq > 0:
                eager.append(bq + W_SHARP * sharpness(cur["a"]))
            sel._observe(0.0, None, (1, None, det, lms, (yaw, pitch, 0.0)), lambda f, l: cur["a"])
        assert np.allclose(sorted(eager, reverse=True)[:5], [s.quality for s in sel.windows[1].shots])


def test_temporal_gap_avoids_consecutive_redundancy_and_replaces_better_nearby():
    cfg = BestShotConfig(top_k=3, min_shot_gap_sec=0.25, gap_override_margin=0.15)
    sel = BestShotSelector(cfg)
    # 5 consecutive frames at 0.04s apart -> only 1 slot consumed, replaced by best quality
    for idx, eye in enumerate((25, 22, 38, 28, 24)):
        sel._observe(idx * 0.04, None, _face(1, eye), _align)
    assert len(sel.windows[1].shots) == 1
    assert abs(sel.windows[1].shots[0].ts - 0.08) < 1e-6

    # Frame after temporal gap gets its own slot
    sel._observe(0.40, None, _face(1, 30), _align)
    assert len(sel.windows[1].shots) == 2

    # Frame another gap later gets 3rd slot
    sel._observe(0.75, None, _face(1, 32), _align)
    assert len(sel.windows[1].shots) == 3


def test_anchor_outlier_pruning_survives_two_intruder_shots():
    intruder = RNG.normal(size=512).astype(np.float32)
    intruder -= (intruder @ PERSON) * PERSON
    intruder /= np.linalg.norm(intruder)
    sel = BestShotSelector(BestShotConfig(outlier_cos=0.38))
    shots = [
        Shot(0.82, None, None, None, 0.9, (0, 0, 0), PERSON),
        Shot(0.78, None, None, None, 0.9, (0, 0, 0), PERSON),
        Shot(0.75, None, None, None, 0.9, (0, 0, 0), PERSON),
        Shot(0.88, None, None, None, 0.9, (0, 0, 0), intruder),
        Shot(0.87, None, None, None, 0.9, (0, 0, 0), intruder),
    ]
    fused = sel._fuse(shots)
    assert float(fused @ PERSON) > 0.99
    assert abs(float(fused @ intruder)) < 0.05


def test_feature_norm_weights_downweight_noisy_low_norm_crop():
    sel = BestShotSelector(BestShotConfig(outlier_cos=0.0, use_feat_norm_weight=True))
    v2 = RNG.normal(size=512).astype(np.float32)
    v2 -= (v2 @ PERSON) * PERSON
    v2 /= np.linalg.norm(v2)
    v_other = (0.7 * PERSON + 0.7 * v2)
    v_other /= np.linalg.norm(v_other)
    # High-norm clean shot vs noisy high-Laplacian low-norm shot
    shots = [
        Shot(0.70, None, None, None, 0.9, (0, 0, 0), PERSON, ts=0.0, feat_norm=26.0),
        Shot(0.85, None, None, None, 0.9, (0, 0, 0), v_other, ts=0.5, feat_norm=10.5),
    ]
    fused = sel._fuse(shots)
    assert float(fused @ PERSON) > float(fused @ v_other)


def test_multi_template_margin_and_asnorm_matching():
    from web.engine import FaceRecognitionEngine

    eng = FaceRecognitionEngine.__new__(FaceRecognitionEngine)
    eng.match_margin = 0.05
    eng.multi_template_mode = "max"
    eng.asnorm_enabled = True
    eng.asnorm_topk = 10

    rng = np.random.default_rng(42)
    vecs = []
    labels = []
    bases = []
    for i in range(12):
        b = rng.normal(size=512).astype(np.float32)
        b /= np.linalg.norm(b)
        bases.append(b)
        for _ in range(3):
            v = b + rng.normal(scale=0.05, size=512).astype(np.float32)
            v /= np.linalg.norm(v)
            vecs.append(v)
            labels.append(f"P{i}")
    eng.embeddings = np.vstack(vecs).astype(np.float32)
    eng.labels = labels
    eng._rebuild_gallery_index()
    assert eng._asnorm_ready

    # Genuine probe matches P0 with margin
    name, sim = eng._match_embedding_impl(bases[0], 0.36)
    assert name == "P0" and sim > 0.5, (name, sim)

    # Exact midpoint tie between P0 and P1 must be rejected by margin check
    tie = bases[0] + bases[1]
    tie /= np.linalg.norm(tie)
    name_tie, _ = eng._match_embedding_impl(tie, 0.36)
    assert name_tie == "Unknown", name_tie


def test_flip_tta_outputs_unit_vectors_and_norms():
    from types import SimpleNamespace
    from web.engine import FaceRecognitionEngine

    class _FakeSess:
        def get_inputs(self):
            return [SimpleNamespace(name="input", shape=["batch", 3, 112, 112])]

        def run(self, _out, feed):
            x = feed["input"]
            assert x.shape[0] == 4  # 2 crops -> 4 with horizontal flip
            # Deterministic output proportional to horizontal energy (invariant to flip)
            out = np.zeros((x.shape[0], 512), dtype=np.float32)
            out[:, 0] = 20.0
            out[:, 1] = np.mean(x, axis=(1, 2, 3)) * 5.0
            return [out]

    eng = FaceRecognitionEngine.__new__(FaceRecognitionEngine)
    eng.flip_tta = True
    feats, norms = eng._embed_aligned_with_norms(_FakeSess(), "input", [CROP, CROP * 0.5])
    assert feats.shape == (2, 512)
    assert np.allclose(np.linalg.norm(feats, axis=1), 1.0, atol=1e-5)
    assert np.all(norms > 15.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
