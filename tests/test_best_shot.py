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
    cfg = BestShotConfig(top_k=5)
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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
