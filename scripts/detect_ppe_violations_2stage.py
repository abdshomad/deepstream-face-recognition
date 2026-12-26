#!/usr/bin/env python3
"""2-Stage Hybrid Video PPE Violation Detector (Person+Pose+ByteTrack + 6 Per-PPE Classifiers).

Flow:
  1. Stage 1 (every frame): Detect persons + ByteTrack IDs (fast 640px).
  2. Stage 2 (19-frame pool, configurable --pool-size): Run yolo26n-pose + crop head/face/torso/hands/feet
     and batch-classify with 6 lightweight yolo26n-cls models:
       helmet  (helmet / no_helmet)
       mask    (proper / improper / no_mask)  -- reuses best-face-mask-cls-v15 (or v14 fallback)
       vest    (vest / no_vest)
       gloves  (gloves / no_gloves)
       boots   (boots / no_boots)
       harness (harness / no_harness)
     Invisible/occluded/tiny crops are recorded as N/A (never treated as violations).
  3. Consensus vote: Wait until N=19 visible samples per PPE item; trigger violation only when
     >= 60% (--violation-ratio 0.60) weighted confidence agrees it is a violation; re-poll every 7 frames (--poll-interval).
  4. Stage 3 (violation trigger): Save best-sharpness person & face/upper-body snapshots, append structured
     JSONL event (deduplicated per track with --cooldown-sec 30), and optionally POST to --webhook-url
     for external Face Recognition / OCR models.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.render_cpi_hse_compliance_hud import (
    COLOR_AMBER,
    COLOR_GRAY,
    COLOR_GREEN,
    COLOR_INFO,
    COLOR_RED,
    _draw_ppe_icon,
    draw_transparent_reticle,
    reencode_h264,
)

CLS_MODELS_DIR = BASE_DIR / "data" / "cpi-hse" / "07-ppe-classifiers" / "models"
MASK_MODELS_DIR = BASE_DIR / "data" / "cpi-hse" / "03-face-mask-classifier" / "models"
DEFAULT_DET_WEIGHTS = BASE_DIR / "data" / "cpi-hse" / "04-yolo-det" / "models" / "best-cpi-hse-det-v2.pt"
DEFAULT_POSE_WEIGHTS = BASE_DIR / "yolo26n-pose.pt"

PPE_KEYS = ("helmet", "mask", "vest", "gloves", "boots", "harness")
VIOLATION_LABELS = {
    "helmet": {"no_helmet"},
    "mask": {"no_mask", "improper"},
    "vest": {"no_vest"},
    "gloves": {"no_gloves"},
    "boots": {"no_boots"},
    "harness": {"no_harness"},
}


def _default_mask_weights() -> Path:
    for ver in ("v15", "v14"):
        p = MASK_MODELS_DIR / f"best-face-mask-cls-{ver}.pt"
        if p.exists():
            return p
    return MASK_MODELS_DIR / "best-face-mask-cls-v14.pt"


def _sharpness(img: np.ndarray) -> float:
    if img is None or img.size == 0:
        return 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _crop(img: np.ndarray, box: Tuple[float, float, float, float], pad: float = 0.12, min_px: int = 16) -> Optional[np.ndarray]:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx1 = max(0, int(round(x1 - bw * pad)))
    cy1 = max(0, int(round(y1 - bh * pad)))
    cx2 = min(w, int(round(x2 + bw * pad)))
    cy2 = min(h, int(round(y2 + bh * pad)))
    if (cx2 - cx1) < min_px or (cy2 - cy1) < min_px:
        return None
    return img[cy1:cy2, cx1:cx2]


def _extract_region_crops(
    frame: np.ndarray,
    pbox: Tuple[float, float, float, float],
    kpts: Optional[np.ndarray],
) -> Dict[str, Optional[np.ndarray]]:
    """Extract body-part crops using pose keypoints when visible, falling back to person geometry."""
    px1, py1, px2, py2 = pbox
    pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
    fh, fw = frame.shape[:2]
    crops: Dict[str, Optional[np.ndarray]] = {k: None for k in PPE_KEYS}

    def kp_ok(idx: int, min_c: float = 0.35) -> bool:
        return kpts is not None and len(kpts) > idx and float(kpts[idx][2]) >= min_c

    # 1. Head & Face (nose=0, l_eye=1, r_eye=2, l_ear=3, r_ear=4, l_sh=5, r_sh=6)
    head_pts = [kpts[i][:2] for i in (0, 1, 2, 3, 4) if kp_ok(i)]
    if head_pts:
        xs = [float(p[0]) for p in head_pts]
        ys = [float(p[1]) for p in head_pts]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        hw = max(24.0, (max(xs) - min(xs)) * 0.85, pw * 0.18)
        crops["helmet"] = _crop(frame, (cx - hw, cy - hw * 1.35, cx + hw, cy + hw * 1.05), pad=0.0, min_px=20)
        fw_half = max(24.0, (max(xs) - min(xs)) * 0.75, pw * 0.18)
        crops["mask"] = _crop(frame, (cx - fw_half, cy - fw_half * 0.75, cx + fw_half, cy + fw_half * 1.05), pad=0.10, min_px=20)
    else:
        crops["helmet"] = _crop(frame, (px1 + 0.18 * pw, py1, px2 - 0.18 * pw, py1 + 0.24 * ph), pad=0.10, min_px=20)
        crops["mask"] = _crop(frame, (px1 + 0.24 * pw, py1 + 0.04 * ph, px2 - 0.24 * pw, py1 + 0.22 * ph), pad=0.12, min_px=20)

    # 2. Torso (vest & harness)
    if kp_ok(5) or kp_ok(6):
        sh_y = min(float(kpts[i][1]) for i in (5, 6) if kp_ok(i))
    else:
        sh_y = py1 + 0.18 * ph
    torso_box = (px1 + 0.06 * pw, sh_y, px2 - 0.06 * pw, py1 + 0.65 * ph)
    crops["vest"] = _crop(frame, torso_box, pad=0.08, min_px=24)
    crops["harness"] = _crop(frame, (px1 + 0.05 * pw, max(py1, sh_y - 0.05 * ph), px2 - 0.05 * pw, py1 + 0.72 * ph), pad=0.08, min_px=24)

    # 3. Hands/wrists (l_wrist=9, r_wrist=10) -> check ALL visible wrists (like boots checks both ankles)
    wrist_crops: List[np.ndarray] = []
    hw_hand = max(18.0, pw * 0.16)
    for widx in (9, 10):
        if kp_ok(widx, 0.35):
            wx, wy = float(kpts[widx][0]), float(kpts[widx][1])
            if 0 <= wx < fw and 0 <= wy < fh:
                c = _crop(frame, (wx - hw_hand, wy - hw_hand, wx + hw_hand, wy + hw_hand), pad=0.10, min_px=16)
                if c is not None:
                    wrist_crops.append(c)
    if wrist_crops:
        crops["gloves"] = wrist_crops

    # 4. Feet/ankles (l_ankle=15, r_ankle=16) -> tight per-foot crops so removed floor boots are excluded
    ankle_crops: List[np.ndarray] = []
    half_w = max(20.0, pw * 0.22, ph * 0.085)
    top_pad = max(14.0, ph * 0.06)
    bot_pad = max(28.0, ph * 0.13)
    for aidx in (15, 16):
        if kp_ok(aidx, 0.35) and py2 < fh - 2:
            ax, ay = float(kpts[aidx][0]), float(kpts[aidx][1])
            if 0 <= ax < fw and 0 <= ay < fh:
                c = _crop(frame, (ax - half_w, ay - top_pad, ax + half_w, ay + bot_pad), pad=0.0, min_px=16)
                if c is not None:
                    ankle_crops.append(c)
    if ankle_crops:
        crops["boots"] = ankle_crops  # list of visible Left/Right foot crops; ALL must pass!

    return crops


@dataclass
class TrackPoolState:
    track_id: int
    first_frame: int
    last_frame: int
    last_poll_frame: int = -10**9
    last_event_ts: float = -10**9
    # Per-PPE deque of (label, conf) visible samples
    samples: Dict[str, deque] = field(default_factory=lambda: {k: deque(maxlen=19) for k in PPE_KEYS})
    # Cached consensus verdict: 'compliant' | 'violation' | 'na' | 'pooling'
    status: Dict[str, str] = field(default_factory=lambda: {k: "pooling" for k in PPE_KEYS})
    scores: Dict[str, float] = field(default_factory=dict)
    best_score: float = -1.0
    best_person_crop: Optional[np.ndarray] = None
    best_face_crop: Optional[np.ndarray] = None
    last_crops: Dict[str, List[Tuple[np.ndarray, str, float]]] = field(default_factory=dict)
    last_crop_frame: int = -1


def compute_verdict(
    samples: deque,
    ppe_key: str,
    pool_size: int,
    violation_ratio: float,
    confirmed: bool = False,
    repoll_window: int = 5,
) -> Tuple[str, float]:
    """Return (verdict, score) where verdict in {'pooling','compliant','violation','improper'}."""
    if not confirmed and len(samples) < pool_size:
        return "pooling", 0.0
    window = list(samples)[-repoll_window:] if (confirmed and repoll_window > 0) else list(samples)
    viol_set = VIOLATION_LABELS[ppe_key]
    total_w = sum(max(0.01, float(c)) for _, c in window)
    viol_w = sum(max(0.01, float(c)) for lbl, c in window if lbl in viol_set)
    ratio = viol_w / total_w if total_w > 0 else 0.0
    if ratio >= violation_ratio:
        if ppe_key == "mask":
            impr_w = sum(max(0.01, float(c)) for lbl, c in window if lbl == "improper")
            nomask_w = sum(max(0.01, float(c)) for lbl, c in window if lbl == "no_mask")
            if impr_w >= nomask_w:
                return "improper", round(ratio, 3)
        return "violation", round(ratio, 3)
    return "compliant", round(1.0 - ratio, 3)


def _flag_for_verdict(ppe_key: str, verdict: str) -> Tuple[str, Tuple[int, int, int]]:
    if verdict == "compliant":
        return "ON", COLOR_GREEN
    if verdict == "improper":
        return "IMPR", COLOR_AMBER
    if verdict == "violation":
        return "OFF", COLOR_RED
    return "-", COLOR_GRAY


def _draw_boots_icon(img: np.ndarray, cx: int, cy: int, color_bgr, slash: bool = False) -> None:
    pts = np.array([
        [cx - 6, cy - 6], [cx, cy - 6], [cx, cy + 1],
        [cx + 8, cy + 2], [cx + 8, cy + 6], [cx - 6, cy + 6],
    ], dtype=np.int32)
    cv2.polylines(img, [pts], True, color_bgr, 2, cv2.LINE_AA)
    if slash:
        cv2.line(img, (cx - 9, cy + 8), (cx + 9, cy - 8), COLOR_RED, 2, cv2.LINE_AA)


def _fit_crop_into(canvas: np.ndarray, crop: np.ndarray, x: int, y: int, bw: int, bh: int) -> None:
    """Letterbox-resize crop into canvas[y:y+bh, x:x+bw] preserving aspect ratio."""
    if crop is None or crop.size == 0 or bw < 2 or bh < 2:
        return
    ch, cw = crop.shape[:2]
    scale = min(bw / max(1, cw), bh / max(1, ch))
    nw = max(1, min(bw, int(round(cw * scale))))
    nh = max(1, min(bh, int(round(ch * scale))))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    ox = x + (bw - nw) // 2
    oy = y + (bh - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized


def _theme_for_status(status: Dict[str, str], active_ppe: Tuple[str, ...] = PPE_KEYS) -> Tuple[int, int, int]:
    verdicts = [status.get(k, "pooling") for k in active_ppe]
    if any(v == "violation" for v in verdicts):
        return COLOR_RED
    if any(v == "improper" for v in verdicts):
        return COLOR_AMBER
    if all(v == "pooling" for v in verdicts):
        return COLOR_GRAY
    return COLOR_GREEN


def _raw_flag_for_pred(ppe_key: str, pred_lbl: str) -> Tuple[str, Tuple[int, int, int]]:
    if ppe_key == "mask" and pred_lbl == "improper":
        return "IMPR", COLOR_AMBER
    if pred_lbl in VIOLATION_LABELS[ppe_key]:
        return "OFF", COLOR_RED
    return "ON", COLOR_GREEN


def _actual_row_flag(
    ppe_key: str,
    items: List[Tuple[np.ndarray, str, float]],
) -> Tuple[str, Tuple[int, int, int]]:
    if not items:
        return "-", COLOR_GRAY
    shown = items[:2]
    if len(shown) == 1:
        return _raw_flag_for_pred(ppe_key, shown[0][1])
    f0, c0 = _raw_flag_for_pred(ppe_key, shown[0][1])
    f1, c1 = _raw_flag_for_pred(ppe_key, shown[1][1])
    if f0 == "OFF" or f1 == "OFF":
        col = COLOR_RED
    elif f0 == "IMPR" or f1 == "IMPR":
        col = COLOR_AMBER
    else:
        col = COLOR_GREEN
    return f"{f0}/{f1}", col


def _theme_for_actual_crops(
    last_crops: Dict[str, List[Tuple[np.ndarray, str, float]]],
    active_ppe: Tuple[str, ...] = PPE_KEYS,
) -> Tuple[int, int, int]:
    flags = [_actual_row_flag(k, last_crops.get(k) or [])[1] for k in active_ppe]
    if any(c == COLOR_RED for c in flags):
        return COLOR_RED
    if any(c == COLOR_AMBER for c in flags):
        return COLOR_AMBER
    if all(c == COLOR_GRAY for c in flags):
        return COLOR_GRAY
    return COLOR_GREEN


def draw_crops_right_sidecar(
    img: np.ndarray,
    active_entries: List[Tuple[int, Tuple[float, float, float, float]]],
    tracks: Dict[int, TrackPoolState],
    active_ppe: Tuple[str, ...] = PPE_KEYS,
) -> None:
    """Draw floating dark-glass right sidecar showing last-polled classifier crops for all active tracks."""
    if not active_entries or not active_ppe:
        return
    h_img, w_img = img.shape[:2]
    ordered = sorted(active_entries, key=lambda e: e[0])
    n_cols = len(ordered)

    margin = 10
    col_gap = 6
    max_total_w = int(w_img * 0.46)
    ideal_col_w = 154 if h_img >= 600 else 128
    avail_w = max(84, max_total_w - col_gap * max(0, n_cols - 1))
    col_w = max(72, min(ideal_col_w, avail_w // n_cols))
    total_w = n_cols * col_w + (n_cols - 1) * col_gap
    if total_w > w_img - 2 * margin:
        col_w = max(56, (w_img - 2 * margin - col_gap * max(0, n_cols - 1)) // n_cols)
        total_w = n_cols * col_w + (n_cols - 1) * col_gap

    header_h = 24
    pad = 5
    row_gap = 4
    sidecar_h = h_img - 2 * margin
    n_rows = len(active_ppe)
    row_h = max(44, (sidecar_h - header_h - pad * 2 - row_gap * (n_rows - 1)) // n_rows)
    panel_h = header_h + pad * 2 + n_rows * row_h + (n_rows - 1) * row_gap
    y0 = max(margin, (h_img - panel_h) // 2)
    x_start = w_img - margin - total_w

    font = cv2.FONT_HERSHEY_SIMPLEX
    lbl_scale = 0.36 if col_w >= 120 else 0.30
    pred_scale = 0.31 if col_w >= 120 else 0.26

    for ci, (tid, _) in enumerate(ordered):
        st = tracks[tid]
        cx1 = x_start + ci * (col_w + col_gap)
        cy1 = y0
        cx2 = min(w_img - 2, cx1 + col_w)
        cy2 = min(h_img - 2, cy1 + panel_h)
        cw = cx2 - cx1
        ch = cy2 - cy1
        if cw < 40 or ch < 80:
            continue

        theme_bgr = _theme_for_actual_crops(st.last_crops, active_ppe)
        roi = img[cy1:cy2, cx1:cx2]
        dark = np.full_like(roi, (14, 20, 32), dtype=np.uint8)
        cv2.addWeighted(dark, 0.78, roi, 0.22, 0, roi)
        cv2.rectangle(img, (cx1, cy1), (cx2, cy2), theme_bgr, 1, cv2.LINE_AA)

        # Subtle HUD corner ticks
        tk = 7
        for px, py, dx, dy in (
            (cx1, cy1, 1, 1), (cx2, cy1, -1, 1),
            (cx1, cy2, 1, -1), (cx2, cy2, -1, -1),
        ):
            cv2.line(img, (px, py), (px + dx * tk, py), theme_bgr, 2, cv2.LINE_AA)
            cv2.line(img, (px, py), (px, py + dy * tk), theme_bgr, 2, cv2.LINE_AA)

        # Header
        cv2.line(img, (cx1 + 1, cy1 + header_h), (cx2 - 1, cy1 + header_h), (55, 70, 92), 1)
        cv2.putText(img, f"ID #{tid}", (cx1 + 6, cy1 + 16), font, 0.40 if col_w >= 120 else 0.33, (235, 242, 250), 1, cv2.LINE_AA)
        ftxt = f"f{st.last_crop_frame}" if st.last_crop_frame >= 0 else "wait"
        tw = cv2.getTextSize(ftxt, font, 0.32, 1)[0][0]
        cv2.putText(img, ftxt, (cx2 - tw - 6, cy1 + 15), font, 0.32, (148, 163, 184), 1, cv2.LINE_AA)

        # Enabled PPE crop rows
        for ri, k in enumerate(active_ppe):
            ry1 = cy1 + header_h + pad + ri * (row_h + row_gap)
            ry2 = min(cy2 - pad, ry1 + row_h)
            if ry2 - ry1 < 28:
                continue

            items = st.last_crops.get(k) or []
            flag, flag_bgr = _actual_row_flag(k, items)
            row_hdr_h = 14
            cv2.circle(img, (cx1 + pad + 3, ry1 + 7), 3, flag_bgr, -1, cv2.LINE_AA)
            cv2.putText(img, k.upper(), (cx1 + pad + 10, ry1 + 11), font, lbl_scale, (226, 232, 240), 1, cv2.LINE_AA)
            ftw = cv2.getTextSize(flag, font, lbl_scale, 1)[0][0]
            cv2.putText(img, flag, (cx2 - pad - ftw, ry1 + 11), font, lbl_scale, flag_bgr, 1, cv2.LINE_AA)

            tx1 = cx1 + pad
            ty1 = ry1 + row_hdr_h
            tx2 = cx2 - pad
            ty2 = ry2
            tw_box = tx2 - tx1
            th_box = ty2 - ty1
            if tw_box < 20 or th_box < 16:
                continue

            if not items:
                cv2.rectangle(img, (tx1, ty1), (tx2, ty2), (24, 32, 46), -1)
                cv2.rectangle(img, (tx1, ty1), (tx2, ty2), (55, 68, 88), 1)
                na_w = cv2.getTextSize("N/A", font, pred_scale, 1)[0][0]
                cv2.putText(img, "N/A", (tx1 + (tw_box - na_w) // 2, ty1 + th_box // 2 + 4), font, pred_scale, (100, 116, 139), 1, cv2.LINE_AA)
                continue

            shown = items[:2]
            gap = 3 if len(shown) == 2 else 0
            sw = (tw_box - gap) // len(shown)
            viol_set = VIOLATION_LABELS[k]
            for si, (crop_img, pred_lbl, pred_conf) in enumerate(shown):
                sx1 = tx1 + si * (sw + gap)
                sx2 = sx1 + sw
                sy1, sy2 = ty1, ty2
                cv2.rectangle(img, (sx1, sy1), (sx2, sy2), (10, 14, 22), -1)
                _fit_crop_into(img, crop_img, sx1 + 1, sy1 + 1, max(1, sw - 2), max(1, th_box - 2))

                is_bad = pred_lbl in viol_set
                is_impr = k == "mask" and pred_lbl == "improper"
                bcol = COLOR_AMBER if is_impr else (COLOR_RED if is_bad else COLOR_GREEN)
                cv2.rectangle(img, (sx1, sy1), (sx2, sy2), bcol, 1, cv2.LINE_AA)

                # Bottom translucent caption with raw classifier prediction
                bar_h = min(13, max(10, th_box // 3))
                by1 = sy2 - bar_h
                broi = img[by1:sy2, sx1:sx2]
                bdark = np.full_like(broi, (10, 14, 22), dtype=np.uint8)
                cv2.addWeighted(bdark, 0.72, broi, 0.28, 0, broi)
                short = pred_lbl.replace("improper", "impr").replace("no_", "no ")
                cap_txt = f"{short} {pred_conf:.2f}"
                if cv2.getTextSize(cap_txt, font, pred_scale, 1)[0][0] > sw - 4:
                    cap_txt = f"{short[:4]} {int(round(pred_conf * 100))}%"
                cv2.putText(img, cap_txt, (sx1 + 3, sy2 - 3), font, pred_scale, bcol if is_bad else (226, 232, 240), 1, cv2.LINE_AA)


def draw_flag_hud_card(
    img: np.ndarray,
    pbox: Tuple[float, float, float, float],
    track_id: int,
    status: Dict[str, str],
    dwell_sec: float,
    card_style: str = "text",
    active_ppe: Tuple[str, ...] = PPE_KEYS,
) -> None:
    """Draw futuristic transparent reticle + dark-glass floating card with ON / OFF / - flags."""
    x1, y1, x2, y2 = pbox
    theme_bgr = _theme_for_status(status, active_ppe)

    draw_transparent_reticle(img, x1, y1, x2, y2, theme_bgr)

    h_img, w_img = img.shape[:2]
    cx = (int(x1) + int(x2)) // 2

    if card_style == "icons":
        order = tuple(k for k in ("helmet", "vest", "mask", "gloves", "boots", "harness") if k in active_ppe)
        if not order:
            return
        slot_w = 28
        pad_x, pad_y = 8, 6
        card_w = pad_x * 2 + slot_w * len(order)
        card_h = pad_y * 2 + 30
        bx1 = max(8, min(w_img - card_w - 8, cx - card_w // 2))
        by2 = int(y1) - 10
        by1 = max(8, by2 - card_h)
        by2 = by1 + card_h

        roi = img[by1:by2, bx1:bx1 + card_w]
        dark = np.full_like(roi, (18, 23, 35), dtype=np.uint8)
        cv2.addWeighted(dark, 0.74, roi, 0.26, 0, roi)
        cv2.rectangle(img, (bx1, by1), (bx1 + card_w, by2), theme_bgr, 1, cv2.LINE_AA)
        if by2 < int(y1):
            cv2.line(img, (cx, by2), (cx, int(y1)), theme_bgr, 1, cv2.LINE_AA)

        icy = by1 + pad_y + 11
        for idx, k in enumerate(order):
            icx = bx1 + pad_x + idx * slot_w + slot_w // 2
            flag, col = _flag_for_verdict(k, status.get(k, "pooling"))
            badge = "-" if flag == "-" else ("!" if flag == "IMPR" else None)
            sl = flag == "OFF"
            if k == "boots":
                _draw_boots_icon(img, icx, icy, col, slash=sl)
                if badge:
                    cv2.putText(img, badge, (icx - 3, icy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1, cv2.LINE_AA)
            else:
                _draw_ppe_icon(img, k, icx, icy, col, badge_txt=badge, slash=sl)
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.43, 1
    rows: List[Tuple[str, Tuple[int, int, int]]] = [
        (f"ID:      #{track_id}", COLOR_INFO),
    ]
    for k, label in (
        ("helmet", "HELMET "),
        ("vest", "VEST   "),
        ("mask", "MASK   "),
        ("gloves", "GLOVES "),
        ("boots", "BOOTS  "),
        ("harness", "HARNESS"),
    ):
        if k not in active_ppe:
            continue
        flag, col = _flag_for_verdict(k, status.get(k, "pooling"))
        rows.append((f"{label}: {flag}", col))
    rows.append((f"WAKTU  : {int(round(dwell_sec))}s", COLOR_INFO))

    row_h = 17
    pad_x, pad_y = 8, 6
    max_tw = max(cv2.getTextSize(r[0], font, scale, thick)[0][0] for r in rows)
    card_w = pad_x * 2 + 14 + max_tw + 6
    card_h = pad_y * 2 + row_h * len(rows)

    bx1 = max(8, min(w_img - card_w - 8, cx - card_w // 2))
    by2 = int(y1) - 10
    by1 = max(8, by2 - card_h)
    by2 = by1 + card_h

    roi = img[by1:by2, bx1:bx1 + card_w]
    dark = np.full_like(roi, (18, 23, 35), dtype=np.uint8)
    cv2.addWeighted(dark, 0.74, roi, 0.26, 0, roi)
    cv2.rectangle(img, (bx1, by1), (bx1 + card_w, by2), theme_bgr, 1, cv2.LINE_AA)
    if by2 < int(y1):
        cv2.line(img, (cx, by2), (cx, int(y1)), theme_bgr, 1, cv2.LINE_AA)

    for idx, (txt, dot_bgr) in enumerate(rows):
        ry = by1 + pad_y + idx * row_h + 12
        cv2.circle(img, (bx1 + pad_x + 4, ry - 4), 4, dot_bgr, -1, cv2.LINE_AA)
        cv2.putText(img, txt, (bx1 + pad_x + 14, ry), font, scale, (241, 245, 249), thick, cv2.LINE_AA)


def _post_webhook_async(url: str, payload: Dict[str, Any]) -> None:
    def _send():
        try:
            requests.post(url, json=payload, timeout=5)
        except Exception as exc:
            print(f"[webhook WARN] {url}: {exc}", flush=True)
    threading.Thread(target=_send, daemon=True).start()


def run_pipeline(
    video_path: Path,
    out_dir: Path,
    device: str = "0",
    pool_size: int = 19,
    poll_interval: int = 7,
    repoll_window: int = 5,
    violation_ratio: float = 0.60,
    cooldown_sec: float = 30.0,
    webhook_url: str = "",
    render_video: bool = True,
    card_style: str = "text",
    show_crops: bool = True,
    enabled_ppe: Optional[Tuple[str, ...]] = None,
    on_violation: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    active_ppe = tuple(k for k in PPE_KEYS if (enabled_ppe is None or k in enabled_ppe))
    if not active_ppe:
        raise ValueError("At least one PPE check must be enabled.")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    snaps_dir = out_dir / "snapshots"
    snaps_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / f"{video_path.stem}_violations.jsonl"

    det_model = YOLO(str(DEFAULT_DET_WEIGHTS))
    pose_model = YOLO(str(DEFAULT_POSE_WEIGHTS))

    cls_models: Dict[str, Any] = {}
    cls_paths: Dict[str, str] = {}
    if "mask" in active_ppe:
        mask_pt = _default_mask_weights()
        if mask_pt.exists():
            cls_models["mask"] = YOLO(str(mask_pt))
            cls_paths["mask"] = mask_pt.name
    for k in ("helmet", "vest", "gloves", "boots", "harness"):
        if k not in active_ppe:
            continue
        candidates = (
            (CLS_MODELS_DIR / f"best-{k}-cls-v2.pt", CLS_MODELS_DIR / f"best-{k}-cls-v1.pt")
            if k in ("boots", "gloves")
            else (CLS_MODELS_DIR / f"best-{k}-cls-v1.pt",)
        )
        for p in candidates:
            if p.exists():
                cls_models[k] = YOLO(str(p))
                cls_paths[k] = p.name
                break

    print(f"[init] video={video_path.name} | pool_size={pool_size} poll={poll_interval} ratio={violation_ratio} active_ppe={list(active_ppe)}", flush=True)
    print(f"[init] loaded classifiers ({len(cls_models)}/{len(active_ppe)}): {cls_paths}", flush=True)

    # Identify person class id in det_model
    person_cls_ids = [i for i, n in det_model.names.items() if str(n).strip().lower() == "person"] or [0]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    out_mp4 = out_dir / f"{video_path.stem}_violations_2stage.mp4"
    raw_mp4 = out_dir / f"{video_path.stem}_violations_2stage.raw.mp4"
    if render_video:
        writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    tracks: Dict[int, TrackPoolState] = {}
    events_emitted = 0
    frame_idx = 0
    t0 = time.perf_counter()

    with events_path.open("w", encoding="utf-8") as ef:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_sec = frame_idx / fps

            # Stage 1: fast 640px person detection + ByteTrack
            res = det_model.track(
                frame, imgsz=640, classes=person_cls_ids, persist=True, tracker="bytetrack.yaml", verbose=False
            )[0]
            boxes = res.boxes
            need_poll_indices: List[int] = []
            active_entries: List[Tuple[int, Tuple[float, float, float, float]]] = []

            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxys = boxes.xyxy.cpu().tolist()
                for tid, b in zip(ids, xyxys):
                    pbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                    if tid not in tracks:
                        tracks[tid] = TrackPoolState(
                            track_id=tid,
                            first_frame=frame_idx,
                            last_frame=frame_idx,
                            samples={k: deque(maxlen=pool_size) for k in PPE_KEYS},
                        )
                    st = tracks[tid]
                    st.last_frame = frame_idx
                    active_entries.append((tid, pbox))

                    # Decide whether this track still needs pooling samples or is due for periodic re-poll
                    still_pooling = any(len(st.samples[k]) < pool_size for k in cls_models)
                    due_repoll = (frame_idx - st.last_poll_frame) >= poll_interval
                    if still_pooling or due_repoll:
                        need_poll_indices.append(len(active_entries) - 1)

            # Stage 2: run pose + per-PPE batched classification
            # - When render_video & show_crops: run for ALL active tracks every frame so sidecar crops are frame-exact
            #   (while still feeding pooling/verdicts/events ONLY for tracks in need_poll_indices).
            # - Otherwise: run ONLY for tracks that need sampling (fast poll-only mode).
            live_crops = render_video and show_crops
            poll_indices_set = set(need_poll_indices)
            poll_tids = {active_entries[ai][0] for ai in need_poll_indices}
            stage2_indices = list(range(len(active_entries))) if live_crops else need_poll_indices

            if stage2_indices:
                pose_res = pose_model.predict(frame, imgsz=640, verbose=False)[0]
                pose_boxes = pose_res.boxes.xyxy.cpu().numpy() if pose_res.boxes is not None else np.zeros((0, 4))
                pose_kpts = pose_res.keypoints.data.cpu().numpy() if pose_res.keypoints is not None else None

                def _match_kpts(pbox):
                    if pose_kpts is None or len(pose_boxes) == 0:
                        return None
                    px1, py1, px2, py2 = pbox
                    best_i, best_iou = -1, 0.25
                    for i, pb in enumerate(pose_boxes):
                        ix1, iy1 = max(px1, pb[0]), max(py1, pb[1])
                        ix2, iy2 = min(px2, pb[2]), min(py2, pb[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        ua = (px2 - px1) * (py2 - py1) + (pb[2] - pb[0]) * (pb[3] - pb[1]) - inter
                        iou = inter / ua if ua > 0 else 0.0
                        if iou > best_iou:
                            best_iou, best_i = iou, i
                    return pose_kpts[best_i] if best_i >= 0 else None

                batch_crops: Dict[str, List[Tuple[int, np.ndarray]]] = {k: [] for k in cls_models}
                for ai in stage2_indices:
                    tid, pbox = active_entries[ai]
                    st = tracks[tid]
                    is_poll = ai in poll_indices_set
                    if is_poll:
                        st.last_poll_frame = frame_idx
                    if live_crops or is_poll:
                        st.last_crops = {}
                        st.last_crop_frame = frame_idx
                    kpts = _match_kpts(pbox)
                    region_crops = _extract_region_crops(frame, pbox, kpts)

                    # Track best snapshot (sharpness x area) for external Face / OCR
                    if is_poll:
                        pcrop = _crop(frame, pbox, pad=0.05, min_px=32)
                        if pcrop is not None:
                            qscore = _sharpness(pcrop) * ((pbox[2] - pbox[0]) * (pbox[3] - pbox[1]))
                            if qscore > st.best_score:
                                st.best_score = qscore
                                st.best_person_crop = pcrop
                                if region_crops.get("mask") is not None:
                                    st.best_face_crop = region_crops["mask"]

                    for k in cls_models:
                        c = region_crops.get(k)
                        if c is None:
                            continue
                        if isinstance(c, list):
                            for sub_c in c:
                                batch_crops[k].append((tid, sub_c))
                        else:
                            batch_crops[k].append((tid, c))

                # Batched inference per classifier (for multi-crop items like left/right feet, any no_boots wins)
                for k, items in batch_crops.items():
                    if not items:
                        continue
                    model = cls_models[k]
                    imgs = [c for _, c in items]
                    preds = model.predict(imgs, imgsz=224, verbose=False)
                    if k in ("boots", "gloves"):
                        neg_lbl = "no_boots" if k == "boots" else "no_gloves"
                        per_tid: Dict[int, List[Tuple[str, float]]] = {}
                        per_tid_crops: Dict[int, List[Tuple[np.ndarray, str, float]]] = {}
                        for (tid, cimg), pr in zip(items, preds):
                            lbl = str(model.names[int(pr.probs.top1)]).strip().lower()
                            conf = float(pr.probs.top1conf)
                            per_tid.setdefault(tid, []).append((lbl, conf))
                            per_tid_crops.setdefault(tid, []).append((cimg.copy(), lbl, conf))
                        for tid, res_list in per_tid.items():
                            if tid in poll_tids:
                                bad = [r for r in res_list if r[0] == neg_lbl]
                                if bad:
                                    tracks[tid].samples[k].append(max(bad, key=lambda r: r[1]))
                                else:
                                    tracks[tid].samples[k].append(min(res_list, key=lambda r: r[1]))
                            tracks[tid].last_crops[k] = per_tid_crops[tid]
                            tracks[tid].last_crop_frame = frame_idx
                    else:
                        for (tid, cimg), pr in zip(items, preds):
                            lbl = str(model.names[int(pr.probs.top1)]).strip().lower()
                            conf = float(pr.probs.top1conf)
                            if tid in poll_tids:
                                tracks[tid].samples[k].append((lbl, conf))
                            tracks[tid].last_crops[k] = [(cimg.copy(), lbl, conf)]
                            tracks[tid].last_crop_frame = frame_idx

                # Update consensus verdicts & trigger Stage 3 (Face/OCR hook) on confirmed violations
                for ai in need_poll_indices:
                    tid, _ = active_entries[ai]
                    st = tracks[tid]
                    violated: Dict[str, float] = {}
                    for k in cls_models:
                        already_confirmed = st.status.get(k, "pooling") != "pooling"
                        verdict, score = compute_verdict(
                            st.samples[k], k, pool_size, violation_ratio,
                            confirmed=already_confirmed, repoll_window=repoll_window,
                        )
                        st.status[k] = verdict
                        st.scores[k] = score
                        if verdict in ("violation", "improper"):
                            violated[k] = score

                    if violated and (ts_sec - st.last_event_ts) >= cooldown_sec:
                        st.last_event_ts = ts_sec
                        snap_prefix = f"{video_path.stem}_t{tid}_f{frame_idx:06d}"
                        p_path = snaps_dir / f"{snap_prefix}_person.jpg"
                        f_path = snaps_dir / f"{snap_prefix}_face.jpg"
                        crop_paths: Dict[str, str] = {}
                        if st.best_person_crop is not None:
                            cv2.imwrite(str(p_path), st.best_person_crop)
                            crop_paths["person"] = str(p_path)
                        if st.best_face_crop is not None:
                            cv2.imwrite(str(f_path), st.best_face_crop)
                            crop_paths["face"] = str(f_path)

                        event = {
                            "video": video_path.name,
                            "track_id": tid,
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(ts_sec, 2),
                            "pool_size": pool_size,
                            "violated_ppe": violated,
                            "status": {k: st.status[k] for k in active_ppe if k in st.status},
                            "crop_paths": crop_paths,
                        }
                        ef.write(json.dumps(event) + "\n")
                        ef.flush()
                        events_emitted += 1
                        if on_violation:
                            on_violation(event)
                        if webhook_url:
                            _post_webhook_async(webhook_url, event)

            if writer is not None:
                for tid, pbox in active_entries:
                    st = tracks[tid]
                    dwell_sec = (st.last_frame - st.first_frame) / fps
                    draw_flag_hud_card(frame, pbox, tid, st.status, dwell_sec, card_style=card_style, active_ppe=active_ppe)
                if show_crops:
                    draw_crops_right_sidecar(frame, active_entries, tracks, active_ppe=active_ppe)
                writer.write(frame)

            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
        reencode_h264(raw_mp4, out_mp4)

    elapsed = time.perf_counter() - t0
    summary = {
        "video": str(video_path),
        "frames": frame_idx,
        "tracks": len(tracks),
        "violations_emitted": events_emitted,
        "elapsed_sec": round(elapsed, 2),
        "fps": round(frame_idx / elapsed, 2) if elapsed > 0 else 0.0,
        "events_jsonl": str(events_path),
        "rendered_mp4": str(out_mp4) if render_video else "",
    }
    print(f"[DONE] {json.dumps(summary)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-dir", default=str(BASE_DIR / "data" / "cpi-hse" / "08-violation-events"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--pool-size", type=int, default=19)
    ap.add_argument("--poll-interval", type=int, default=7, help="Re-poll interval in frames after the initial pool fills")
    ap.add_argument("--repoll-window", type=int, default=5, help="Rolling window size after initial pool for responsive ON<->OFF flips")
    ap.add_argument("--violation-ratio", type=float, default=0.60)
    ap.add_argument("--cooldown-sec", type=float, default=30.0)
    ap.add_argument("--webhook-url", default="")
    ap.add_argument("--render-video", action=argparse.BooleanOptionalAction, default=True, help="Render annotated HUD video (default: on; pass --no-render-video to disable)")
    ap.add_argument("--card-style", choices=("text", "icons"), default="text")
    ap.add_argument("--show-crops", action=argparse.BooleanOptionalAction, default=True, help="Draw right-sidecar HUD showing classification crops (default: on when --render-video is set)")
    for k in PPE_KEYS:
        ap.add_argument(f"--{k}", action=argparse.BooleanOptionalAction, default=True, help=f"Enable/disable {k} violation check (default: on)")
    args = ap.parse_args()

    enabled_ppe = tuple(k for k in PPE_KEYS if getattr(args, k, True))
    if not enabled_ppe:
        ap.error("At least one PPE check must remain enabled.")

    run_pipeline(
        video_path=Path(args.video),
        out_dir=Path(args.out_dir),
        device=args.device,
        pool_size=args.pool_size,
        poll_interval=args.poll_interval,
        repoll_window=args.repoll_window,
        violation_ratio=args.violation_ratio,
        cooldown_sec=args.cooldown_sec,
        webhook_url=args.webhook_url,
        render_video=args.render_video,
        card_style=args.card_style,
        show_crops=args.show_crops,
        enabled_ppe=enabled_ppe,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
