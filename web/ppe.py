"""2-Stage Hybrid PPE Violation Detection Engine, Consensus Pooling, and Minimal Overlay."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import requests
import torch
from PIL import Image

from web.engine import _OrtRunner, _TrtRunner, _try_load_tensorrt

log = logging.getLogger(__name__)

PPE_KEYS: Tuple[str, ...] = ("helmet", "mask", "vest", "gloves", "boots", "harness")
PPE_LABELS: Dict[str, str] = {
    "helmet": "Helmet",
    "mask": "Mask",
    "vest": "Vest",
    "gloves": "Gloves",
    "boots": "Boots",
    "harness": "Harness",
}
PPE_SHORT: Dict[str, str] = {
    "helmet": "HLM",
    "mask": "MSK",
    "vest": "VST",
    "gloves": "GLV",
    "boots": "BTS",
    "harness": "HRN",
}
VIOLATION_LABELS: Dict[str, set] = {
    "helmet": {"no_helmet"},
    "mask": {"no_mask", "improper"},
    "vest": {"no_vest"},
    "gloves": {"no_gloves"},
    "boots": {"no_boots"},
    "harness": {"no_harness"},
}
DEFAULT_CLASS_NAMES: Dict[str, Dict[int, str]] = {
    "helmet": {0: "helmet", 1: "no_helmet"},
    "mask": {0: "improper", 1: "mask", 2: "no_mask"},
    "vest": {0: "no_vest", 1: "vest"},
    "gloves": {0: "gloves", 1: "no_gloves"},
    "boots": {0: "boots", 1: "no_boots"},
    "harness": {0: "harness", 1: "no_harness"},
}
PPE_WEIGHT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "helmet": ("best-helmet-cls-v1.pt",),
    "mask": ("best-face-mask-cls-v15.pt", "best-face-mask-cls-v14.pt"),
    "vest": ("best-vest-cls-v1.pt",),
    "gloves": ("best-gloves-cls-v2.pt", "best-gloves-cls-v1.pt"),
    "boots": ("best-boots-cls-v2.pt", "best-boots-cls-v1.pt"),
    "harness": ("best-harness-cls-v1.pt",),
}

# BGR status palette aligned with enterprise dashboard styling
STATUS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "violation": (68, 68, 239),   # Red #EF4444
    "improper": (11, 158, 245),   # Amber #F59E0B
    "compliant": (94, 197, 34),   # Green #22C55E
    "pooling": (150, 140, 128),   # Gray #808C96
}

_JSONL_LOCK = threading.Lock()


@dataclass
class PPEConfig:
    pool_size: int = 19
    poll_interval: int = 7
    repoll_window: int = 5
    violation_ratio: float = 0.60
    cooldown_sec: float = 30.0
    enabled_ppe: Tuple[str, ...] = PPE_KEYS
    webhook_url: str = ""

    @classmethod
    def from_env(cls) -> "PPEConfig":
        raw_enabled = os.getenv("PPE_ENABLED_ITEMS", ",".join(PPE_KEYS))
        items = [x.strip().lower() for x in raw_enabled.split(",") if x.strip().lower() in PPE_KEYS]
        enabled = tuple(k for k in PPE_KEYS if k in items) if items else PPE_KEYS
        return cls(
            pool_size=max(1, int(os.getenv("PPE_POOL_SIZE", "19"))),
            poll_interval=max(1, int(os.getenv("PPE_POLL_INTERVAL", "7"))),
            repoll_window=max(1, int(os.getenv("PPE_REPOLL_WINDOW", "5"))),
            violation_ratio=max(0.05, min(1.0, float(os.getenv("PPE_VIOLATION_RATIO", "0.60")))),
            cooldown_sec=max(0.0, float(os.getenv("PPE_COOLDOWN_SEC", "30.0"))),
            enabled_ppe=enabled,
            webhook_url=os.getenv("PPE_WEBHOOK_URL", "").strip(),
        )

    def to_dict(self) -> dict:
        return {
            "pool_size": self.pool_size,
            "poll_interval": self.poll_interval,
            "repoll_window": self.repoll_window,
            "violation_ratio": self.violation_ratio,
            "cooldown_sec": self.cooldown_sec,
            "enabled_ppe": list(self.enabled_ppe),
            "webhook_configured": bool(self.webhook_url),
        }


def sanitize_enabled_ppe(items: Optional[Sequence[str]], fallback: Sequence[str] = PPE_KEYS) -> Tuple[str, ...]:
    if not items:
        return tuple(k for k in PPE_KEYS if k in fallback) or PPE_KEYS
    chosen = tuple(k for k in PPE_KEYS if k in {str(x).strip().lower() for x in items})
    return chosen or tuple(k for k in PPE_KEYS if k in fallback) or PPE_KEYS


def sharpness(img: Optional[np.ndarray]) -> float:
    if img is None or img.size == 0:
        return 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop_box(
    img: np.ndarray,
    box: Tuple[float, float, float, float],
    pad: float = 0.12,
    min_px: int = 16,
) -> Optional[np.ndarray]:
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


def extract_region_crops(
    frame: np.ndarray,
    pbox: Tuple[float, float, float, float],
    kpts: Optional[Sequence[Sequence[float]]],
) -> Dict[str, Any]:
    """Extract body-part crops using COCO keypoints when visible, falling back to person geometry."""
    px1, py1, px2, py2 = float(pbox[0]), float(pbox[1]), float(pbox[2]), float(pbox[3])
    pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
    fh, fw = frame.shape[:2]
    crops: Dict[str, Any] = {k: None for k in PPE_KEYS}

    def kp_ok(idx: int, min_c: float = 0.35) -> bool:
        return kpts is not None and len(kpts) > idx and float(kpts[idx][2]) >= min_c

    # 1. Head & Face (nose=0, l_eye=1, r_eye=2, l_ear=3, r_ear=4)
    head_pts = [kpts[i][:2] for i in (0, 1, 2, 3, 4) if kp_ok(i)]
    if head_pts:
        xs = [float(p[0]) for p in head_pts]
        ys = [float(p[1]) for p in head_pts]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        hw = max(24.0, (max(xs) - min(xs)) * 0.85, pw * 0.18)
        crops["helmet"] = crop_box(frame, (cx - hw, cy - hw * 1.35, cx + hw, cy + hw * 1.05), pad=0.0, min_px=20)
        fw_half = max(24.0, (max(xs) - min(xs)) * 0.75, pw * 0.18)
        crops["mask"] = crop_box(
            frame, (cx - fw_half, cy - fw_half * 0.75, cx + fw_half, cy + fw_half * 1.05), pad=0.10, min_px=20
        )
    else:
        crops["helmet"] = crop_box(
            frame, (px1 + 0.18 * pw, py1, px2 - 0.18 * pw, py1 + 0.24 * ph), pad=0.10, min_px=20
        )
        crops["mask"] = crop_box(
            frame, (px1 + 0.24 * pw, py1 + 0.04 * ph, px2 - 0.24 * pw, py1 + 0.22 * ph), pad=0.12, min_px=20
        )

    # 2. Torso (vest & harness)
    if kp_ok(5) or kp_ok(6):
        sh_y = min(float(kpts[i][1]) for i in (5, 6) if kp_ok(i))
    else:
        sh_y = py1 + 0.18 * ph
    torso_box = (px1 + 0.06 * pw, sh_y, px2 - 0.06 * pw, py1 + 0.65 * ph)
    crops["vest"] = crop_box(frame, torso_box, pad=0.08, min_px=24)
    crops["harness"] = crop_box(
        frame, (px1 + 0.05 * pw, max(py1, sh_y - 0.05 * ph), px2 - 0.05 * pw, py1 + 0.72 * ph), pad=0.08, min_px=24
    )

    # 3. Hands/wrists (l_wrist=9, r_wrist=10)
    wrist_crops: List[np.ndarray] = []
    hw_hand = max(18.0, pw * 0.16)
    for widx in (9, 10):
        if kp_ok(widx, 0.35):
            wx, wy = float(kpts[widx][0]), float(kpts[widx][1])
            if 0 <= wx < fw and 0 <= wy < fh:
                c = crop_box(frame, (wx - hw_hand, wy - hw_hand, wx + hw_hand, wy + hw_hand), pad=0.10, min_px=16)
                if c is not None:
                    wrist_crops.append(c)
    if wrist_crops:
        crops["gloves"] = wrist_crops

    # 4. Feet/ankles (l_ankle=15, r_ankle=16)
    ankle_crops: List[np.ndarray] = []
    half_w = max(20.0, pw * 0.22, ph * 0.085)
    top_pad = max(14.0, ph * 0.06)
    bot_pad = max(28.0, ph * 0.13)
    for aidx in (15, 16):
        if kp_ok(aidx, 0.35) and py2 < fh - 2:
            ax, ay = float(kpts[aidx][0]), float(kpts[aidx][1])
            if 0 <= ax < fw and 0 <= ay < fh:
                c = crop_box(frame, (ax - half_w, ay - top_pad, ax + half_w, ay + bot_pad), pad=0.0, min_px=16)
                if c is not None:
                    ankle_crops.append(c)
    if ankle_crops:
        crops["boots"] = ankle_crops

    return crops


def preprocess_cls_crops(crops: Sequence[np.ndarray], imgsz: int = 224) -> np.ndarray:
    """Match Ultralytics classify transforms: RGB PIL bilinear shortest-edge resize=imgsz, center-crop, /255."""
    batch: List[np.ndarray] = []
    for crop in crops:
        rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        w, h = rgb.size
        min_dim = max(1, min(h, w))
        scale = float(imgsz) / float(min_dim)
        nw = max(imgsz, int(round(w * scale)))
        nh = max(imgsz, int(round(h * scale)))
        resized = rgb.resize((nw, nh), Image.BILINEAR)
        x0 = max(0, (nw - imgsz) // 2)
        y0 = max(0, (nh - imgsz) // 2)
        cropped = resized.crop((x0, y0, x0 + imgsz, y0 + imgsz))
        arr = np.asarray(cropped, dtype=np.float32) * (1.0 / 255.0)
        batch.append(np.transpose(arr, (2, 0, 1)))
    if not batch:
        return np.zeros((0, 3, imgsz, imgsz), dtype=np.float32)
    return np.ascontiguousarray(np.stack(batch, axis=0), dtype=np.float32)


def compute_verdict(
    samples: deque,
    ppe_key: str,
    pool_size: int,
    violation_ratio: float,
    confirmed: bool = False,
    repoll_window: int = 5,
) -> Tuple[str, float]:
    """Return (verdict, score) where verdict in {'pooling', 'compliant', 'violation', 'improper'}."""
    if not confirmed and len(samples) < pool_size:
        return "pooling", 0.0
    if not samples:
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


def overall_status_for(status_dict: Dict[str, str], active_ppe: Sequence[str] = PPE_KEYS) -> str:
    verdicts = [status_dict.get(k, "pooling") for k in active_ppe]
    if any(v == "violation" for v in verdicts):
        return "violation"
    if any(v == "improper" for v in verdicts):
        return "improper"
    if all(v in ("pooling", "na", "disabled") for v in verdicts):
        return "pooling"
    return "compliant"


def compose_part_crop(crops_list: Sequence[np.ndarray], size: Tuple[int, int] = (140, 140)) -> np.ndarray:
    """Letterbox 1 crop or 2 side-by-side crops (e.g. L/R hands or boots) into a fixed dark canvas."""
    cw, ch = int(size[0]), int(size[1])
    canvas = np.full((ch, cw, 3), (42, 23, 15), dtype=np.uint8)  # #0F172A BGR
    valid = [c for c in crops_list if c is not None and c.size > 0]
    if not valid:
        cv2.putText(canvas, "N/A", (cw // 2 - 16, ch // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1, cv2.LINE_AA)
        return canvas

    shown = valid[:2]
    gap = 4 if len(shown) == 2 else 0
    pad = 4
    slot_w = max(8, (cw - 2 * pad - gap) // len(shown))
    slot_h = max(8, ch - 2 * pad)
    for idx, crop in enumerate(shown):
        ih, iw = crop.shape[:2]
        scale = min(slot_w / max(1, iw), slot_h / max(1, ih))
        nw = max(1, min(slot_w, int(round(iw * scale))))
        nh = max(1, min(slot_h, int(round(ih * scale))))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        ox = pad + idx * (slot_w + gap) + (slot_w - nw) // 2
        oy = pad + (slot_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


class _PtClassifierRunner:
    """Fallback PyTorch Ultralytics classifier runner when TRT/ONNX are absent."""

    def __init__(self, pt_path: Path):
        from ultralytics import YOLO

        self.pt_path = pt_path
        self._model = YOLO(str(pt_path))
        self._lock = threading.Lock()
        self.backend_name = "PyTorch CUDA" if torch.cuda.is_available() else "PyTorch CPU"
        self.names = {int(k): str(v).strip().lower() for k, v in self._model.names.items()}

    def run_crops(self, crops: Sequence[np.ndarray]) -> Tuple[List[Tuple[str, float]], np.ndarray]:
        with self._lock:
            preds = self._model.predict(list(crops), imgsz=224, verbose=False)
        out: List[Tuple[str, float]] = []
        probs_rows: List[np.ndarray] = []
        for pr in preds:
            idx = int(pr.probs.top1)
            conf = float(pr.probs.top1conf)
            lbl = self.names.get(idx, str(idx))
            out.append((lbl, conf))
            probs_rows.append(pr.probs.data.detach().float().cpu().numpy())
        return out, np.stack(probs_rows, axis=0) if probs_rows else np.zeros((0, 2), dtype=np.float32)


class PPEClassifierEngine:
    """Loads and executes the 6 PPE classifiers with TRT FP16 primary + ORT/PyTorch fallback."""

    def __init__(self, project_root: Path):
        self.root = project_root
        raw_models = os.getenv("PPE_MODELS_DIR", "models").strip()
        raw_engines = os.getenv("PPE_ENGINES_DIR", "samples/models/ppe_classifiers").strip()
        self.models_dir = Path(raw_models) if Path(raw_models).is_absolute() else (self.root / raw_models)
        self.engines_dir = Path(raw_engines) if Path(raw_engines).is_absolute() else (self.root / raw_engines)
        self.use_trt_fp16 = os.getenv("TRT_FP16", "true").strip().lower() not in ("0", "false", "no", "off")
        self.lock = threading.RLock()

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass
        self._trt_mod = _try_load_tensorrt() if self.use_trt_fp16 else None
        self._cuda_available = torch.cuda.is_available()
        self.providers = ort.get_available_providers()
        self._cuda_providers: List[Any] = []
        if "CUDAExecutionProvider" in self.providers:
            self._cuda_providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                )
            )
        self._cuda_providers.append("CPUExecutionProvider")

        self._runners: Dict[str, Any] = {}
        self._names: Dict[str, Dict[int, str]] = {}
        self._weights_names: Dict[str, str] = {}
        self.imgsz = 224
        self.max_batch = 16
        self._discover_metadata()

    def _find_pt_path(self, key: str) -> Optional[Path]:
        for fname in PPE_WEIGHT_CANDIDATES.get(key, ()):
            p = self.models_dir / fname
            if p.exists():
                return p
        return None

    def _discover_metadata(self) -> None:
        for k in PPE_KEYS:
            labels_path = self.engines_dir / f"{k}.labels.json"
            if labels_path.exists():
                try:
                    data = json.loads(labels_path.read_text(encoding="utf-8"))
                    names = {int(ik): str(iv).strip().lower() for ik, iv in (data.get("names") or {}).items()}
                    if names:
                        self._names[k] = names
                        self._weights_names[k] = str(data.get("weights") or "")
                        continue
                except Exception:
                    pass
            pt = self._find_pt_path(k)
            self._names[k] = dict(DEFAULT_CLASS_NAMES[k])
            self._weights_names[k] = pt.name if pt else (PPE_WEIGHT_CANDIDATES[k][0] if PPE_WEIGHT_CANDIDATES[k] else "")

    def _get_runner(self, key: str) -> Tuple[Any, Dict[int, str]]:
        with self.lock:
            if key in self._runners:
                return self._runners[key], self._names[key]

            engine_path = self.engines_dir / f"{key}.engine"
            onnx_path = self.engines_dir / f"{key}.onnx"
            pt_path = self._find_pt_path(key)

            runner: Any = None
            if self._trt_mod is not None and self._cuda_available and engine_path.exists():
                try:
                    runner = _TrtRunner(self._trt_mod, engine_path)
                except Exception as exc:
                    log.warning("PPE TRT load failed for %s: %s", key, exc)

            if runner is None and onnx_path.exists() and "CUDAExecutionProvider" in self.providers:
                try:
                    runner = _OrtRunner(onnx_path, self._cuda_providers)
                except Exception as exc:
                    log.warning("PPE ORT CUDA load failed for %s: %s", key, exc)

            if runner is None and pt_path is not None:
                try:
                    runner = _PtClassifierRunner(pt_path)
                    self._names[key] = dict(runner.names)
                except Exception as exc:
                    log.warning("PPE PyTorch load failed for %s: %s", key, exc)

            if runner is None and onnx_path.exists():
                runner = _OrtRunner(onnx_path, ["CPUExecutionProvider"])

            if runner is None:
                raise FileNotFoundError(
                    f"No engine, onnx, or .pt found for PPE item '{key}' in {self.engines_dir} or {self.models_dir}"
                )
            self._runners[key] = runner
            return runner, self._names[key]

    def preload_all(self) -> None:
        for k in PPE_KEYS:
            try:
                self._get_runner(k)
            except Exception as exc:
                log.warning("PPE preload skipped for %s: %s", k, exc)

    def available_keys(self) -> Tuple[str, ...]:
        avail = []
        for k in PPE_KEYS:
            if (
                (self.engines_dir / f"{k}.engine").exists()
                or (self.engines_dir / f"{k}.onnx").exists()
                or self._find_pt_path(k) is not None
            ):
                avail.append(k)
        return tuple(avail)

    @property
    def active_backend(self) -> str:
        with self.lock:
            if self._runners:
                backends = [r.backend_name for r in self._runners.values()]
                for cand in ("TensorRT FP16", "ORT CUDA", "PyTorch CUDA", "CPU", "PyTorch CPU"):
                    if cand in backends:
                        return cand
        has_all_engines = all((self.engines_dir / f"{k}.engine").exists() for k in PPE_KEYS)
        if self._trt_mod is not None and self._cuda_available and has_all_engines:
            return "TensorRT FP16"
        has_all_onnx = all((self.engines_dir / f"{k}.onnx").exists() for k in PPE_KEYS)
        if has_all_onnx and "CUDAExecutionProvider" in self.providers:
            return "ORT CUDA"
        if any(self._find_pt_path(k) is not None for k in PPE_KEYS):
            return "PyTorch CUDA" if self._cuda_available else "PyTorch CPU"
        if has_all_onnx:
            return "CPU"
        return "Unavailable"

    def is_ready(self) -> bool:
        return len(self.available_keys()) > 0

    def info(self) -> List[dict]:
        rows: List[dict] = []
        for k in PPE_KEYS:
            ep = self.engines_dir / f"{k}.engine"
            op = self.engines_dir / f"{k}.onnx"
            pp = self._find_pt_path(k)
            loaded = self._runners.get(k)
            if loaded is not None:
                be = loaded.backend_name
            elif self._trt_mod is not None and self._cuda_available and ep.exists():
                be = "TensorRT FP16"
            elif op.exists() and "CUDAExecutionProvider" in self.providers:
                be = "ORT CUDA"
            elif pp is not None:
                be = "PyTorch CUDA" if self._cuda_available else "PyTorch CPU"
            elif op.exists():
                be = "CPU"
            else:
                be = "Unavailable"
            names = self._names.get(k, DEFAULT_CLASS_NAMES[k])
            rows.append(
                {
                    "id": k,
                    "label": PPE_LABELS[k],
                    "short": PPE_SHORT[k],
                    "weights": pp.name if pp else (self._weights_names.get(k) or "--"),
                    "classes": [names[i] for i in sorted(names)],
                    "engine_ready": ep.exists(),
                    "onnx_ready": op.exists(),
                    "pt_ready": pp is not None,
                    "ready": ep.exists() or op.exists() or (pp is not None),
                    "loaded": loaded is not None,
                    "backend": be,
                }
            )
        return rows

    def classify_batch(
        self, ppe_key: str, crops: Sequence[np.ndarray]
    ) -> Tuple[List[Tuple[str, float]], float, str]:
        if not crops:
            return [], 0.0, self.active_backend
        runner, names = self._get_runner(ppe_key)
        t0 = time.perf_counter()

        if isinstance(runner, _PtClassifierRunner):
            preds, _ = runner.run_crops(crops)
            return preds, round((time.perf_counter() - t0) * 1000.0, 2), runner.backend_name

        inp = preprocess_cls_crops(crops, imgsz=self.imgsz)
        results: List[Tuple[str, float]] = []
        n = inp.shape[0]
        for start in range(0, n, self.max_batch):
            chunk = inp[start : start + self.max_batch]
            outs = runner.run(chunk)
            probs = np.asarray(outs[0], dtype=np.float32)
            if probs.ndim == 1:
                probs = probs[None, :]
            # Guard against logits if an exported classifier didn't end in Softmax
            row_sums = probs.sum(axis=1, keepdims=True)
            if np.any(probs < -1e-4) or np.any(np.abs(row_sums - 1.0) > 0.05):
                shifted = probs - probs.max(axis=1, keepdims=True)
                exps = np.exp(shifted)
                probs = exps / np.maximum(1e-9, exps.sum(axis=1, keepdims=True))
            top1_idx = np.argmax(probs, axis=1)
            for row_i, cls_i in enumerate(top1_idx):
                c_i = int(cls_i)
                conf = float(probs[row_i, c_i])
                lbl = names.get(c_i, str(c_i)).strip().lower()
                results.append((lbl, conf))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return results, elapsed_ms, runner.backend_name


@dataclass
class PPETrackState:
    track_id: int
    first_frame: int
    last_frame: int
    last_poll_frame: int = -(10**9)
    last_event_ts: float = -(10**9)
    samples: Dict[str, deque] = field(default_factory=dict)
    status: Dict[str, str] = field(default_factory=lambda: {k: "pooling" for k in PPE_KEYS})
    scores: Dict[str, float] = field(default_factory=dict)
    best_score: float = -1.0
    best_person_crop: Optional[np.ndarray] = None
    best_face_crop: Optional[np.ndarray] = None
    last_crops: Dict[str, List[Tuple[np.ndarray, str, float]]] = field(default_factory=dict)
    last_raw: Dict[str, dict] = field(default_factory=dict)
    last_crop_frame: int = -1


class PPEStreamEvaluator:
    """Stateful per-stream 2-stage PPE pooling consensus evaluator & Stage 3 event logger."""

    def __init__(
        self,
        ppe_engine: PPEClassifierEngine,
        project_root: Path,
        config: Optional[PPEConfig] = None,
    ):
        self.ppe_engine = ppe_engine
        self.root = project_root
        self.config = config or PPEConfig.from_env()
        self.events_path = self.root / "outputs" / "ppe_violations.jsonl"
        self.snaps_dir = self.root / "outputs" / "ppe_captures"
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self.snaps_dir.mkdir(parents=True, exist_ok=True)
        self.tracks: Dict[int, PPETrackState] = {}
        self.lock = threading.RLock()

    def reset(self) -> None:
        with self.lock:
            self.tracks.clear()

    def _post_webhook_async(self, url: str, payload: dict) -> None:
        def _send() -> None:
            try:
                requests.post(url, json=payload, timeout=5)
            except Exception as exc:
                log.warning("PPE webhook failed (%s): %s", url, exc)

        threading.Thread(target=_send, daemon=True).start()

    def _build_track_summary(self, st: PPETrackState, active_ppe: Tuple[str, ...]) -> dict:
        status_map: Dict[str, str] = {}
        scores_map: Dict[str, float] = {}
        raw_map: Dict[str, dict] = {}
        violated_ppe: Dict[str, float] = {}
        sample_counts: Dict[str, int] = {}

        for k in PPE_KEYS:
            cnt = len(st.samples.get(k) or ())
            sample_counts[k] = cnt
            if k not in active_ppe:
                status_map[k] = "disabled"
                scores_map[k] = 0.0
                continue
            verdict = st.status.get(k, "pooling")
            score = float(st.scores.get(k, 0.0))
            if verdict == "pooling" and st.last_crop_frame >= 0 and k not in st.last_crops and cnt == 0:
                status_map[k] = "na"
            else:
                status_map[k] = verdict
            scores_map[k] = round(score, 3)
            if k in st.last_raw:
                raw_map[k] = dict(st.last_raw[k])
            if verdict in ("violation", "improper"):
                violated_ppe[k] = round(score, 3)

        ov = overall_status_for(status_map, active_ppe)
        violated_keys = [k for k in active_ppe if k in violated_ppe]
        primary_key = None
        if violated_keys:
            with_crop = [k for k in violated_keys if st.last_crops.get(k)]
            if with_crop:
                primary_key = max(with_crop, key=lambda k: violated_ppe.get(k, 0.0))
            else:
                primary_key = max(violated_keys, key=lambda k: violated_ppe.get(k, 0.0))

        return {
            "track_id": st.track_id,
            "overall_status": ov,
            "is_violation": ov in ("violation", "improper"),
            "ppe_status": status_map,
            "ppe_scores": scores_map,
            "ppe_raw": raw_map,
            "sample_counts": sample_counts,
            "pool_size": self.config.pool_size,
            "violated_ppe": violated_ppe,
            "violated_keys": violated_keys,
            "primary_violation_key": primary_key,
            "last_crops": {k: list(v) for k, v in st.last_crops.items()},
            "last_crop_frame": st.last_crop_frame,
        }

    def evaluate_frame(
        self,
        frame: np.ndarray,
        boxes: Sequence[Sequence[Any]],
        kps: Sequence[Any],
        frame_idx: int,
        ts_sec: float,
        cam_title: str,
        slot_id: int,
        enabled_ppe: Optional[Sequence[str]] = None,
        log_events: bool = True,
    ) -> dict:
        cfg = self.config
        active_ppe = sanitize_enabled_ppe(enabled_ppe, cfg.enabled_ppe)
        avail = set(self.ppe_engine.available_keys())
        cls_keys = tuple(k for k in active_ppe if k in avail)

        t0 = time.perf_counter()
        active_entries: List[Tuple[int, Tuple[float, float, float, float], Optional[Any]]] = []
        need_poll_indices: List[int] = []
        emitted_events: List[dict] = []

        with self.lock:
            for idx, b in enumerate(boxes):
                tid = b[5] if len(b) > 5 else None
                if tid is None:
                    continue
                tid_int = int(tid)
                pbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                kp = kps[idx] if idx < len(kps) else None

                if tid_int not in self.tracks:
                    self.tracks[tid_int] = PPETrackState(
                        track_id=tid_int,
                        first_frame=frame_idx,
                        last_frame=frame_idx,
                        samples={k: deque(maxlen=cfg.pool_size) for k in PPE_KEYS},
                    )
                st = self.tracks[tid_int]
                st.last_frame = frame_idx
                # Ensure all PPE keys have deques of current pool_size
                for k in PPE_KEYS:
                    if k not in st.samples:
                        st.samples[k] = deque(maxlen=cfg.pool_size)

                active_entries.append((tid_int, pbox, kp))
                still_pooling = any(len(st.samples[k]) < cfg.pool_size for k in cls_keys)
                due_repoll = (frame_idx - st.last_poll_frame) >= cfg.poll_interval
                if still_pooling or due_repoll:
                    need_poll_indices.append(len(active_entries) - 1)

            batch_crops: Dict[str, List[Tuple[int, np.ndarray]]] = {k: [] for k in cls_keys}
            for ai in need_poll_indices:
                tid_int, pbox, kp = active_entries[ai]
                st = self.tracks[tid_int]
                st.last_poll_frame = frame_idx
                st.last_crops = {}
                st.last_raw = {}
                st.last_crop_frame = frame_idx

                region_crops = extract_region_crops(frame, pbox, kp)
                pcrop = crop_box(frame, pbox, pad=0.05, min_px=24)
                if pcrop is not None:
                    qscore = sharpness(pcrop) * ((pbox[2] - pbox[0]) * (pbox[3] - pbox[1]))
                    if qscore > st.best_score:
                        st.best_score = qscore
                        st.best_person_crop = pcrop
                        if region_crops.get("mask") is not None:
                            st.best_face_crop = region_crops["mask"]

                for k in cls_keys:
                    c = region_crops.get(k)
                    if c is None:
                        continue
                    if isinstance(c, list):
                        for sub_c in c:
                            batch_crops[k].append((tid_int, sub_c))
                    else:
                        batch_crops[k].append((tid_int, c))

        ppe_backend = self.ppe_engine.active_backend
        cls_outputs: Dict[str, Tuple[List[Tuple[int, np.ndarray]], List[Tuple[str, float]], str]] = {}
        for k, items in batch_crops.items():
            if not items:
                continue
            imgs = [c for _, c in items]
            preds, _, used_be = self.ppe_engine.classify_batch(k, imgs)
            ppe_backend = used_be
            cls_outputs[k] = (items, preds, used_be)

        with self.lock:
            for k, (items, preds, _) in cls_outputs.items():
                if k in ("boots", "gloves"):
                    neg_lbl = "no_boots" if k == "boots" else "no_gloves"
                    per_tid: Dict[int, List[Tuple[str, float]]] = {}
                    per_tid_crops: Dict[int, List[Tuple[np.ndarray, str, float]]] = {}
                    for (tid_int, cimg), (lbl, conf) in zip(items, preds):
                        per_tid.setdefault(tid_int, []).append((lbl, conf))
                        per_tid_crops.setdefault(tid_int, []).append((cimg.copy(), lbl, conf))
                    for tid_int, res_list in per_tid.items():
                        st = self.tracks[tid_int]
                        bad = [r for r in res_list if r[0] == neg_lbl]
                        chosen = max(bad, key=lambda r: r[1]) if bad else min(res_list, key=lambda r: r[1])
                        st.samples[k].append(chosen)
                        st.last_crops[k] = per_tid_crops[tid_int]
                        st.last_raw[k] = {"label": chosen[0], "conf": round(float(chosen[1]), 3)}
                else:
                    for (tid_int, cimg), (lbl, conf) in zip(items, preds):
                        st = self.tracks[tid_int]
                        st.samples[k].append((lbl, conf))
                        st.last_crops[k] = [(cimg.copy(), lbl, conf)]
                        st.last_raw[k] = {"label": lbl, "conf": round(float(conf), 3)}

            for ai in need_poll_indices:
                tid_int, _, _ = active_entries[ai]
                st = self.tracks[tid_int]
                violated: Dict[str, float] = {}
                for k in cls_keys:
                    already_confirmed = st.status.get(k, "pooling") != "pooling"
                    verdict, score = compute_verdict(
                        st.samples[k],
                        k,
                        cfg.pool_size,
                        cfg.violation_ratio,
                        confirmed=already_confirmed,
                        repoll_window=cfg.repoll_window,
                    )
                    st.status[k] = verdict
                    st.scores[k] = score
                    if verdict in ("violation", "improper"):
                        violated[k] = score

                if log_events and violated and (ts_sec - st.last_event_ts) >= cfg.cooldown_sec:
                    st.last_event_ts = ts_sec
                    snap_prefix = f"s{slot_id}_t{tid_int}_f{frame_idx:06d}_{int(time.time() * 1000)}"
                    p_path = self.snaps_dir / f"{snap_prefix}_person.jpg"
                    f_path = self.snaps_dir / f"{snap_prefix}_face.jpg"
                    crop_paths: Dict[str, str] = {}
                    if st.best_person_crop is not None:
                        cv2.imwrite(str(p_path), st.best_person_crop)
                        crop_paths["person"] = f"/outputs/ppe_captures/{p_path.name}"
                    if st.best_face_crop is not None:
                        cv2.imwrite(str(f_path), st.best_face_crop)
                        crop_paths["face"] = f"/outputs/ppe_captures/{f_path.name}"

                    ov = overall_status_for(st.status, active_ppe)
                    event = {
                        "id": f"ev_{snap_prefix}",
                        "slot_id": slot_id,
                        "camera": cam_title,
                        "track_id": tid_int,
                        "frame_idx": frame_idx,
                        "timestamp_sec": round(ts_sec, 2),
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "time_str": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "pool_size": cfg.pool_size,
                        "overall_status": ov,
                        "violated_ppe": violated,
                        "status": {k: st.status.get(k, "pooling") for k in active_ppe},
                        "scores": {k: st.scores.get(k, 0.0) for k in active_ppe},
                        "crop_paths": crop_paths,
                    }
                    with _JSONL_LOCK:
                        with self.events_path.open("a", encoding="utf-8") as ef:
                            ef.write(json.dumps(event) + "\n")
                    emitted_events.append(event)
                    if cfg.webhook_url:
                        self._post_webhook_async(cfg.webhook_url, event)

            summaries = {tid_int: self._build_track_summary(self.tracks[tid_int], active_ppe) for tid_int, _, _ in active_entries}

        ppe_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "tracks": summaries,
            "ppe_ms": ppe_ms,
            "ppe_backend": ppe_backend,
            "events": emitted_events,
        }


def _short_violation_tag(ppe_key: str, status: str) -> str:
    if ppe_key == "mask" and status == "improper":
        return "IMPR MASK"
    return f"NO {ppe_key.upper()}"


def _flag_and_color_for_hud(
    ppe_key: str,
    verdict: str,
    sample_count: int = 0,
    pool_size: int = 19,
) -> Tuple[str, Tuple[int, int, int]]:
    if verdict == "compliant":
        return "ON", STATUS_COLORS_BGR["compliant"]
    if verdict == "improper":
        return "IMPR", STATUS_COLORS_BGR["improper"]
    if verdict == "violation":
        return "OFF", STATUS_COLORS_BGR["violation"]
    if verdict == "pooling" and sample_count > 0:
        return f"POOL {min(sample_count, pool_size)}/{pool_size}", STATUS_COLORS_BGR["pooling"]
    return "-", STATUS_COLORS_BGR["pooling"]


def draw_transparent_reticle(
    img: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color_bgr: Tuple[int, int, int],
) -> None:
    """Draw futuristic subtle outline + corner brackets + mid-edge ticks."""
    h, w = img.shape[:2]
    ix1, iy1 = max(1, min(w - 2, int(round(x1)))), max(1, min(h - 2, int(round(y1))))
    ix2, iy2 = max(ix1 + 2, min(w - 1, int(round(x2)))), max(iy1 + 2, min(h - 1, int(round(y2))))
    bw, bh = ix2 - ix1, iy2 - iy1

    # Subtle 1px box outline
    dim_col = (int(color_bgr[0] * 0.55), int(color_bgr[1] * 0.55), int(color_bgr[2] * 0.55))
    cv2.rectangle(img, (ix1, iy1), (ix2, iy2), dim_col, 1, cv2.LINE_AA)

    clen = max(10, min(28, int(min(bw, bh) * 0.18)))
    for px, py, dx, dy in (
        (ix1, iy1, 1, 1),
        (ix2, iy1, -1, 1),
        (ix1, iy2, 1, -1),
        (ix2, iy2, -1, -1),
    ):
        cv2.line(img, (px, py), (px + dx * clen, py), color_bgr, 2, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * clen), color_bgr, 2, cv2.LINE_AA)

    # Mid-edge ticks
    mx, my = (ix1 + ix2) // 2, (iy1 + iy2) // 2
    t = 4
    cv2.line(img, (mx, iy1), (mx, iy1 + t), color_bgr, 1, cv2.LINE_AA)
    cv2.line(img, (mx, iy2), (mx, iy2 - t), color_bgr, 1, cv2.LINE_AA)
    cv2.line(img, (ix1, my), (ix1 + t, my), color_bgr, 1, cv2.LINE_AA)
    cv2.line(img, (ix2, my), (ix2 - t, my), color_bgr, 1, cv2.LINE_AA)


def _draw_ppe_icon(
    img: np.ndarray,
    ppe_key: str,
    cx: int,
    cy: int,
    color_bgr: Tuple[int, int, int],
    badge_txt: Optional[str] = None,
    slash: bool = False,
) -> None:
    """Draw a compact vector PPE icon centered at (cx, cy)."""
    if ppe_key == "helmet":
        cv2.ellipse(img, (cx, cy + 2), (8, 7), 0, 180, 360, color_bgr, 2, cv2.LINE_AA)
        cv2.line(img, (cx - 10, cy + 2), (cx + 10, cy + 2), color_bgr, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy - 6), (cx, cy - 2), color_bgr, 2, cv2.LINE_AA)
    elif ppe_key == "mask":
        pts = np.array([[cx - 7, cy - 3], [cx + 7, cy - 3], [cx + 5, cy + 5], [cx, cy + 7], [cx - 5, cy + 5]], dtype=np.int32)
        cv2.polylines(img, [pts], True, color_bgr, 2, cv2.LINE_AA)
        cv2.line(img, (cx - 10, cy - 2), (cx - 7, cy - 2), color_bgr, 1, cv2.LINE_AA)
        cv2.line(img, (cx + 7, cy - 2), (cx + 10, cy - 2), color_bgr, 1, cv2.LINE_AA)
    elif ppe_key == "vest":
        pts = np.array([
            [cx - 6, cy - 7], [cx - 2, cy - 7], [cx, cy - 2], [cx + 2, cy - 7],
            [cx + 6, cy - 7], [cx + 8, cy + 7], [cx - 8, cy + 7],
        ], dtype=np.int32)
        cv2.polylines(img, [pts], True, color_bgr, 2, cv2.LINE_AA)
        cv2.line(img, (cx - 6, cy + 2), (cx + 6, cy + 2), color_bgr, 1, cv2.LINE_AA)
    elif ppe_key == "gloves":
        cv2.rectangle(img, (cx - 6, cy - 1), (cx + 5, cy + 7), color_bgr, 2, cv2.LINE_AA)
        for fx in (-5, -2, 1, 4):
            cv2.line(img, (cx + fx, cy - 1), (cx + fx, cy - 6), color_bgr, 2, cv2.LINE_AA)
    elif ppe_key == "boots":
        pts = np.array([
            [cx - 6, cy - 6], [cx, cy - 6], [cx, cy + 1],
            [cx + 8, cy + 2], [cx + 8, cy + 6], [cx - 6, cy + 6],
        ], dtype=np.int32)
        cv2.polylines(img, [pts], True, color_bgr, 2, cv2.LINE_AA)
    elif ppe_key == "harness":
        cv2.line(img, (cx - 6, cy - 7), (cx + 6, cy + 7), color_bgr, 2, cv2.LINE_AA)
        cv2.line(img, (cx + 6, cy - 7), (cx - 6, cy + 7), color_bgr, 2, cv2.LINE_AA)
        cv2.line(img, (cx - 7, cy + 2), (cx + 7, cy + 2), color_bgr, 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy - 1), 2, color_bgr, 1, cv2.LINE_AA)

    if slash:
        cv2.line(img, (cx - 9, cy + 8), (cx + 9, cy - 8), STATUS_COLORS_BGR["violation"], 2, cv2.LINE_AA)
    if badge_txt:
        cv2.putText(img, badge_txt, (cx - 3, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color_bgr, 1, cv2.LINE_AA)


def _draw_person_skeleton(
    frame: np.ndarray,
    pts: Sequence[Sequence[float]],
    kp_conf_thresh: float = 0.25,
) -> None:
    from web.engine import COCO_SKELETON

    for a, b_idx in COCO_SKELETON:
        if a < len(pts) and b_idx < len(pts):
            pa, pb = pts[a], pts[b_idx]
            if pa[2] >= kp_conf_thresh and pb[2] >= kp_conf_thresh:
                cv2.line(
                    frame,
                    (int(round(pa[0])), int(round(pa[1]))),
                    (int(round(pb[0])), int(round(pb[1]))),
                    (56, 189, 248),
                    2,
                    cv2.LINE_AA,
                )
    for px, py, pc in pts:
        if pc >= kp_conf_thresh:
            cv2.circle(frame, (int(round(px)), int(round(py))), 3, (250, 204, 21), -1, cv2.LINE_AA)


def draw_ppe_hud_overlay(
    frame: np.ndarray,
    boxes: Sequence[Sequence[Any]],
    track_ppe_map: Optional[Dict[int, dict]] = None,
    enabled_ppe: Sequence[str] = PPE_KEYS,
    keypoints: Optional[Sequence[Any]] = None,
    draw_skeleton: bool = False,
    hud_style: str = "text",
    kp_conf_thresh: float = 0.25,
) -> np.ndarray:
    """Draw transparent corner reticle + dark-glass floating Text or Icons HUD card per person."""
    h_img, w_img = frame.shape[:2]
    tmap = track_ppe_map or {}
    kps_list = list(keypoints) if keypoints else []
    active_ppe = sanitize_enabled_ppe(enabled_ppe, PPE_KEYS)
    hud_order = tuple(k for k in ("helmet", "vest", "mask", "gloves", "boots", "harness") if k in active_ppe)
    info_bgr = (248, 189, 56)  # cyan-blue BGR
    font = cv2.FONT_HERSHEY_SIMPLEX
    style = "icons" if str(hud_style).strip().lower() == "icons" else "text"

    for idx, b in enumerate(boxes):
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        tid = b[5] if len(b) > 5 else None
        tinfo = tmap.get(int(tid)) if tid is not None else None
        ov = (tinfo or {}).get("overall_status", "pooling")
        st_map = (tinfo or {}).get("ppe_status") or {}
        cnt_map = (tinfo or {}).get("sample_counts") or {}
        pool_sz = int((tinfo or {}).get("pool_size") or 19)
        dwell_sec = float((tinfo or {}).get("dwell_sec") or 0.0)
        theme_bgr = STATUS_COLORS_BGR.get(ov, STATUS_COLORS_BGR["pooling"])

        draw_transparent_reticle(frame, x1, y1, x2, y2, theme_bgr)
        if draw_skeleton and idx < len(kps_list) and kps_list[idx] is not None and len(kps_list[idx]) > 0:
            _draw_person_skeleton(frame, kps_list[idx], kp_conf_thresh=kp_conf_thresh)

        cx = int(round((x1 + x2) * 0.5))
        id_str = f"#{tid}" if tid is not None else "person"

        if style == "icons":
            if not hud_order:
                continue
            slot_w = 28
            pad_x, pad_y = 8, 6
            max_cnt = max((int(cnt_map.get(k, 0)) for k in hud_order), default=0)
            hdr_txt = f"ID {id_str}" + (f" POOL {min(max_cnt, pool_sz)}/{pool_sz}" if ov == "pooling" and max_cnt > 0 else f" {int(round(dwell_sec))}s")
            hdr_w = cv2.getTextSize(hdr_txt, font, 0.36, 1)[0][0]
            card_w = max(pad_x * 2 + slot_w * len(hud_order), pad_x * 2 + hdr_w + 6)
            card_h = pad_y * 2 + 14 + 32
            bx1 = max(6, min(w_img - card_w - 6, cx - card_w // 2))
            by2 = int(round(y1)) - 8
            by1 = max(6, by2 - card_h)
            by2 = min(h_img - 6, by1 + card_h)
            if by2 - by1 < 30 or bx1 + card_w >= w_img:
                continue

            roi = frame[by1:by2, bx1 : bx1 + card_w]
            dark = np.full_like(roi, (18, 23, 35), dtype=np.uint8)
            cv2.addWeighted(dark, 0.74, roi, 0.26, 0, roi)
            cv2.rectangle(frame, (bx1, by1), (bx1 + card_w, by2), theme_bgr, 1, cv2.LINE_AA)
            if by2 < int(round(y1)):
                cv2.line(frame, (max(bx1, min(bx1 + card_w, cx)), by2), (max(bx1, min(bx1 + card_w, cx)), int(round(y1))), theme_bgr, 1, cv2.LINE_AA)

            cv2.putText(frame, hdr_txt, (bx1 + pad_x, by1 + pad_y + 9), font, 0.36, (226, 232, 240), 1, cv2.LINE_AA)
            icy = by1 + pad_y + 27
            total_slots_w = slot_w * len(hud_order)
            slot_x0 = bx1 + max(pad_x, (card_w - total_slots_w) // 2)
            for si, k in enumerate(hud_order):
                icx = slot_x0 + si * slot_w + slot_w // 2
                v = st_map.get(k, "pooling")
                flag, col = _flag_and_color_for_hud(k, v, int(cnt_map.get(k, 0)), pool_sz)
                badge = "-" if flag.startswith("POOL") or flag == "-" else ("!" if flag == "IMPR" else None)
                _draw_ppe_icon(frame, k, icx, icy, col, badge_txt=badge, slash=(flag == "OFF"))
            continue

        # Text HUD card (compact scale on <= 420px frames so 8 rows fit comfortably)
        compact = h_img < 460
        scale = 0.35 if compact else 0.42
        row_h = 13 if compact else 16
        pad_x, pad_y = (6, 4) if compact else (8, 6)
        lbl_map = {
            "helmet": "HELMET ",
            "vest": "VEST   ",
            "mask": "MASK   ",
            "gloves": "GLOVES ",
            "boots": "BOOTS  ",
            "harness": "HARNESS",
        }
        rows: List[Tuple[str, Tuple[int, int, int]]] = [(f"ID     : {id_str}", info_bgr)]
        for k in hud_order:
            flag, col = _flag_and_color_for_hud(k, st_map.get(k, "pooling"), int(cnt_map.get(k, 0)), pool_sz)
            rows.append((f"{lbl_map[k]}: {flag}", col))
        rows.append((f"TIME   : {int(round(dwell_sec))}s", info_bgr))

        max_tw = max(cv2.getTextSize(r[0], font, scale, 1)[0][0] for r in rows)
        card_w = pad_x * 2 + 12 + max_tw + 6
        card_h = pad_y * 2 + row_h * len(rows)
        bx1 = max(6, min(w_img - card_w - 6, cx - card_w // 2))
        by2 = int(round(y1)) - 8
        by1 = max(6, by2 - card_h)
        by2 = min(h_img - 6, by1 + card_h)
        if by2 - by1 < 24 or bx1 + card_w >= w_img:
            continue

        roi = frame[by1:by2, bx1 : bx1 + card_w]
        dark = np.full_like(roi, (18, 23, 35), dtype=np.uint8)
        cv2.addWeighted(dark, 0.74, roi, 0.26, 0, roi)
        cv2.rectangle(frame, (bx1, by1), (bx1 + card_w, by2), theme_bgr, 1, cv2.LINE_AA)
        if by2 < int(round(y1)):
            conn_x = max(bx1, min(bx1 + card_w, cx))
            cv2.line(frame, (conn_x, by2), (conn_x, int(round(y1))), theme_bgr, 1, cv2.LINE_AA)

        for ridx, (txt, dot_bgr) in enumerate(rows):
            ry = by1 + pad_y + ridx * row_h + (row_h - 3)
            if ry > by2 - 2:
                break
            cv2.circle(frame, (bx1 + pad_x + 3, ry - 3), 3 if compact else 4, dot_bgr, -1, cv2.LINE_AA)
            cv2.putText(frame, txt, (bx1 + pad_x + 11, ry), font, scale, (241, 245, 249), 1, cv2.LINE_AA)

    return frame


def draw_ppe_minimal_overlay(
    frame: np.ndarray,
    boxes: Sequence[Sequence[Any]],
    track_ppe_map: Optional[Dict[int, dict]] = None,
    enabled_ppe: Sequence[str] = PPE_KEYS,
    keypoints: Optional[Sequence[Any]] = None,
    draw_skeleton: bool = False,
    kp_conf_thresh: float = 0.25,
    box_thickness: int = 2,
) -> np.ndarray:
    """Backward-compatible wrapper delegating to draw_ppe_hud_overlay(hud_style='text')."""
    return draw_ppe_hud_overlay(
        frame=frame,
        boxes=boxes,
        track_ppe_map=track_ppe_map,
        enabled_ppe=enabled_ppe,
        keypoints=keypoints,
        draw_skeleton=draw_skeleton,
        hud_style="text",
        kp_conf_thresh=kp_conf_thresh,
    )


def recompute_track_summary_for_rules(
    track_data: dict,
    enabled_ppe: Sequence[str] = PPE_KEYS,
    track_id: Optional[int] = None,
) -> dict:
    """Filter pre-processed 6-item PPE state by active rules at zero GPU cost."""
    active_ppe = sanitize_enabled_ppe(enabled_ppe, PPE_KEYS)
    raw_status = track_data.get("ppe_status") or {}
    raw_scores = track_data.get("ppe_scores") or {}
    raw_preds = track_data.get("ppe_raw") or {}
    raw_counts = track_data.get("sample_counts") or {}

    status_map: Dict[str, str] = {}
    scores_map: Dict[str, float] = {}
    violated_ppe: Dict[str, float] = {}
    for k in PPE_KEYS:
        if k not in active_ppe:
            status_map[k] = "disabled"
            scores_map[k] = 0.0
            continue
        verdict = str(raw_status.get(k, "pooling"))
        score = round(float(raw_scores.get(k, 0.0)), 3)
        status_map[k] = verdict
        scores_map[k] = score
        if verdict in ("violation", "improper"):
            violated_ppe[k] = score

    ov = overall_status_for(status_map, active_ppe)
    violated_keys = [k for k in active_ppe if k in violated_ppe]
    primary_key = max(violated_keys, key=lambda k: violated_ppe.get(k, 0.0)) if violated_keys else None
    tid = track_id if track_id is not None else track_data.get("track_id")

    return {
        "track_id": tid,
        "overall_status": ov,
        "is_violation": ov in ("violation", "improper"),
        "ppe_status": status_map,
        "ppe_scores": scores_map,
        "ppe_raw": {k: dict(v) for k, v in raw_preds.items() if k in active_ppe},
        "sample_counts": dict(raw_counts),
        "pool_size": int(track_data.get("pool_size") or 19),
        "violated_ppe": violated_ppe,
        "violated_keys": violated_keys,
        "primary_violation_key": primary_key,
    }


def emit_preprocessed_violation_event(
    project_root: Path,
    frame: np.ndarray,
    box: Sequence[Any],
    kps: Optional[Sequence[Sequence[float]]],
    ppe_info: dict,
    frame_idx: int,
    ts_sec: float,
    cam_title: str,
    slot_id: int,
    webhook_url: str = "",
) -> dict:
    """Append a Stage 3 violation event to outputs/ppe_violations.jsonl during pre-processed playback."""
    snaps_dir = project_root / "outputs" / "ppe_captures"
    events_path = project_root / "outputs" / "ppe_violations.jsonl"
    snaps_dir.mkdir(parents=True, exist_ok=True)
    events_path.parent.mkdir(parents=True, exist_ok=True)

    tid = ppe_info.get("track_id")
    snap_prefix = f"s{slot_id}_t{tid}_f{frame_idx:06d}_{int(time.time() * 1000)}"
    pbox = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    pcrop = crop_box(frame, pbox, pad=0.05, min_px=24)
    region = extract_region_crops(frame, pbox, kps)

    crop_paths: Dict[str, str] = {}
    if pcrop is not None:
        p_path = snaps_dir / f"{snap_prefix}_person.jpg"
        if cv2.imwrite(str(p_path), pcrop):
            crop_paths["person"] = f"/outputs/ppe_captures/{p_path.name}"
    fcrop = region.get("mask")
    if fcrop is not None:
        f_path = snaps_dir / f"{snap_prefix}_face.jpg"
        if cv2.imwrite(str(f_path), fcrop):
            crop_paths["face"] = f"/outputs/ppe_captures/{f_path.name}"

    event = {
        "id": f"ev_{snap_prefix}",
        "slot_id": slot_id,
        "camera": cam_title,
        "track_id": tid,
        "frame_idx": frame_idx,
        "timestamp_sec": round(float(ts_sec), 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "time_str": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pool_size": int(ppe_info.get("pool_size") or 19),
        "overall_status": ppe_info.get("overall_status", "violation"),
        "violated_ppe": dict(ppe_info.get("violated_ppe") or {}),
        "status": dict(ppe_info.get("ppe_status") or {}),
        "scores": dict(ppe_info.get("ppe_scores") or {}),
        "crop_paths": crop_paths,
    }
    with _JSONL_LOCK:
        with events_path.open("a", encoding="utf-8") as ef:
            ef.write(json.dumps(event) + "\n")

    if webhook_url:
        def _send() -> None:
            try:
                requests.post(webhook_url, json=event, timeout=5)
            except Exception as exc:
                log.warning("PPE webhook failed (%s): %s", webhook_url, exc)
        threading.Thread(target=_send, daemon=True).start()
    return event


def _resize_max_dim_local(frame: np.ndarray, max_dim: int = 960) -> np.ndarray:
    h, w = frame.shape[:2]
    m = max(h, w)
    if m > max_dim:
        scale = float(max_dim) / float(m)
        return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
    return frame


def preprocess_video_ppe(
    video_path: Path,
    video_key: str,
    engine: Any,
    ppe_engine: PPEClassifierEngine,
    det_cache: Any,
    model_name: str,
    tracker_enabled: bool = True,
    tracker_type: str = "bytetrack",
    conf_threshold: float = 0.35,
    config: Optional[PPEConfig] = None,
    progress_cb=None,
    stop_event: Optional[threading.Event] = None,
) -> dict:
    """Offline 2-stage PPE pass over a local video file; stores Stage 1 + 6-item PPE verdicts in det_cache."""
    from web.tracker import PersonTracker

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cfg = config or PPEConfig.from_env()
    be = engine.backend_for_model(model_name, True)
    fp = det_cache.make_model_fingerprint(
        model_name=model_name,
        pose_enabled=True,
        tracker_enabled=tracker_enabled,
        tracker_type=tracker_type,
        conf_threshold=conf_threshold,
        runtime_backend=be,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for preprocessing: {video_path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if raw_fps < 5.0 or raw_fps > 60.0:
        raw_fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    tracker = PersonTracker(tracker_type=tracker_type, enabled=tracker_enabled)
    ppe_eval = PPEStreamEvaluator(ppe_engine, engine.root, config=cfg)

    frames_out: Dict[int, dict] = {}
    unique_tracks: set = set()
    violated_tracks: set = set()
    frame_idx = 0
    t0 = time.perf_counter()
    cancelled = False

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                break
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                break

            frame = _resize_max_dim_local(raw_frame, 960)
            ts_sec = float(frame_idx) / raw_fps
            res = engine.infer(frame, model_name=model_name, pose=True, conf_thresh=conf_threshold)
            boxes = res["boxes"]
            kps = res["keypoints"]
            boxes, kps = tracker.update(boxes, kps, frame)

            ppe_res = ppe_eval.evaluate_frame(
                frame,
                boxes,
                kps,
                frame_idx=frame_idx,
                ts_sec=ts_sec,
                cam_title=video_path.name,
                slot_id=0,
                enabled_ppe=PPE_KEYS,
                log_events=False,
            )

            ppe_tracks_compact: Dict[str, dict] = {}
            for tid, info in ppe_res["tracks"].items():
                unique_tracks.add(int(tid))
                if info.get("is_violation"):
                    violated_tracks.add(int(tid))
                ppe_tracks_compact[str(tid)] = {
                    "ppe_status": info["ppe_status"],
                    "ppe_scores": info["ppe_scores"],
                    "ppe_raw": info["ppe_raw"],
                    "sample_counts": info["sample_counts"],
                    "pool_size": info["pool_size"],
                }

            frames_out[frame_idx] = {
                "frame_idx": frame_idx,
                "det_ms": res["det_ms"],
                "pose_ms": res["pose_ms"],
                "ppe_ms": ppe_res["ppe_ms"],
                "inference_ms": round(float(res["det_ms"]) + float(res["pose_ms"]) + float(ppe_res["ppe_ms"]), 2),
                "boxes": boxes,
                "keypoints": kps,
                "ppe_tracks": ppe_tracks_compact,
            }

            frame_idx += 1
            if progress_cb is not None and (frame_idx == 1 or frame_idx % 10 == 0 or (total_frames and frame_idx >= total_frames)):
                pct = round(min(100.0, (frame_idx / total_frames) * 100.0), 1) if total_frames > 0 else 0.0
                progress_cb(frame_idx, total_frames, pct)
    finally:
        cap.release()

    if cancelled or not frames_out:
        return {
            "cancelled": cancelled,
            "video_key": video_key,
            "frames": frame_idx,
            "saved": False,
        }

    saved = det_cache.save(
        video_key,
        fp,
        frames_out,
        meta={
            "source": video_path.name,
            "total_frames": frame_idx,
            "fps": round(raw_fps, 2),
            "ppe_preprocessed": True,
            "ppe_backend": ppe_engine.active_backend,
            "ppe_config": cfg.to_dict(),
        },
    )
    elapsed = time.perf_counter() - t0
    cache_path = det_cache.path_for(video_key, fp)
    return {
        "cancelled": False,
        "video_key": video_key,
        "fingerprint": fp,
        "cache_file": str(cache_path),
        "cache_kb": round(cache_path.stat().st_size / 1024.0, 1) if cache_path.exists() else 0.0,
        "frames": frame_idx,
        "unique_tracks": len(unique_tracks),
        "violated_tracks": len(violated_tracks),
        "elapsed_sec": round(elapsed, 2),
        "fps": round(frame_idx / elapsed, 2) if elapsed > 0 else 0.0,
        "saved": saved,
    }

