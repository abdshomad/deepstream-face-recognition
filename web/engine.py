"""Person Detection & Pose Estimation Engine (YOLO26 + Roboflow RF-DETR).

Supports:
- Native TensorRT FP16 (.engine) primary runtime via tensorrt + PyTorch CUDA buffers
- Automatic onnxruntime-gpu (CUDAExecutionProvider) and CPU fallbacks
- Hardware profiles:
  - server: yolo26n, yolo26s, yolo26m (+ -pose), rf-detr-base (2-stage yolo26n-pose)
  - edge:   yolo26n, yolo26s (+ -pose), rf-detr-nano, rf-detr-small (unloads inactive engines)
- Person-only filtering (COCO class 0 for YOLO26, COCO class 1 for RF-DETR)
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch

log = logging.getLogger(__name__)

COCO_SKELETON: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

MODEL_SPECS: Dict[str, dict] = {
    "yolo26n": {
        "id": "yolo26n",
        "label": "YOLO26n",
        "family": "yolo26",
        "imgsz": 640,
        "pose_model": "yolo26n-pose",
        "native_pose": True,
        "description": "Ultralytics YOLO26 Nano (640x640, ultra-fast)",
    },
    "yolo26s": {
        "id": "yolo26s",
        "label": "YOLO26s",
        "family": "yolo26",
        "imgsz": 640,
        "pose_model": "yolo26s-pose",
        "native_pose": True,
        "description": "Ultralytics YOLO26 Small (640x640, balanced)",
    },
    "yolo26m": {
        "id": "yolo26m",
        "label": "YOLO26m",
        "family": "yolo26",
        "imgsz": 640,
        "pose_model": "yolo26m-pose",
        "native_pose": True,
        "description": "Ultralytics YOLO26 Medium (640x640, high accuracy)",
    },
    "rf-detr-nano": {
        "id": "rf-detr-nano",
        "label": "RF-DETR Nano",
        "family": "rfdetr",
        "imgsz": 384,
        "pose_model": "yolo26n-pose",
        "native_pose": False,
        "description": "Roboflow RF-DETR Nano (384x384, edge transformer)",
    },
    "rf-detr-small": {
        "id": "rf-detr-small",
        "label": "RF-DETR Small",
        "family": "rfdetr",
        "imgsz": 512,
        "pose_model": "yolo26n-pose",
        "native_pose": False,
        "description": "Roboflow RF-DETR Small (512x512, edge transformer)",
    },
    "rf-detr-base": {
        "id": "rf-detr-base",
        "label": "RF-DETR Base",
        "family": "rfdetr",
        "imgsz": 560,
        "pose_model": "yolo26n-pose",
        "native_pose": False,
        "description": "Roboflow RF-DETR Base (560x560, server transformer)",
    },
}

INTERNAL_POSE_MODELS: Dict[str, dict] = {
    "yolo26n-pose": {"id": "yolo26n-pose", "family": "yolo26_pose", "imgsz": 640},
    "yolo26s-pose": {"id": "yolo26s-pose", "family": "yolo26_pose", "imgsz": 640},
    "yolo26m-pose": {"id": "yolo26m-pose", "family": "yolo26_pose", "imgsz": 640},
}

PROFILE_MODELS: Dict[str, List[str]] = {
    "server": ["yolo26n", "yolo26s", "yolo26m", "rf-detr-base"],
    "edge": ["yolo26n", "yolo26s", "rf-detr-nano", "rf-detr-small"],
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _try_load_tensorrt():
    """Preload TensorRT 10.x shared libraries and return the tensorrt module if available."""
    spec = importlib.util.find_spec("tensorrt_libs")
    if spec and spec.submodule_search_locations:
        lib_dir = Path(next(iter(spec.submodule_search_locations)))
        for lib_name in (
            "libnvinfer_builder_resource.so.10",
            "libnvinfer.so.10",
            "libnvinfer_plugin.so.10",
            "libnvonnxparser.so.10",
        ):
            cand = lib_dir / lib_name
            if not cand.exists():
                matches = sorted(lib_dir.glob(f"{lib_name}*"))
                cand = matches[0] if matches else cand
            if cand.exists():
                try:
                    ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
    for mod_name in ("tensorrt", "tensorrt_bindings"):
        try:
            mod = __import__(mod_name)
            if hasattr(mod, "Runtime") and hasattr(mod, "Deserialize"):
                return mod
            if hasattr(mod, "Runtime"):
                return mod
        except ImportError:
            continue
    return None


def _trt_dtype_to_torch(trt_mod: Any, dt: Any) -> torch.dtype:
    mapping = {
        trt_mod.float32: torch.float32,
        trt_mod.float16: torch.float16,
        trt_mod.int32: torch.int32,
        trt_mod.int64: torch.int64,
        trt_mod.int8: torch.int8,
        trt_mod.bool: torch.bool,
    }
    if hasattr(trt_mod, "bfloat16"):
        mapping[trt_mod.bfloat16] = torch.bfloat16
    return mapping.get(dt, torch.float32)


class _TrtRunner:
    """Native TensorRT FP16 inference runner backed by PyTorch CUDA tensors."""

    backend_name = "TensorRT FP16"

    def __init__(self, trt_mod: Any, engine_path: Path):
        self._trt = trt_mod
        self.engine_path = engine_path
        self._logger = trt_mod.Logger(trt_mod.Logger.ERROR)
        self._runtime = trt_mod.Runtime(self._logger)
        with open(engine_path, "rb") as f:
            self._engine = self._runtime.deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self._context = self._engine.create_execution_context()
        self._lock = threading.Lock()
        self._input_names: List[str] = []
        self._output_names: List[str] = []
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            if mode == trt_mod.TensorIOMode.INPUT:
                self._input_names.append(name)
            else:
                self._output_names.append(name)

    def run(self, inp: np.ndarray) -> List[np.ndarray]:
        with self._lock:
            in_name = self._input_names[0]
            in_dtype = _trt_dtype_to_torch(self._trt, self._engine.get_tensor_dtype(in_name))
            in_tensor = torch.from_numpy(np.ascontiguousarray(inp)).to(
                device="cuda", dtype=in_dtype
            )
            self._context.set_input_shape(in_name, tuple(in_tensor.shape))
            self._context.set_tensor_address(in_name, int(in_tensor.data_ptr()))

            out_tensors: List[torch.Tensor] = []
            for out_name in self._output_names:
                shape = tuple(self._context.get_tensor_shape(out_name))
                out_dtype = _trt_dtype_to_torch(
                    self._trt, self._engine.get_tensor_dtype(out_name)
                )
                t = torch.empty(shape, device="cuda", dtype=out_dtype)
                self._context.set_tensor_address(out_name, int(t.data_ptr()))
                out_tensors.append(t)

            stream = torch.cuda.current_stream()
            ok = self._context.execute_async_v3(stream.cuda_stream)
            if not ok:
                raise RuntimeError(f"TensorRT execute_async_v3 failed for {self.engine_path.name}")
            stream.synchronize()
            return [t.detach().float().cpu().numpy() for t in out_tensors]


class _OrtRunner:
    """ONNX Runtime runner preferring CUDAExecutionProvider, falling back to CPUExecutionProvider."""

    def __init__(self, onnx_path: Path, cuda_providers: List[Any]):
        self.onnx_path = onnx_path
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(
            str(onnx_path), sess_options=sess_opts, providers=cuda_providers
        )
        self._input_name = self._sess.get_inputs()[0].name
        try:
            bdim = self._sess.get_inputs()[0].shape[0]
            self._static_batch1 = isinstance(bdim, int) and bdim == 1
        except Exception:
            self._static_batch1 = False
        self.backend_name = (
            "ORT CUDA" if "CUDAExecutionProvider" in self._sess.get_providers() else "CPU"
        )
        self._lock = threading.Lock()

    def run(self, inp: np.ndarray) -> List[np.ndarray]:
        arr = np.ascontiguousarray(inp, dtype=np.float32)
        with self._lock:
            if self._static_batch1 and arr.shape[0] > 1:
                chunks = [
                    self._sess.run(None, {self._input_name: arr[i : i + 1]})
                    for i in range(arr.shape[0])
                ]
                return [
                    np.concatenate([c[o_idx] for c in chunks], axis=0)
                    for o_idx in range(len(chunks[0]))
                ]
            return self._sess.run(None, {self._input_name: arr})


def letterbox(
    bgr_img: np.ndarray, target_size: int = 640
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize BGR image preserving aspect ratio and pad into (target_size, target_size)."""
    h, w = bgr_img.shape[:2]
    scale = min(float(target_size) / max(1, h), float(target_size) / max(1, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(bgr_img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw = (target_size - nw) * 0.5
    dh = (target_size - nh) * 0.5
    top = int(round(dh - 0.1))
    bottom = target_size - nh - top
    left = int(round(dw - 0.1))
    right = target_size - nw - left
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, scale, (float(left), float(top))


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> List[int]:
    if len(boxes) == 0:
        return []
    xywh = np.column_stack(
        [boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]]
    ).tolist()
    idxs = cv2.dnn.NMSBoxes(xywh, scores.tolist(), score_threshold=0.0, nms_threshold=iou_thresh)
    if len(idxs) == 0:
        return []
    return [int(i) for i in np.asarray(idxs).reshape(-1)]


def map_crop_keypoints_to_frame(
    crop_kps: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    scale: float,
    pad: Tuple[float, float],
    frame_w: int,
    frame_h: int,
) -> List[List[float]]:
    """Map (17, 3) letterboxed crop keypoints back to full-frame pixel coordinates."""
    cx1, cy1, _, _ = crop_box
    left, top = pad
    pts: List[List[float]] = []
    for k in range(crop_kps.shape[0]):
        kx = max(0.0, min(float(frame_w), (float(crop_kps[k, 0]) - left) / scale + cx1))
        ky = max(0.0, min(float(frame_h), (float(crop_kps[k, 1]) - top) / scale + cy1))
        kc = float(crop_kps[k, 2])
        pts.append([round(kx, 2), round(ky, 2), round(kc, 4)])
    return pts


def draw_detections(
    frame: np.ndarray,
    boxes: Sequence[Sequence[Any]],
    keypoints: Optional[Sequence[Any]] = None,
    color: Tuple[int, int, int] = (46, 204, 113),
    kp_color: Tuple[int, int, int] = (56, 189, 248),
    label_prefix: str = "",
    draw_skeleton: bool = True,
    kp_conf_thresh: float = 0.25,
    box_thickness: int = 2,
) -> np.ndarray:
    """Draw person bounding boxes, optional track IDs, and 17-point COCO skeletons onto frame."""
    fh, fw = frame.shape[:2]
    kps_list = list(keypoints) if keypoints else []

    for idx, b in enumerate(boxes):
        x1, y1, x2, y2 = int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3]))
        conf = float(b[4]) if len(b) > 4 else 0.0
        tid = b[5] if len(b) > 5 else None
        x1, y1 = max(0, min(fw - 1, x1)), max(0, min(fh - 1, y1))
        x2, y2 = max(0, min(fw - 1, x2)), max(0, min(fh - 1, y2))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)
        id_tag = f"#{tid} " if tid is not None else ""
        tag = f"{label_prefix}{id_tag}person {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(frame, (x1, max(0, ty - th - 6)), (min(fw, x1 + tw + 8), ty), color, -1)
        cv2.putText(
            frame, tag, (x1 + 4, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 23, 42), 1, cv2.LINE_AA
        )

        if draw_skeleton and idx < len(kps_list) and kps_list[idx]:
            pts = kps_list[idx]
            for a, b_idx in COCO_SKELETON:
                if a < len(pts) and b_idx < len(pts):
                    pa, pb = pts[a], pts[b_idx]
                    if pa[2] >= kp_conf_thresh and pb[2] >= kp_conf_thresh:
                        cv2.line(
                            frame,
                            (int(round(pa[0])), int(round(pa[1]))),
                            (int(round(pb[0])), int(round(pb[1]))),
                            kp_color,
                            2,
                            cv2.LINE_AA,
                        )
            for px, py, pc in pts:
                if pc >= kp_conf_thresh:
                    cv2.circle(frame, (int(round(px)), int(round(py))), 3, (250, 204, 21), -1, cv2.LINE_AA)
    return frame


def render_pose_canvas(
    box: Sequence[float],
    keypoints: Optional[Sequence[Sequence[float]]],
    canvas_size: Tuple[int, int] = (160, 220),
    kp_conf_thresh: float = 0.25,
) -> np.ndarray:
    """Render an isolated 17-point COCO pose skeleton on a dark-navy canvas."""
    cw, ch = int(canvas_size[0]), int(canvas_size[1])
    canvas = np.full((ch, cw, 3), (42, 23, 15), dtype=np.uint8)  # #0F172A BGR

    # Subtle alignment grid
    for gx in (cw // 4, cw // 2, (3 * cw) // 4):
        cv2.line(canvas, (gx, 0), (gx, ch), (56, 33, 22), 1)
    for gy in (ch // 4, ch // 2, (3 * ch) // 4):
        cv2.line(canvas, (0, gy), (cw, gy), (56, 33, 22), 1)

    if keypoints is None or len(keypoints) < 17:
        cv2.putText(
            canvas, "No Pose", (max(8, cw // 2 - 34), ch // 2 + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1, cv2.LINE_AA,
        )
        return canvas

    kps = np.asarray(keypoints, dtype=np.float32)
    vis = kps[:, 2] >= kp_conf_thresh
    if not np.any(vis):
        cv2.putText(
            canvas, "No Pose", (max(8, cw // 2 - 34), ch // 2 + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1, cv2.LINE_AA,
        )
        return canvas

    # Fit person box + visible keypoints cleanly inside canvas with 14% margin
    pts_x = [float(kps[i, 0]) for i in range(17) if vis[i]]
    pts_y = [float(kps[i, 1]) for i in range(17) if vis[i]]
    if box is not None and len(box) >= 4:
        min_x = min(float(box[0]), min(pts_x))
        max_x = max(float(box[2]), max(pts_x))
        min_y = min(float(box[1]), min(pts_y))
        max_y = max(float(box[3]), max(pts_y))
    else:
        min_x, max_x = min(pts_x), max(pts_x)
        min_y, max_y = min(pts_y), max(pts_y)

    bw = max(8.0, max_x - min_x)
    bh = max(8.0, max_y - min_y)
    pad_frac = 0.14
    avail_w = cw * (1.0 - 2.0 * pad_frac)
    avail_h = ch * (1.0 - 2.0 * pad_frac)
    scale = min(avail_w / bw, avail_h / bh)
    ox = (cw - bw * scale) * 0.5
    oy = (ch - bh * scale) * 0.5

    mapped: List[Tuple[int, int, bool]] = []
    for k in range(17):
        mx = int(round((float(kps[k, 0]) - min_x) * scale + ox))
        my = int(round((float(kps[k, 1]) - min_y) * scale + oy))
        mapped.append((mx, my, bool(vis[k])))

    # Color-coded COCO limbs (BGR): head=cyan, torso=emerald, left=amber, right=sky-blue
    for a, b_idx in COCO_SKELETON:
        xa, ya, va = mapped[a]
        xb, yb, vb = mapped[b_idx]
        if not (va and vb):
            continue
        if a <= 4 and b_idx <= 4:
            col = (238, 211, 34)
        elif a in (5, 6, 11, 12) and b_idx in (5, 6, 11, 12):
            col = (113, 204, 46)
        elif a % 2 == 1 or b_idx % 2 == 1:
            col = (11, 158, 245)
        else:
            col = (248, 189, 56)
        cv2.line(canvas, (xa, ya), (xb, yb), col, 2, cv2.LINE_AA)

    for mx, my, ok in mapped:
        if ok:
            cv2.circle(canvas, (mx, my), 3, (21, 204, 250), -1, cv2.LINE_AA)
            cv2.circle(canvas, (mx, my), 3, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas


class PersonDetectionEngine:
    """Unified Person Detection & Pose Estimation Engine with TensorRT FP16 + ORT fallback."""

    def __init__(self, project_root: Path):
        self.root = project_root
        self.models_dir = Path(
            os.getenv(
                "MODELS_DIR",
                str(self.root / "samples" / "models" / "person_detection"),
            )
        )
        raw_profile = os.getenv("PROFILE", "server").strip().lower()
        self.profile = raw_profile if raw_profile in PROFILE_MODELS else "server"
        self.use_trt_fp16 = os.getenv("TRT_FP16", "true").strip().lower() not in (
            "0", "false", "no", "off"
        )
        self.allowed_models: List[str] = list(PROFILE_MODELS[self.profile])
        self.lock = threading.RLock()

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass
        self._trt_mod = _try_load_tensorrt() if self.use_trt_fp16 else None
        self._cuda_available = torch.cuda.is_available()
        self.gpu_name = torch.cuda.get_device_name(0) if self._cuda_available else "CPU"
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
        self.active_backend = self._detect_best_backend()

        default_model = os.getenv("DEFAULT_MODEL", self.allowed_models[0]).strip()
        if default_model not in self.allowed_models:
            default_model = self.allowed_models[0]
        self.default_model = default_model

        # Pre-warm default model if present on disk
        try:
            if self._model_file_exists(self.default_model):
                self._get_runner(self.default_model)
        except Exception as exc:
            log.warning("Default model warmup skipped for %s: %s", self.default_model, exc)

    def _detect_best_backend(self) -> str:
        if self._trt_mod is not None and self._cuda_available:
            return "TensorRT FP16"
        if "CUDAExecutionProvider" in self.providers:
            return "ORT CUDA"
        return "CPU"

    def _model_file_exists(self, runtime_name: str) -> bool:
        return (self.models_dir / f"{runtime_name}.engine").exists() or (
            self.models_dir / f"{runtime_name}.onnx"
        ).exists()

    def available_models_info(self) -> List[dict]:
        out = []
        for mid in self.allowed_models:
            spec = MODEL_SPECS[mid]
            eng = self.models_dir / f"{mid}.engine"
            onnx_f = self.models_dir / f"{mid}.onnx"
            pose_m = spec["pose_model"]
            pose_ready = (self.models_dir / f"{pose_m}.engine").exists() or (
                self.models_dir / f"{pose_m}.onnx"
            ).exists()
            backend = "Unavailable"
            if eng.exists() and self._trt_mod is not None and self._cuda_available:
                backend = "TensorRT FP16"
            elif onnx_f.exists():
                backend = "ORT CUDA" if "CUDAExecutionProvider" in self.providers else "CPU"
            out.append(
                {
                    **spec,
                    "engine_ready": eng.exists(),
                    "onnx_ready": onnx_f.exists(),
                    "pose_ready": pose_ready,
                    "ready": eng.exists() or onnx_f.exists(),
                    "backend": backend,
                }
            )
        return out

    def is_ready(self) -> bool:
        return any(m["ready"] for m in self.available_models_info())

    def backend_for_model(self, model_name: str, pose_enabled: bool = False) -> str:
        if model_name not in MODEL_SPECS:
            return self.active_backend
        runtime_name = (
            MODEL_SPECS[model_name]["pose_model"]
            if pose_enabled and MODEL_SPECS[model_name]["native_pose"]
            else model_name
        )
        if (
            (self.models_dir / f"{runtime_name}.engine").exists()
            and self._trt_mod is not None
            and self._cuda_available
        ):
            return "TensorRT FP16"
        if (self.models_dir / f"{runtime_name}.onnx").exists():
            return "ORT CUDA" if "CUDAExecutionProvider" in self.providers else "CPU"
        return self.active_backend

    def _unload_inactive_locked(self, keep_names: Sequence[str]) -> None:
        if self.profile != "edge":
            return
        keep = set(keep_names)
        for name in [k for k in self._runners if k not in keep]:
            self._runners.pop(name, None)
        if self._cuda_available:
            torch.cuda.empty_cache()

    def _get_runner(self, runtime_name: str, keep_extra: Sequence[str] = ()) -> Any:
        with self.lock:
            if runtime_name in self._runners:
                return self._runners[runtime_name]
            self._unload_inactive_locked([runtime_name, *keep_extra])

            eng_path = self.models_dir / f"{runtime_name}.engine"
            onnx_path = self.models_dir / f"{runtime_name}.onnx"
            runner = None
            if eng_path.exists() and self._trt_mod is not None and self._cuda_available:
                try:
                    runner = _TrtRunner(self._trt_mod, eng_path)
                except Exception as exc:
                    log.warning("TRT load failed for %s (%s); falling back to ORT", eng_path.name, exc)
            if runner is None:
                if not onnx_path.exists():
                    raise FileNotFoundError(
                        f"Missing model weights for '{runtime_name}' in {self.models_dir}. "
                        f"Run: python3 scripts/export_models.py --models {runtime_name}"
                    )
                runner = _OrtRunner(onnx_path, self._cuda_providers)

            self._runners[runtime_name] = runner
            self.active_backend = runner.backend_name
            return runner

    def loaded_model_names(self) -> List[str]:
        with self.lock:
            return sorted(self._runners.keys())

    # -- inference ---------------------------------------------------------

    def infer(
        self,
        bgr_img: np.ndarray,
        model_name: str = "yolo26n",
        pose: bool = False,
        conf_thresh: float = 0.35,
    ) -> dict:
        if model_name not in MODEL_SPECS:
            raise ValueError(f"Unknown model '{model_name}'. Allowed: {self.allowed_models}")
        if model_name not in self.allowed_models:
            raise ValueError(
                f"Model '{model_name}' is not enabled under PROFILE={self.profile}: {self.allowed_models}"
            )

        spec = MODEL_SPECS[model_name]
        h, w = bgr_img.shape[:2]

        if spec["family"] == "yolo26":
            runtime_name = spec["pose_model"] if pose else model_name
            runner = self._get_runner(runtime_name)
            t0 = time.perf_counter()
            if pose:
                boxes, keypoints = self._infer_yolo26_pose_single(
                    runner, bgr_img, imgsz=spec["imgsz"], conf_thresh=conf_thresh
                )
                det_ms = (time.perf_counter() - t0) * 1000.0
                pose_ms = 0.0
            else:
                boxes = self._infer_yolo26_det(
                    runner, bgr_img, imgsz=spec["imgsz"], conf_thresh=conf_thresh
                )
                keypoints = []
                det_ms = (time.perf_counter() - t0) * 1000.0
                pose_ms = 0.0
            return {
                "boxes": boxes,
                "keypoints": keypoints,
                "det_ms": round(det_ms, 3),
                "pose_ms": round(pose_ms, 3),
                "inference_ms": round(det_ms + pose_ms, 3),
                "backend": runner.backend_name,
                "model_name": model_name,
            }

        # RF-DETR detection + optional 2-stage yolo26n-pose on person crops
        det_runner = self._get_runner(model_name, keep_extra=("yolo26n-pose",) if pose else ())
        t0 = time.perf_counter()
        boxes = self._infer_rfdetr(det_runner, bgr_img, imgsz=spec["imgsz"], conf_thresh=conf_thresh)
        det_ms = (time.perf_counter() - t0) * 1000.0

        pose_ms = 0.0
        keypoints: List[Any] = []
        backend = det_runner.backend_name
        if pose:
            pose_runner = self._get_runner("yolo26n-pose", keep_extra=(model_name,))
            t1 = time.perf_counter()
            keypoints = self._infer_two_stage_pose(pose_runner, bgr_img, boxes, w, h)
            pose_ms = (time.perf_counter() - t1) * 1000.0

        return {
            "boxes": boxes,
            "keypoints": keypoints,
            "det_ms": round(det_ms, 3),
            "pose_ms": round(pose_ms, 3),
            "inference_ms": round(det_ms + pose_ms, 3),
            "backend": backend,
            "model_name": model_name,
        }

    def _infer_yolo26_det(
        self, runner: Any, bgr_img: np.ndarray, imgsz: int, conf_thresh: float
    ) -> List[List[float]]:
        h, w = bgr_img.shape[:2]
        padded, scale, (left, top) = letterbox(bgr_img, imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None]
        out = runner.run(blob)[0]
        return self._decode_yolo26_det(out, w, h, scale, left, top, conf_thresh)

    @staticmethod
    def _decode_yolo26_det(
        out: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        left: float,
        top: float,
        conf_thresh: float,
    ) -> List[List[float]]:
        arr = out[0] if out.ndim == 3 else out
        # End-to-end NMS-free shape: (300, 6) -> [x1, y1, x2, y2, conf, cls]
        if arr.ndim == 2 and arr.shape[-1] == 6:
            mask = (arr[:, 4] >= conf_thresh) & (np.round(arr[:, 5]) == 0)
            kept = arr[mask]
            boxes: List[List[float]] = []
            for row in kept:
                x1 = max(0.0, min(float(orig_w), (float(row[0]) - left) / scale))
                y1 = max(0.0, min(float(orig_h), (float(row[1]) - top) / scale))
                x2 = max(0.0, min(float(orig_w), (float(row[2]) - left) / scale))
                y2 = max(0.0, min(float(orig_h), (float(row[3]) - top) / scale))
                if x2 > x1 + 2.0 and y2 > y1 + 2.0:
                    boxes.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2), round(float(row[4]), 4)])
            return boxes

        # Standard Ultralytics detection shape: (84, 8400) -> [cx, cy, bw, bh, cls0..cls79]
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T  # -> (8400, 84)
        person_scores = arr[:, 4]
        pos = np.where(person_scores >= conf_thresh)[0]
        if pos.size == 0:
            return []
        sub = arr[pos]
        sc = person_scores[pos].astype(np.float32)
        cx, cy, bw, bh = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
        xyxy = np.stack(
            [
                (cx - bw * 0.5 - left) / scale,
                (cy - bh * 0.5 - top) / scale,
                (cx + bw * 0.5 - left) / scale,
                (cy + bh * 0.5 - top) / scale,
            ],
            axis=1,
        ).astype(np.float32)
        xyxy[:, 0::2] = np.clip(xyxy[:, 0::2], 0.0, float(orig_w))
        xyxy[:, 1::2] = np.clip(xyxy[:, 1::2], 0.0, float(orig_h))
        keep = _nms_xyxy(xyxy, sc, iou_thresh=0.45)
        boxes = []
        for i in keep:
            x1, y1, x2, y2 = xyxy[i]
            if x2 > x1 + 2.0 and y2 > y1 + 2.0:
                boxes.append([round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2), round(float(sc[i]), 4)])
        return boxes

    def _infer_yolo26_pose_single(
        self, runner: Any, bgr_img: np.ndarray, imgsz: int, conf_thresh: float
    ) -> Tuple[List[List[float]], List[List[List[float]]]]:
        h, w = bgr_img.shape[:2]
        padded, scale, (left, top) = letterbox(bgr_img, imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None]
        out = runner.run(blob)[0]
        return self._decode_yolo26_pose(out[0] if out.ndim == 3 else out, w, h, scale, left, top, conf_thresh)

    @staticmethod
    def _decode_yolo26_pose(
        arr: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        left: float,
        top: float,
        conf_thresh: float,
    ) -> Tuple[List[List[float]], List[List[List[float]]]]:
        # End-to-end NMS-free pose shape: (300, 57) -> [x1, y1, x2, y2, conf, cls, 51 kps]
        if arr.ndim == 2 and arr.shape[-1] == 57:
            mask = (arr[:, 4] >= conf_thresh) & (np.round(arr[:, 5]) == 0)
            kept = arr[mask]
            boxes: List[List[float]] = []
            keypoints: List[List[List[float]]] = []
            for row in kept:
                x1 = max(0.0, min(float(orig_w), (float(row[0]) - left) / scale))
                y1 = max(0.0, min(float(orig_h), (float(row[1]) - top) / scale))
                x2 = max(0.0, min(float(orig_w), (float(row[2]) - left) / scale))
                y2 = max(0.0, min(float(orig_h), (float(row[3]) - top) / scale))
                if x2 <= x1 + 2.0 or y2 <= y1 + 2.0:
                    continue
                boxes.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2), round(float(row[4]), 4)])
                raw_kps = row[6:].reshape(17, 3)
                pts = []
                for k in range(17):
                    kx = max(0.0, min(float(orig_w), (float(raw_kps[k, 0]) - left) / scale))
                    ky = max(0.0, min(float(orig_h), (float(raw_kps[k, 1]) - top) / scale))
                    pts.append([round(kx, 2), round(ky, 2), round(float(raw_kps[k, 2]), 4)])
                keypoints.append(pts)
            return boxes, keypoints

        # Standard Ultralytics pose shape: (56, 8400) -> [cx, cy, bw, bh, conf, 51 kps]
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T  # -> (8400, 56)
        scores = arr[:, 4]
        pos = np.where(scores >= conf_thresh)[0]
        if pos.size == 0:
            return [], []
        sub = arr[pos]
        sc = scores[pos].astype(np.float32)
        cx, cy, bw, bh = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
        xyxy = np.stack(
            [
                (cx - bw * 0.5 - left) / scale,
                (cy - bh * 0.5 - top) / scale,
                (cx + bw * 0.5 - left) / scale,
                (cy + bh * 0.5 - top) / scale,
            ],
            axis=1,
        ).astype(np.float32)
        xyxy[:, 0::2] = np.clip(xyxy[:, 0::2], 0.0, float(orig_w))
        xyxy[:, 1::2] = np.clip(xyxy[:, 1::2], 0.0, float(orig_h))
        keep = _nms_xyxy(xyxy, sc, iou_thresh=0.45)
        boxes = []
        keypoints = []
        for i in keep:
            x1, y1, x2, y2 = xyxy[i]
            if x2 <= x1 + 2.0 or y2 <= y1 + 2.0:
                continue
            boxes.append([round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2), round(float(sc[i]), 4)])
            raw_kps = sub[i, 5:].reshape(17, 3)
            pts = []
            for k in range(17):
                kx = max(0.0, min(float(orig_w), (float(raw_kps[k, 0]) - left) / scale))
                ky = max(0.0, min(float(orig_h), (float(raw_kps[k, 1]) - top) / scale))
                pts.append([round(kx, 2), round(ky, 2), round(float(raw_kps[k, 2]), 4)])
            keypoints.append(pts)
        return boxes, keypoints

    def _infer_rfdetr(
        self, runner: Any, bgr_img: np.ndarray, imgsz: int, conf_thresh: float
    ) -> List[List[float]]:
        h, w = bgr_img.shape[:2]
        resized = cv2.resize(bgr_img, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = ((np.transpose(rgb, (2, 0, 1)) - _IMAGENET_MEAN) / _IMAGENET_STD)[None]
        outputs = runner.run(blob)

        # RF-DETR exports (boxes [1, Q, 4], logits [1, Q, C]); handle either order defensively
        out0, out1 = outputs[0], outputs[1]
        if out0.shape[-1] == 4:
            pred_boxes, pred_logits = out0[0], out1[0]
        else:
            pred_logits, pred_boxes = out0[0], out1[0]

        return self._decode_rfdetr_person(pred_boxes, pred_logits, w, h, conf_thresh)

    @staticmethod
    def _decode_rfdetr_person(
        pred_boxes: np.ndarray,
        pred_logits: np.ndarray,
        orig_w: int,
        orig_h: int,
        conf_thresh: float,
    ) -> List[List[float]]:
        # RF-DETR COCO models have 91 classes where index 1 is 'person' (0 is background/__unused__)
        num_cls = pred_logits.shape[-1]
        person_idx = 1 if num_cls >= 91 else 0
        # Also verify argmax class per query so a non-person class does not fire if another class scores higher
        probs = 1.0 / (1.0 + np.exp(-np.clip(pred_logits, -40.0, 40.0)))
        best_cls = np.argmax(probs, axis=-1)
        person_scores = probs[:, person_idx]
        keep_mask = (best_cls == person_idx) & (person_scores >= conf_thresh)
        idxs = np.where(keep_mask)[0]
        if idxs.size == 0:
            return []

        order = idxs[np.argsort(person_scores[idxs])[::-1]]
        boxes: List[List[float]] = []
        for q in order:
            cx, cy, bw, bh = pred_boxes[q]
            x1 = max(0.0, min(float(orig_w), float(cx - 0.5 * bw) * orig_w))
            y1 = max(0.0, min(float(orig_h), float(cy - 0.5 * bh) * orig_h))
            x2 = max(0.0, min(float(orig_w), float(cx + 0.5 * bw) * orig_w))
            y2 = max(0.0, min(float(orig_h), float(cy + 0.5 * bh) * orig_h))
            if x2 > x1 + 2.0 and y2 > y1 + 2.0:
                boxes.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2), round(float(person_scores[q]), 4)])
        return boxes

    def _infer_two_stage_pose(
        self,
        pose_runner: Any,
        bgr_img: np.ndarray,
        boxes: List[List[float]],
        frame_w: int,
        frame_h: int,
        pad_ratio: float = 0.15,
        pose_imgsz: int = 640,
        max_batch: int = 16,
    ) -> List[Optional[List[List[float]]]]:
        if not boxes:
            return []

        crop_metas = []
        crop_blobs = []
        for b in boxes:
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
            px, py = bw * pad_ratio, bh * pad_ratio
            cx1 = max(0, int(np.floor(x1 - px)))
            cy1 = max(0, int(np.floor(y1 - py)))
            cx2 = min(frame_w, int(np.ceil(x2 + px)))
            cy2 = min(frame_h, int(np.ceil(y2 + py)))
            crop = bgr_img[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                crop_metas.append(None)
                continue
            padded, scale, (left, top) = letterbox(crop, pose_imgsz)
            rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            crop_blobs.append(np.transpose(rgb, (2, 0, 1)))
            crop_metas.append((cx1, cy1, cx2 - cx1, cy2 - cy1, scale, left, top, (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)))

        if not crop_blobs:
            return [None] * len(boxes)

        batch_arr = np.stack(crop_blobs, axis=0).astype(np.float32)
        pose_outs: List[np.ndarray] = []
        for start in range(0, len(batch_arr), max_batch):
            out = pose_runner.run(batch_arr[start : start + max_batch])[0]
            for row in out:
                pose_outs.append(row)

        results: List[Optional[List[List[float]]]] = []
        out_cursor = 0
        for meta in crop_metas:
            if meta is None:
                results.append(None)
                continue
            cx1, cy1, cw, ch, scale, left, top, inner_box = meta
            raw_out = pose_outs[out_cursor]
            out_cursor += 1
            p_boxes, p_kps = self._decode_yolo26_pose(
                raw_out, cw, ch, scale, left, top, conf_thresh=0.15
            )
            if not p_boxes or not p_kps:
                results.append(None)
                continue

            # Pick pose candidate inside crop that best matches the inner RF-DETR person box
            best_idx = 0
            best_score = -1.0
            ix1, iy1, ix2, iy2 = inner_box
            i_area = max(1.0, (ix2 - ix1) * (iy2 - iy1))
            for pidx, pb in enumerate(p_boxes):
                xx1, yy1 = max(ix1, pb[0]), max(iy1, pb[1])
                xx2, yy2 = min(ix2, pb[2]), min(iy2, pb[3])
                inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                p_area = max(1.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                iou = inter / (i_area + p_area - inter) if (i_area + p_area - inter) > 0 else 0.0
                score = (iou + 0.1) * float(pb[4])
                if score > best_score:
                    best_score = score
                    best_idx = pidx

            chosen = np.asarray(p_kps[best_idx], dtype=np.float32)
            mapped: List[List[float]] = []
            for k in range(chosen.shape[0]):
                kx = max(0.0, min(float(frame_w), float(chosen[k, 0]) + cx1))
                ky = max(0.0, min(float(frame_h), float(chosen[k, 1]) + cy1))
                mapped.append([round(kx, 2), round(ky, 2), round(float(chosen[k, 2]), 4)])
            results.append(mapped)
        return results
