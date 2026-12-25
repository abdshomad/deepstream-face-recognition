import ctypes
import hashlib
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from web.recognizers import (
    RECOGNIZERS,
    detector_dir,
    download_adaface_ir101,
    download_glintr100,
    download_scrfd_10g,
    gallery_path,
    legacy_gallery_path,
    onnx_path,
)

log = logging.getLogger(__name__)

ARCFACE_REF_LANDMARKS = np.array(
    [
        [38.29459953 + 8.0, 51.69630051],
        [73.53179932 + 8.0, 51.50139999],
        [56.02519989 + 8.0, 71.73660278],
        [41.54930115 + 8.0, 92.3655014],
        [70.72990036 + 8.0, 92.20410156],
    ],
    dtype=np.float32,
)

STANDARD_ARCFACE_REF_LANDMARKS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(os.getenv(name, str(default)))))
    except ValueError:
        return default


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(os.getenv(name, str(default)))))
    except ValueError:
        return default


def _preload_tensorrt_libs() -> bool:
    """Preload TensorRT 10.x shared libraries from tensorrt_libs into global symbol space."""
    spec = importlib.util.find_spec("tensorrt_libs")
    if spec is None or not spec.submodule_search_locations:
        return False
    lib_dir = Path(next(iter(spec.submodule_search_locations)))
    if not lib_dir.is_dir():
        return False
    loaded = False
    for name in (
        "libnvinfer_builder_resource.so.10",
        "libnvinfer.so.10",
        "libnvinfer_plugin.so.10",
        "libnvonnxparser.so.10",
    ):
        cand = lib_dir / name
        if not cand.exists():
            matches = sorted(lib_dir.glob(f"{name}*"))
            cand = matches[0] if matches else cand
        if cand.exists():
            try:
                ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                if "libnvinfer.so" in name:
                    loaded = True
            except OSError:
                pass
    return loaded


class FaceRecognitionEngine:
    def __init__(self, project_root: Path):
        self.root = project_root
        det_root = detector_dir(self.root)
        self.detector_type = os.getenv("FR_DETECTOR", "scrfd").strip().lower()
        self._yolov7_path = det_root / "yolov7-tiny41-nms.onnx"
        self._scrfd_path = det_root / "det_10g.onnx"
        if self.detector_type == "scrfd" and self._scrfd_path.exists():
            self.det_path = self._scrfd_path
            self.active_detector = "scrfd_10g"
        else:
            self.det_path = self._yolov7_path
            self.active_detector = "yolov7"

        self.use_trt_fp16 = _env_bool("FR_USE_TRT_FP16", True)
        self.trt_cache_dir = self.root / os.getenv("FR_TRT_CACHE_DIR", "outputs/trt_cache")
        self.flip_tta = _env_bool("FR_FLIP_TTA", True)
        self.match_margin = _env_float("FR_MATCH_MARGIN", 0.05, 0.0, 0.5)
        self.multi_template_mode = os.getenv("FR_MULTI_TEMPLATE_MODE", "max").strip().lower()
        if self.multi_template_mode not in ("max", "top2_mean"):
            self.multi_template_mode = "max"
        # Off by default: on ChokePoint CCTV (75 walk-throughs, 35-person gallery) AS-Norm turned
        # 4 correct identifications into "Unknown" at the 0.40 threshold (74/75 -> 70/75, no gain in
        # false accepts avoided: 0 wrong names either way). Re-enable only with a re-tuned threshold.
        self.asnorm_enabled = _env_bool("FR_ASNORM_ENABLED", False)
        self.asnorm_topk = _env_int("FR_ASNORM_TOPK", 20, 5, 200)

        self.recognizer_cfg_path = self.root / "outputs" / "recognizer.json"
        self.recognizer_id = "webface_r50"
        default_thresh = _env_float("SIMILARITY_THRESHOLD", 0.40, 0.0, 1.0)
        self.thresholds: Dict[str, float] = {k: default_thresh for k in RECOGNIZERS}
        self.legacy_gallery_copied = False
        self.legacy_candidates_copied = False
        self.startup_note = ""
        self._switch_guard = threading.Lock()
        self._status_lock = threading.Lock()
        self._switch: Dict[str, object] = {
            "running": False,
            "target": "",
            "phase": "",
            "error": "",
            "skipped": [],
            "photos_done": 0,
            "photos_total": 0,
            "samples_done": 0,
            "samples_total": 0,
        }
        self._infer_cv = threading.Condition()
        self._infer_paused = False
        self._infer_threads = 0
        self._infer_local = threading.local()
        self._load_recognizer_cfg()
        self._ensure_r50_gallery_copy()
        self._fallback_if_active_unavailable()
        self.rec_path = onnx_path(self.root, self.recognizer_id)
        self.db_path = gallery_path(self.root, self.recognizer_id)
        self.meta_path = self.root / "outputs" / "face_metadata.json"
        self.poi_path = self.root / "outputs" / "poi_libraries.json"
        self.thumb_dir = self.root / "outputs" / "thumbnails"
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

        self.det_sess: Optional[ort.InferenceSession] = None
        self.rec_sess: Optional[ort.InferenceSession] = None
        self.det_input_name = "images"
        self.rec_input_name = "input.1"
        self.active_provider = "CPU"
        self.providers = ort.get_available_providers()
        self._sess_opts: Optional[ort.SessionOptions] = None
        self._cuda_providers: list = []
        self._ort_providers: list = []
        self._trt_libs_loaded = False
        self._scrfd_anchor_cache: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._load_models()

        self.embeddings = np.zeros((0, 512), dtype=np.float32)
        self.labels: List[str] = []
        self.metadata: Dict[str, dict] = {}
        self.poi_libraries: Dict[str, dict] = {}
        self._person_names: List[str] = []
        self._person_indices: List[np.ndarray] = []
        self._label_to_pid = np.zeros((0,), dtype=np.int32)
        self._asnorm_enroll_mu = np.zeros((0,), dtype=np.float32)
        self._asnorm_enroll_std = np.ones((0,), dtype=np.float32)
        self._asnorm_mu_ref = 0.0
        self._asnorm_std_ref = 0.1
        self._asnorm_ready = False
        self._load_db()
        self._load_poi_libraries()

    def _open_ort_session(
        self,
        onnx_file: Path,
        cache_tag: str,
        warmup_shape: tuple,
        dynamic_batch: bool = False,
    ) -> ort.InferenceSession:
        """Open an ORT session preferring TensorRT FP16 -> CUDA -> CPU without silent CPU fallback."""
        cuda_providers = self._cuda_providers
        if self.use_trt_fp16 and self._trt_libs_loaded and "TensorrtExecutionProvider" in self.providers:
            cache_dir = self.trt_cache_dir / cache_tag
            cache_dir.mkdir(parents=True, exist_ok=True)
            trt_opts: Dict[str, object] = {
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(cache_dir),
                "trt_timing_cache_enable": True,
                "trt_timing_cache_path": str(self.trt_cache_dir),
            }
            if dynamic_batch:
                probe = ort.InferenceSession(
                    str(onnx_file), sess_options=self._sess_opts, providers=["CPUExecutionProvider"]
                )
                inp_meta = probe.get_inputs()[0]
                in_name = inp_meta.name
                bdim = inp_meta.shape[0] if inp_meta.shape else 1
                del probe
                if not isinstance(bdim, int):
                    _, c, h, w = warmup_shape
                    trt_opts["trt_profile_min_shapes"] = f"{in_name}:1x{c}x{h}x{w}"
                    trt_opts["trt_profile_opt_shapes"] = f"{in_name}:10x{c}x{h}x{w}"
                    trt_opts["trt_profile_max_shapes"] = f"{in_name}:32x{c}x{h}x{w}"
            trt_providers = [("TensorrtExecutionProvider", trt_opts)] + list(cuda_providers)
            try:
                sess = ort.InferenceSession(
                    str(onnx_file), sess_options=self._sess_opts, providers=trt_providers
                )
                if "TensorrtExecutionProvider" in sess.get_providers():
                    in_name = sess.get_inputs()[0].name
                    sess.run(None, {in_name: np.zeros(warmup_shape, dtype=np.float32)})
                    return sess
            except Exception as exc:
                log.warning("TensorRT FP16 init failed for %s (%s); falling back to CUDA", onnx_file.name, exc)

        sess = ort.InferenceSession(
            str(onnx_file), sess_options=self._sess_opts, providers=cuda_providers
        )
        try:
            in_name = sess.get_inputs()[0].name
            sess.run(None, {in_name: np.zeros(warmup_shape, dtype=np.float32)})
        except Exception:
            pass
        return sess

    def _update_active_provider(self):
        det_p = self.det_sess.get_providers() if self.det_sess is not None else []
        rec_p = self.rec_sess.get_providers() if self.rec_sess is not None else []
        if "TensorrtExecutionProvider" in det_p or "TensorrtExecutionProvider" in rec_p:
            self.active_provider = "TensorRT FP16"
        elif "CUDAExecutionProvider" in det_p or "CUDAExecutionProvider" in rec_p:
            self.active_provider = "CUDA GPU"
        else:
            self.active_provider = "CPU"

    def _load_models(self):
        # Allow onnxruntime-gpu to discover CUDA/cuDNN and TensorRT shared libs
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass
        if self.use_trt_fp16:
            self._trt_libs_loaded = _preload_tensorrt_libs()
        self.providers = ort.get_available_providers()

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess_opts = sess_opts

        cuda_preferred = []
        if "CUDAExecutionProvider" in self.providers:
            cuda_preferred.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                )
            )
        cuda_preferred.append("CPUExecutionProvider")
        self._cuda_providers = cuda_preferred
        self._ort_providers = cuda_preferred

        if self.det_path.exists():
            self.det_sess = self._open_ort_session(
                self.det_path,
                cache_tag=f"det_{self.active_detector}",
                warmup_shape=(1, 3, 640, 640),
                dynamic_batch=False,
            )
            self.det_input_name = self.det_sess.get_inputs()[0].name
        if self.rec_path.exists():
            self.rec_sess, self.rec_input_name = self._open_rec_session(
                self.rec_path, model_id=self.recognizer_id
            )

        self._update_active_provider()

    def is_ready(self) -> bool:
        return self.det_sess is not None and self.rec_sess is not None

    @property
    def threshold(self) -> float:
        return float(self.thresholds.get(self.recognizer_id, 0.40))

    @property
    def recognizer_label(self) -> str:
        return str(RECOGNIZERS.get(self.recognizer_id, {}).get("label", self.recognizer_id))

    def _clamp_threshold(self, value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    def _load_recognizer_cfg(self):
        default = self._clamp_threshold(float(os.getenv("SIMILARITY_THRESHOLD", "0.40")))
        self.thresholds = {key: default for key in RECOGNIZERS}
        if not self.recognizer_cfg_path.exists():
            return
        try:
            data = json.loads(self.recognizer_cfg_path.read_text(encoding="utf-8"))
        except Exception:
            return
        active = str(data.get("active") or "")
        if active in RECOGNIZERS:
            self.recognizer_id = active
        for key, value in (data.get("thresholds") or {}).items():
            if key in self.thresholds:
                try:
                    self.thresholds[key] = self._clamp_threshold(value)
                except (TypeError, ValueError):
                    pass
        self.legacy_gallery_copied = bool(data.get("legacy_gallery_copied"))
        self.legacy_candidates_copied = bool(data.get("legacy_candidates_copied"))

    def _save_recognizer_cfg(self):
        self.recognizer_cfg_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active": self.recognizer_id,
            "legacy_gallery_copied": self.legacy_gallery_copied,
            "legacy_candidates_copied": self.legacy_candidates_copied,
            "thresholds": self.thresholds,
        }
        tmp = self.recognizer_cfg_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.recognizer_cfg_path)

    def _ensure_r50_gallery_copy(self):
        """Copy outputs/face_db.npz once. Later clears must not restore it."""
        if self.legacy_gallery_copied:
            return
        dest = gallery_path(self.root, "webface_r50")
        legacy = legacy_gallery_path(self.root)
        if not dest.exists() and legacy.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(legacy, dest)
        self.legacy_gallery_copied = True
        self._save_recognizer_cfg()

    def mark_legacy_candidates_copied(self):
        self.legacy_candidates_copied = True
        self._save_recognizer_cfg()

    def _fallback_if_active_unavailable(self):
        if self.recognizer_id == "webface_r50":
            return
        weights = onnx_path(self.root, self.recognizer_id)
        gallery = gallery_path(self.root, self.recognizer_id)
        if weights.exists() and gallery.exists():
            return
        self.startup_note = (
            f"{RECOGNIZERS[self.recognizer_id]['label']} is selected but its "
            "weights or gallery file is missing. Staying on WebFace-R50."
        )
        self.recognizer_id = "webface_r50"
        self._save_recognizer_cfg()

    def set_threshold(self, value: float) -> float:
        saved = self._clamp_threshold(value)
        self.thresholds[self.recognizer_id] = saved
        self._save_recognizer_cfg()
        return saved

    def enter_inference(self):
        depth = getattr(self._infer_local, "depth", 0)
        if depth == 0:
            with self._infer_cv:
                while self._infer_paused:
                    self._infer_cv.wait()
                self._infer_threads += 1
        self._infer_local.depth = depth + 1

    def exit_inference(self):
        depth = getattr(self._infer_local, "depth", 0)
        if depth <= 0:
            return
        self._infer_local.depth = depth - 1
        if depth == 1:
            with self._infer_cv:
                self._infer_threads = max(0, self._infer_threads - 1)
                if self._infer_threads == 0:
                    self._infer_cv.notify_all()

    @contextmanager
    def inference_slot(self):
        self.enter_inference()
        try:
            yield
        finally:
            self.exit_inference()

    def pause_inference(self):
        with self._infer_cv:
            self._infer_paused = True
            while self._infer_threads > 0:
                self._infer_cv.wait()

    def resume_inference(self):
        with self._infer_cv:
            self._infer_paused = False
            self._infer_cv.notify_all()

    def _open_rec_session(self, path: Path, model_id: Optional[str] = None) -> Tuple[ort.InferenceSession, str]:
        tag = f"rec_{model_id or path.stem}"
        session = self._open_ort_session(
            path,
            cache_tag=tag,
            warmup_shape=(1, 3, 112, 112),
            dynamic_batch=True,
        )
        input_name = session.get_inputs()[0].name
        return session, input_name

    def _set_switch(self, **fields):
        with self._status_lock:
            self._switch.update(fields)

    def begin_switch(self, model_id: str):
        if model_id not in RECOGNIZERS:
            raise ValueError(f"Unknown recognizer: {model_id}")
        if not self._switch_guard.acquire(blocking=False):
            raise RuntimeError("A model switch is already running")
        self._set_switch(
            running=True,
            target=model_id,
            phase="Starting",
            error="",
            skipped=[],
            photos_done=0,
            photos_total=0,
            samples_done=0,
            samples_total=0,
        )

    def finish_switch(self):
        self._set_switch(running=False)
        if self._switch_guard.locked():
            self._switch_guard.release()

    def gallery_file_ready(self, model_id: str) -> bool:
        return gallery_path(self.root, model_id).exists()

    def _url_to_path(self, url: str) -> Optional[Path]:
        if not url:
            return None
        path = self.root / url.lstrip("/")
        return path if path.is_file() else None

    def _enroll_photo_jobs(self) -> List[Tuple[str, Path]]:
        jobs: List[Tuple[str, Path]] = []
        seen = set()
        for name, meta in self.metadata.items():
            for photo in meta.get("photos") or []:
                path = self._url_to_path(str(photo.get("photo_url") or ""))
                if path is None or str(path) in seen:
                    continue
                seen.add(str(path))
                jobs.append((name, path))
        enroll_dir = self.root / "outputs" / "uploads" / "enroll"
        if enroll_dir.is_dir():
            names = list(self.metadata.keys())
            for path in sorted(enroll_dir.iterdir()):
                if not path.is_file() or str(path) in seen:
                    continue
                matched = ""
                matched_len = -1
                for name in names:
                    prefix = name.replace(" ", "_") + "_"
                    if path.name.startswith(prefix) and len(prefix) > matched_len:
                        matched = name
                        matched_len = len(prefix)
                if matched:
                    seen.add(str(path))
                    jobs.append((matched, path))
        return jobs

    def _write_gallery(self, path: Path, embeddings: np.ndarray, labels: List[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial.npz")
        np.savez(
            str(partial),
            embeddings=embeddings.astype(np.float32),
            labels=np.array(labels, dtype=str),
        )
        partial.replace(path)

    def _read_gallery(self, path: Path) -> Tuple[np.ndarray, List[str]]:
        data = np.load(str(path), allow_pickle=False)
        embeddings = data["embeddings"].astype(np.float32)
        labels = [str(x) for x in data["labels"].tolist()]
        return embeddings, labels

    def embed_largest_face(
        self,
        session: ort.InferenceSession,
        input_name: str,
        bgr_img: np.ndarray,
        model_id: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Embed the largest face using a session that is not yet active."""
        if bgr_img is None or bgr_img.size == 0:
            return None
        target_img = bgr_img
        dets = self._detect_faces_impl(target_img, conf_thresh=0.2)
        if not dets:
            # Saved captures and thumbnails often fill the frame; add border padding for SCRFD/YOLO
            h, w = bgr_img.shape[:2]
            pad = max(h, w)
            padded = cv2.copyMakeBorder(
                bgr_img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )
            dets = self._detect_faces_impl(padded, conf_thresh=0.10)
            if dets:
                target_img = padded
        if not dets:
            return None
        _bbox, _score, lms = max(
            dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1])
        )
        aligned = self.align_face(target_img, lms, model_id=model_id)
        feats = self._embed_aligned(session, input_name, [aligned])
        if len(feats) == 0:
            return None
        return feats[0]

    def _run_rec_batch(
        self,
        session: ort.InferenceSession,
        input_name: str,
        batch: np.ndarray,
    ) -> np.ndarray:
        """Execute recognition ONNX session while respecting static or profiled batch limits."""
        if len(batch) == 0:
            return np.zeros((0, 512), dtype=np.float32)
        try:
            bdim = session.get_inputs()[0].shape[0]
        except Exception:
            bdim = None
        if isinstance(bdim, int) and bdim == 1 and len(batch) > 1:
            outs = [session.run(None, {input_name: batch[i:i + 1]})[0] for i in range(len(batch))]
            return np.concatenate(outs, axis=0).astype(np.float32)
        max_chunk = 32
        if len(batch) > max_chunk:
            outs = [
                session.run(None, {input_name: batch[i:i + max_chunk]})[0]
                for i in range(0, len(batch), max_chunk)
            ]
            return np.concatenate(outs, axis=0).astype(np.float32)
        return session.run(None, {input_name: batch})[0].astype(np.float32)

    def _embed_aligned_with_norms(
        self,
        session: ort.InferenceSession,
        input_name: str,
        aligned_crops: List[np.ndarray],
        flip_tta: Optional[bool] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched recognition inference with optional Horizontal Flip-TTA, returning (unit_feats, pre_norms)."""
        if not aligned_crops:
            return np.zeros((0, 512), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        use_tta = self.flip_tta if flip_tta is None else bool(flip_tta)
        orig = np.stack(aligned_crops, axis=0).astype(np.float32)
        if use_tta:
            n = len(orig)
            flipped = orig[:, :, :, ::-1].copy()
            raw = self._run_rec_batch(session, input_name, np.concatenate([orig, flipped], axis=0))
            raw_orig, raw_flip = raw[:n], raw[n:]
            norms = (
                0.5
                * (
                    np.linalg.norm(raw_orig, axis=1) + np.linalg.norm(raw_flip, axis=1)
                )
            ).astype(np.float32)
            fused = raw_orig + raw_flip
            feats = fused / (np.linalg.norm(fused, axis=1, keepdims=True) + 1e-8)
            return feats.astype(np.float32), norms
        raw = self._run_rec_batch(session, input_name, orig)
        norms = np.linalg.norm(raw, axis=1).astype(np.float32)
        feats = raw / (norms[:, None] + 1e-8)
        return feats.astype(np.float32), norms

    def _embed_aligned(
        self,
        session: ort.InferenceSession,
        input_name: str,
        aligned_crops: List[np.ndarray],
    ) -> np.ndarray:
        feats, _norms = self._embed_aligned_with_norms(session, input_name, aligned_crops)
        return feats

    def prepare_recognizer(self, model_id: str) -> dict:
        """Download weights if needed and build the gallery file. Does not activate."""
        spec = RECOGNIZERS[model_id]
        weights = onnx_path(self.root, model_id)
        if model_id == "glintr100" and not (weights.exists() and weights.stat().st_size > 1_000_000):
            download_glintr100(weights, progress=lambda msg: self._set_switch(phase=msg))
        elif model_id == "adaface_ir101" and not (weights.exists() and weights.stat().st_size > 1_000_000):
            download_adaface_ir101(weights, progress=lambda msg: self._set_switch(phase=msg))
        if not weights.exists():
            raise FileNotFoundError(f"Missing recognizer weights: {weights.name}")

        self._set_switch(phase=f"Loading {spec['label']}")
        session, input_name = self._open_rec_session(weights, model_id=model_id)
        dest = gallery_path(self.root, model_id)
        skipped: List[str] = []
        if dest.exists():
            self._set_switch(phase=f"Loading saved {spec['label']} gallery")
            embeddings, labels = self._read_gallery(dest)
        else:
            embeddings, labels, skipped = self._rebuild_gallery(
                session, input_name, dest, model_id=model_id
            )
        self._set_switch(skipped=skipped)
        return {
            "model_id": model_id,
            "session": session,
            "input_name": input_name,
            "onnx": weights,
            "embeddings": embeddings,
            "labels": labels,
            "skipped": skipped,
        }

    def _rebuild_gallery(
        self,
        session: ort.InferenceSession,
        input_name: str,
        dest: Path,
        model_id: Optional[str] = None,
    ) -> Tuple[np.ndarray, List[str], List[str]]:
        jobs = self._enroll_photo_jobs()
        self._set_switch(phase="Re-embedding enroll photos", photos_total=len(jobs), photos_done=0)
        vectors = []
        labels: List[str] = []
        skipped: List[str] = []
        for index, (name, path) in enumerate(jobs, start=1):
            self._set_switch(photos_done=index, phase=f"Re-embedding enroll photos {index}/{len(jobs)}")
            image = cv2.imread(str(path))
            if image is None:
                skipped.append(f"{path.name}: unreadable image")
                continue
            vec = self.embed_largest_face(session, input_name, image, model_id=model_id)
            if vec is None:
                skipped.append(f"{path.name}: no face detected")
                continue
            vectors.append(vec)
            labels.append(name)
        if vectors:
            embeddings = np.vstack(vectors).astype(np.float32)
        else:
            embeddings = np.zeros((0, 512), dtype=np.float32)
        self._write_gallery(dest, embeddings, labels)
        return embeddings, labels, skipped

    def commit_recognizer(self, prepared: dict):
        """Swap the live session only after the gallery file is complete."""
        model_id = prepared["model_id"]
        with self.lock:
            self.rec_sess = prepared["session"]
            self.rec_input_name = prepared["input_name"]
            self.rec_path = prepared["onnx"]
            self.recognizer_id = model_id
            self.db_path = gallery_path(self.root, model_id)
            self.embeddings = prepared["embeddings"]
            self.labels = list(prepared["labels"])
            self._rebuild_gallery_index()
            self._update_active_provider()
            self._save_recognizer_cfg()
        self._set_switch(phase=f"{RECOGNIZERS[model_id]['label']} is active", error="")

    def recognizer_status(self, candidate_counts: Optional[Dict[str, int]] = None) -> dict:
        counts = candidate_counts or {}
        with self._status_lock:
            switch = dict(self._switch)
            switch["skipped"] = list(self._switch.get("skipped") or [])
        models = []
        for model_id, spec in RECOGNIZERS.items():
            weights = onnx_path(self.root, model_id)
            gallery = gallery_path(self.root, model_id)
            vectors = None
            if model_id == self.recognizer_id:
                vectors = int(len(self.labels))
            elif gallery.exists():
                try:
                    vectors = int(np.load(str(gallery), allow_pickle=False)["embeddings"].shape[0])
                except Exception:
                    vectors = None
            models.append(
                {
                    "id": model_id,
                    "label": spec["label"],
                    "description": spec["description"],
                    "license": spec["license"],
                    "weights_ready": weights.exists(),
                    "gallery_ready": gallery.exists(),
                    "gallery_file": gallery.name,
                    "vectors": vectors,
                    "threshold": self.thresholds.get(model_id, 0.40),
                    "active": model_id == self.recognizer_id,
                    "candidate_file_ready": bool(counts.get(model_id)),
                }
            )
        return {
            "active": self.recognizer_id,
            "label": self.recognizer_label,
            "threshold": self.threshold,
            "startup_note": self.startup_note,
            "enrolled_vectors": len(self.labels),
            "enrolled_people": len(set(self.labels)),
            "models": models,
            "switch": switch,
        }

    def _load_db(self):
        if self.db_path.exists():
            try:
                data = np.load(str(self.db_path), allow_pickle=False)
                self.embeddings = data["embeddings"].astype(np.float32)
                self.labels = [str(x) for x in data["labels"].tolist()]
            except Exception:
                self.embeddings = np.zeros((0, 512), dtype=np.float32)
                self.labels = []
        if self.meta_path.exists():
            try:
                self.metadata = json.loads(self.meta_path.read_text())
            except Exception:
                self.metadata = {}

        # Backfill metadata for any existing enrolled labels missing metadata
        changed = False
        enroll_dir = self.root / "outputs" / "uploads" / "enroll"
        for name in sorted(set(self.labels)):
            if name not in self.metadata:
                photos = []
                prefix = name.replace(" ", "_") + "_"
                if enroll_dir.exists():
                    for p in sorted(enroll_dir.iterdir()):
                        if p.is_file() and p.name.startswith(prefix):
                            photos.append(
                                {
                                    "photo_url": f"/outputs/uploads/enroll/{p.name}",
                                    "thumb_url": f"/outputs/uploads/enroll/{p.name}",
                                    "enrolled_at": datetime.fromtimestamp(
                                        p.stat().st_mtime, tz=timezone.utc
                                    ).isoformat(),
                                }
                            )
                self.metadata[name] = {
                    "name": name,
                    "id_number": "",
                    "department": "",
                    "notes": "",
                    "photos": photos,
                    "enrolled_at": datetime.now(timezone.utc).isoformat(),
                }
                changed = True
        if changed:
            self._save_meta()
        self._rebuild_gallery_index()

    def _save_meta(self):
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.metadata, indent=2))
        os.replace(tmp, self.meta_path)  # atomic: a crash never leaves a half-written file

    def _save_db(self):
        """Persist the gallery (outputs/face_db_<model>.npz) and its metadata, each atomically.

        The root labels.txt / faiss.index belong to the legacy DeepStream pipeline and are
        not written here.
        """
        self._write_gallery(self.db_path, self.embeddings, self.labels)
        self._rebuild_gallery_index()
        self._save_meta()

    def _load_poi_libraries(self):
        loaded: Dict[str, dict] = {}
        if self.poi_path.exists():
            try:
                raw = json.loads(self.poi_path.read_text(encoding="utf-8"))
                items = raw.get("libraries", []) if isinstance(raw, dict) else []
                for lib in items:
                    lid = str(lib.get("id") or "").strip()
                    name = str(lib.get("name") or "").strip()
                    if not lid or not name:
                        continue
                    prio = max(1, min(5, int(lib.get("priority", 1))))
                    is_poi = bool(lib.get("is_poi", True))
                    members = sorted(
                        {str(m).strip() for m in (lib.get("members") or []) if str(m).strip()}
                    )
                    loaded[lid] = {
                        "id": lid,
                        "name": name,
                        "is_poi": is_poi,
                        "priority": prio,
                        "notes": str(lib.get("notes") or "").strip(),
                        "members": members,
                        "created_at": str(lib.get("created_at") or datetime.now(timezone.utc).isoformat()),
                    }
            except Exception:
                loaded = {}
        self.poi_libraries = loaded

    def _save_poi_libraries_locked(self):
        try:
            self.poi_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"libraries": list(self.poi_libraries.values())}
            tmp = self.poi_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.poi_path)
        except Exception:
            pass

    def _person_poi_info_locked(self, person_name: str) -> dict:
        if not person_name or person_name == "Unknown":
            return {"is_poi": False, "priority": None, "poi_libraries": [], "all_libraries": []}
        poi_libs = []
        all_libs = []
        for lib in getattr(self, "poi_libraries", {}).values():
            if person_name in (lib.get("members") or []):
                entry = {
                    "id": lib["id"],
                    "name": lib["name"],
                    "is_poi": bool(lib.get("is_poi", True)),
                    "priority": int(lib.get("priority", 1)),
                }
                all_libs.append(entry)
                if entry["is_poi"]:
                    poi_libs.append(entry)
        poi_libs.sort(key=lambda x: (x["priority"], x["name"].lower()))
        all_libs.sort(key=lambda x: (not x["is_poi"], x["priority"], x["name"].lower()))
        return {
            "is_poi": len(poi_libs) > 0,
            "priority": poi_libs[0]["priority"] if poi_libs else None,
            "poi_libraries": poi_libs,
            "all_libraries": all_libs,
        }

    def get_person_poi_info(self, person_name: str) -> dict:
        with self.lock:
            return self._person_poi_info_locked(person_name)

    def list_poi_libraries(self) -> List[dict]:
        with self.lock:
            libs = [
                {
                    **lib,
                    "members": list(lib.get("members") or []),
                    "member_count": len(lib.get("members") or []),
                }
                for lib in self.poi_libraries.values()
            ]
            libs.sort(key=lambda x: (not x["is_poi"], x["priority"], x["name"].lower()))
            return libs

    def create_poi_library(
        self,
        name: str,
        is_poi: bool = True,
        priority: int = 1,
        members: Optional[List[str]] = None,
        notes: str = "",
    ) -> dict:
        clean_name = re.sub(r"[^a-zA-Z0-9_\- &()]+", "", (name or "")).strip()
        if not clean_name:
            raise ValueError("Library name is required")
        prio = max(1, min(5, int(priority)))
        clean_members = sorted({str(m).strip() for m in (members or []) if str(m).strip()})
        with self.lock:
            if any(l["name"].lower() == clean_name.lower() for l in self.poi_libraries.values()):
                raise FileExistsError(f"Library '{clean_name}' already exists")
            lid = f"lib_{uuid.uuid4().hex[:8]}"
            rec = {
                "id": lid,
                "name": clean_name,
                "is_poi": bool(is_poi),
                "priority": prio,
                "notes": (notes or "").strip(),
                "members": clean_members,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self.poi_libraries[lid] = rec
            self._save_poi_libraries_locked()
            return {**rec, "member_count": len(clean_members)}

    def update_poi_library(
        self,
        lib_id: str,
        name: Optional[str] = None,
        is_poi: Optional[bool] = None,
        priority: Optional[int] = None,
        members: Optional[List[str]] = None,
        notes: Optional[str] = None,
    ) -> dict:
        with self.lock:
            if lib_id not in self.poi_libraries:
                raise KeyError(f"Library not found: {lib_id}")
            rec = self.poi_libraries[lib_id]
            if name is not None:
                clean_name = re.sub(r"[^a-zA-Z0-9_\- &()]+", "", name).strip()
                if not clean_name:
                    raise ValueError("Library name cannot be empty")
                if any(
                    k != lib_id and l["name"].lower() == clean_name.lower()
                    for k, l in self.poi_libraries.items()
                ):
                    raise FileExistsError(f"Library '{clean_name}' already exists")
                rec["name"] = clean_name
            if is_poi is not None:
                rec["is_poi"] = bool(is_poi)
            if priority is not None:
                rec["priority"] = max(1, min(5, int(priority)))
            if notes is not None:
                rec["notes"] = notes.strip()
            if members is not None:
                rec["members"] = sorted({str(m).strip() for m in members if str(m).strip()})
            self._save_poi_libraries_locked()
            return {**rec, "member_count": len(rec["members"])}

    def delete_poi_library(self, lib_id: str) -> dict:
        with self.lock:
            if lib_id not in self.poi_libraries:
                raise KeyError(f"Library not found: {lib_id}")
            removed = self.poi_libraries.pop(lib_id)
            self._save_poi_libraries_locked()
            return {"deleted": lib_id, "name": removed["name"]}

    def set_person_poi_libraries(self, person_name: str, lib_ids: List[str]) -> dict:
        target_ids = {str(x).strip() for x in (lib_ids or []) if str(x).strip()}
        with self.lock:
            changed = False
            for lid, lib in self.poi_libraries.items():
                members = set(lib.get("members") or [])
                if lid in target_ids:
                    if person_name not in members:
                        members.add(person_name)
                        lib["members"] = sorted(members)
                        changed = True
                else:
                    if person_name in members:
                        members.discard(person_name)
                        lib["members"] = sorted(members)
                        changed = True
            if changed:
                self._save_poi_libraries_locked()
            return self._person_poi_info_locked(person_name)

    def _sync_poi_member_rename_locked(self, old_name: str, new_name: str):
        changed = False
        for lib in getattr(self, "poi_libraries", {}).values():
            members = set(lib.get("members") or [])
            if old_name in members:
                members.discard(old_name)
                if new_name:
                    members.add(new_name)
                lib["members"] = sorted(members)
                changed = True
        if changed:
            self._save_poi_libraries_locked()

    def clear_db(self):
        with self.lock:
            self.embeddings = np.zeros((0, 512), dtype=np.float32)
            self.labels = []
            self.metadata = {}
            self._rebuild_gallery_index()
            for model_id in RECOGNIZERS:
                path = gallery_path(self.root, model_id)
                if path.exists():
                    path.unlink()
            if self.meta_path.exists():
                self.meta_path.unlink()

    def _resolve_primary_photo(self, meta: dict) -> Tuple[Optional[str], Optional[str], int]:
        photos = meta.get("photos", [])
        if not photos:
            return None, None, -1
        idx = meta.get("primary_photo_index")
        if isinstance(idx, int) and 0 <= idx < len(photos):
            return photos[idx].get("thumb_url"), photos[idx].get("photo_url"), idx
        return photos[-1].get("thumb_url"), photos[-1].get("photo_url"), len(photos) - 1

    def get_primary_thumb_url(self, name: str) -> Optional[str]:
        meta = self.metadata.get(name, {})
        thumb, _, _ = self._resolve_primary_photo(meta)
        return thumb

    def extract_embedding_from_image(self, image_path: Path) -> Optional[np.ndarray]:
        img = cv2.imread(str(image_path))
        if img is None or img.size == 0:
            return None
        feat = self._embed_largest_face(img, 0.15)
        if feat is not None:
            return feat
        # A saved capture is often a face that already fills the thumbnail.
        # Padding gives the detector a border so that face can be found.
        height, width = img.shape[:2]
        pad = max(height, width)
        padded = cv2.copyMakeBorder(
            img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        feat = self._embed_largest_face(padded, 0.10)
        if feat is not None:
            return feat
        if max(height, width) <= 220:
            return self._embed_as_face_crop(img)
        return None

    def _embed_largest_face(self, img: np.ndarray, conf: float) -> Optional[np.ndarray]:
        dets = self.detect_faces(img, conf_thresh=conf)
        if not dets:
            return None
        _, _, landmarks = max(dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
        return self.extract_embedding(img, landmarks)

    def _embed_as_face_crop(self, img: np.ndarray) -> np.ndarray:
        """Embed a thumbnail that is already a face crop, using a standard 5-point layout."""
        height, width = img.shape[:2]
        spec = RECOGNIZERS.get(self.recognizer_id, {})
        base_ref = (
            STANDARD_ARCFACE_REF_LANDMARKS
            if spec.get("align_template") == "standard"
            else ARCFACE_REF_LANDMARKS
        )
        landmarks = base_ref.copy()
        landmarks[:, 0] *= width / 112.0
        landmarks[:, 1] *= height / 112.0
        return self.extract_embedding(img, landmarks)

    def top_matches_for_embedding(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        exclude_name: str = "",
    ) -> List[dict]:
        if embedding is None:
            return []
        feat = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(feat))
        if feat.size != 512 or norm <= 1e-8:
            return []
        feat = feat / norm
        excl = (exclude_name or "").strip()

        with self.lock:
            if self.embeddings.shape[0] == 0 or not self.labels:
                return []
            sims = self.embeddings @ feat
            best_by_person: Dict[str, float] = {}
            counts: Dict[str, int] = {}
            for lbl, sc in zip(self.labels, sims):
                counts[lbl] = counts.get(lbl, 0) + 1
                if excl and lbl == excl:
                    continue
                sval = float(sc)
                if lbl not in best_by_person or sval > best_by_person[lbl]:
                    best_by_person[lbl] = sval

            ranked = sorted(best_by_person.items(), key=lambda x: x[1], reverse=True)
            if int(top_k) > 0:
                ranked = ranked[: int(top_k)]
            results = []
            for name, score in ranked:
                meta = self.metadata.get(name, {})
                thumb, _, _ = self._resolve_primary_photo(meta)
                results.append(
                    {
                        "name": name,
                        "similarity": round(score, 4),
                        "similarity_pct": round(max(0.0, score) * 100.0, 1),
                        "samples": counts.get(name, 0),
                        "thumb_url": thumb,
                        "department": meta.get("department", ""),
                        "library_group": self._infer_library_group(meta),
                    }
                )
            return results

    def get_person_centroids(self, library_group: str = "") -> List[dict]:
        """Return normalized centroid embeddings and metadata for all enrolled people."""
        lg_filter = (library_group or "").strip()
        if lg_filter.upper() == "ALL":
            lg_filter = ""
        with self.lock:
            if self.embeddings.shape[0] == 0 or not self.labels:
                return []
            grouped_idx: Dict[str, List[int]] = {}
            for i, lbl in enumerate(self.labels):
                grouped_idx.setdefault(lbl, []).append(i)

            out = []
            for name in sorted(grouped_idx.keys()):
                meta = self.metadata.get(name, {})
                lg = self._infer_library_group(meta)
                if lg_filter and lg != lg_filter:
                    continue
                idxs = grouped_idx[name]
                mean_vec = np.mean(self.embeddings[idxs], axis=0).astype(np.float32)
                norm = float(np.linalg.norm(mean_vec))
                if norm <= 1e-8:
                    continue
                mean_vec = mean_vec / norm
                thumb, _, _ = self._resolve_primary_photo(meta)
                out.append(
                    {
                        "name": name,
                        "samples": len(idxs),
                        "thumb_url": thumb or "",
                        "department": meta.get("department", ""),
                        "library_group": lg,
                        "centroid": mean_vec,
                    }
                )
            return out

    def set_primary_photo(self, name: str, sample_index: int) -> dict:
        with self.lock:
            if name not in self.metadata:
                raise KeyError(f"Person not found: {name}")
            meta = self.metadata[name]
            photos = meta.get("photos", [])
            idx = int(sample_index)
            if idx < 0 or idx >= len(photos):
                raise ValueError(f"Invalid photo index: {sample_index}")
            meta["primary_photo_index"] = idx
            self._save_meta()
            return {
                "status": "ok",
                "name": name,
                "primary_photo_index": idx,
                "thumb_url": photos[idx].get("thumb_url"),
                "photo_url": photos[idx].get("photo_url"),
            }

    @staticmethod
    def _infer_library_group(meta: dict) -> str:
        lg = (meta.get("library_group") or "").strip()
        if lg:
            return lg
        dept = (meta.get("department") or "").strip().lower()
        if "lapor pak" in dept:
            return "Lapor Pak"
        return "Friends Cast"

    def get_people_details(self) -> List[dict]:
        with self.lock:
            counts: Dict[str, int] = {}
            for lbl in self.labels:
                counts[lbl] = counts.get(lbl, 0) + 1

            people = []
            for name in sorted(counts.keys()):
                meta = self.metadata.get(name, {})
                photos = meta.get("photos", [])
                primary_photo, full_photo, primary_idx = self._resolve_primary_photo(meta)
                people.append(
                    {
                        "name": name,
                        "samples": counts[name],
                        "id_number": meta.get("id_number", ""),
                        "department": meta.get("department", ""),
                        "library_group": self._infer_library_group(meta),
                        "poi": self._person_poi_info_locked(name),
                        "notes": meta.get("notes", ""),
                        "photo_url": full_photo,
                        "thumb_url": primary_photo,
                        "primary_photo_index": primary_idx,
                        "photos": photos,
                        "enrolled_at": meta.get("enrolled_at", ""),
                    }
                )
            return people

    def update_person_details(
        self,
        name: str,
        new_name: Optional[str] = None,
        id_number: Optional[str] = None,
        department: Optional[str] = None,
        library_group: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> dict:
        with self.lock:
            if name not in self.labels and name not in self.metadata:
                raise KeyError(f"Person not found: {name}")

            renamed = False
            target_name = name
            if new_name is not None:
                candidate = new_name.strip()
                if not candidate or candidate.lower() == "unknown":
                    raise ValueError("Invalid person name")
                if candidate != name:
                    if candidate in self.metadata or candidate in self.labels:
                        raise FileExistsError(
                            f"Person '{candidate}' already exists — use Merge instead"
                        )
                    target_name = candidate
                    renamed = True

            meta = self.metadata.get(name)
            if meta is None:
                meta = {
                    "name": target_name,
                    "id_number": "",
                    "department": "",
                    "notes": "",
                    "photos": [],
                    "enrolled_at": datetime.now(timezone.utc).isoformat(),
                }

            if renamed:
                self.labels = [target_name if lbl == name else lbl for lbl in self.labels]
                self.metadata.pop(name, None)
                meta["name"] = target_name
                self.metadata[target_name] = meta
                self._sync_poi_member_rename_locked(name, target_name)
            else:
                self.metadata[name] = meta

            if id_number is not None:
                meta["id_number"] = id_number.strip()
            if department is not None:
                meta["department"] = department.strip()
            if library_group is not None:
                lg = library_group.strip()
                if lg:
                    meta["library_group"] = lg
            elif not meta.get("library_group"):
                meta["library_group"] = "Friends Cast"
            if notes is not None:
                meta["notes"] = notes.strip()

            if renamed:
                self._save_db()
            else:
                self._save_meta()
            return meta

    def delete_person(self, name: str) -> dict:
        with self.lock:
            keep_indices = [i for i, lbl in enumerate(self.labels) if lbl != name]
            removed_count = len(self.labels) - len(keep_indices)
            if removed_count == 0 and name not in self.metadata:
                raise KeyError(f"Person not found: {name}")

            if keep_indices:
                self.embeddings = self.embeddings[keep_indices]
                self.labels = [self.labels[i] for i in keep_indices]
            else:
                self.embeddings = np.zeros((0, 512), dtype=np.float32)
                self.labels = []

            self.metadata.pop(name, None)
            self._sync_poi_member_rename_locked(name, "")
            self._save_db()
            return {"deleted": name, "vectors_removed": removed_count, "total_vectors": len(self.labels)}

    def merge_people(self, source_name: str, target_name: str) -> dict:
        """Merge all face vectors and sample photos from source_name into target_name, keeping target's profile."""
        if source_name == target_name:
            raise ValueError("Source and target person must be different")
        with self.lock:
            src_indices = [i for i, lbl in enumerate(self.labels) if lbl == source_name]
            tgt_indices = [i for i, lbl in enumerate(self.labels) if lbl == target_name]
            if not src_indices and source_name not in self.metadata:
                raise KeyError(f"Source person not found: {source_name}")
            if not tgt_indices and target_name not in self.metadata:
                raise KeyError(f"Target person not found: {target_name}")

            # Lock target's current primary_photo_index before appending source's photos
            tgt_meta = self.metadata.setdefault(
                target_name,
                {
                    "name": target_name,
                    "id_number": "",
                    "department": "",
                    "notes": "",
                    "photos": [],
                    "enrolled_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            _, _, cur_primary_idx = self._resolve_primary_photo(tgt_meta)
            if cur_primary_idx >= 0:
                tgt_meta["primary_photo_index"] = cur_primary_idx

            # Move source vectors to the end as target_name to keep 1-to-1 alignment with appended photos
            if src_indices:
                other_indices = [i for i, lbl in enumerate(self.labels) if lbl != source_name]
                reordered = other_indices + src_indices
                self.embeddings = self.embeddings[reordered]
                self.labels = [self.labels[i] for i in other_indices] + [target_name] * len(src_indices)

            src_meta = self.metadata.pop(source_name, {})
            src_photos = list(src_meta.get("photos", []))
            tgt_meta.setdefault("photos", []).extend(src_photos)
            self._sync_poi_member_rename_locked(source_name, target_name)

            self._save_db()
            new_tgt_count = sum(1 for lbl in self.labels if lbl == target_name)
            return {
                "status": "merged",
                "source": source_name,
                "target": target_name,
                "moved_vectors": len(src_indices),
                "moved_photos": len(src_photos),
                "target_total_samples": new_tgt_count,
                "total_vectors": len(self.labels),
            }

    def remove_person_samples(self, name: str, sample_indices: List[int]) -> dict:
        """Remove selected sample photo indices (and their corresponding face vectors) for a person."""
        with self.lock:
            person_vec_positions = [i for i, lbl in enumerate(self.labels) if lbl == name]
            if not person_vec_positions and name not in self.metadata:
                raise KeyError(f"Person not found: {name}")

            meta = self.metadata.get(name, {})
            photos = list(meta.get("photos", []))
            max_len = max(len(photos), len(person_vec_positions))
            remove_set = {int(i) for i in sample_indices if 0 <= int(i) < max_len}
            if not remove_set:
                raise ValueError("No valid sample indices provided")

            # Remove corresponding global vector positions
            global_remove = {
                person_vec_positions[i]
                for i in remove_set
                if i < len(person_vec_positions)
            }
            keep_global = [i for i in range(len(self.labels)) if i not in global_remove]
            if keep_global:
                self.embeddings = self.embeddings[keep_global]
                self.labels = [self.labels[i] for i in keep_global]
            else:
                self.embeddings = np.zeros((0, 512), dtype=np.float32)
                self.labels = []

            # Remove corresponding photo entries and remap primary_photo_index if set
            old_primary = meta.get("primary_photo_index")
            remaining_photos = []
            new_primary = None
            for i, p in enumerate(photos):
                if i in remove_set:
                    continue
                if isinstance(old_primary, int) and i == old_primary:
                    new_primary = len(remaining_photos)
                remaining_photos.append(p)
            remaining_vecs = len(person_vec_positions) - len(global_remove)

            person_deleted = False
            if remaining_vecs <= 0 and not remaining_photos:
                self.metadata.pop(name, None)
                person_deleted = True
            elif name in self.metadata:
                self.metadata[name]["photos"] = remaining_photos
                if new_primary is not None:
                    self.metadata[name]["primary_photo_index"] = new_primary
                else:
                    self.metadata[name].pop("primary_photo_index", None)

            self._save_db()
            return {
                "status": "ok",
                "name": name,
                "removed_count": len(remove_set),
                "remaining_samples": remaining_vecs,
                "person_deleted": person_deleted,
                "total_vectors": len(self.labels),
            }

    def detect_faces(
        self, bgr_img: np.ndarray, conf_thresh: float = 0.25
    ) -> List[Tuple[np.ndarray, float, np.ndarray]]:
        with self.inference_slot():
            return self._detect_faces_impl(bgr_img, conf_thresh)

    def _detect_faces_impl(
        self, bgr_img: np.ndarray, conf_thresh: float = 0.25
    ) -> List[Tuple[np.ndarray, float, np.ndarray]]:
        if self.det_sess is None:
            raise RuntimeError("Detector ONNX model is not loaded")
        if self.active_detector == "scrfd_10g":
            return self._detect_faces_scrfd(bgr_img, conf_thresh)
        return self._detect_faces_yolov7(bgr_img, conf_thresh)

    @staticmethod
    def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.40) -> List[int]:
        if len(boxes) == 0:
            return []
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
        order = scores.argsort()[::-1]
        keep: List[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
            ovr = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= iou_thresh)[0]
            order = order[inds + 1]
        return keep

    def _detect_faces_scrfd(
        self, bgr_img: np.ndarray, conf_thresh: float = 0.25, input_size: int = 640
    ) -> List[Tuple[np.ndarray, float, np.ndarray]]:
        h, w = bgr_img.shape[:2]
        if h <= 0 or w <= 0:
            return []
        scale = min(float(input_size) / h, float(input_size) / w)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        resized = cv2.resize(bgr_img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        padded[:nh, :nw, :] = resized

        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 128.0,
            size=(input_size, input_size),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        outputs = self.det_sess.run(None, {self.det_input_name: blob})

        strides = (8, 16, 32)
        fmc = len(strides)
        num_anchors = 2
        scores_list = []
        bboxes_list = []
        kps_list = []

        for idx, stride in enumerate(strides):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outputs[idx + fmc * 2].reshape(-1, 10) * stride

            pos = np.where(scores >= conf_thresh)[0]
            if pos.size == 0:
                continue

            fh = input_size // stride
            fw = input_size // stride
            cache_key = (fh, fw, stride)
            anchor_centers = self._scrfd_anchor_cache.get(cache_key)
            if anchor_centers is None:
                ac = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32)
                ac = (ac * stride).reshape((-1, 2))
                anchor_centers = np.stack([ac] * num_anchors, axis=1).reshape((-1, 2))
                if len(self._scrfd_anchor_cache) < 64:
                    self._scrfd_anchor_cache[cache_key] = anchor_centers

            ac_pos = anchor_centers[pos]
            bp_pos = bbox_preds[pos]
            kp_pos = kps_preds[pos]

            x1 = (ac_pos[:, 0] - bp_pos[:, 0]) / scale
            y1 = (ac_pos[:, 1] - bp_pos[:, 1]) / scale
            x2 = (ac_pos[:, 0] + bp_pos[:, 2]) / scale
            y2 = (ac_pos[:, 1] + bp_pos[:, 3]) / scale
            boxes = np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)

            kps = np.empty((len(pos), 5, 2), dtype=np.float32)
            for k in range(5):
                kps[:, k, 0] = (ac_pos[:, 0] + kp_pos[:, 2 * k]) / scale
                kps[:, k, 1] = (ac_pos[:, 1] + kp_pos[:, 2 * k + 1]) / scale

            scores_list.append(scores[pos].astype(np.float32))
            bboxes_list.append(boxes)
            kps_list.append(kps)

        if not scores_list:
            return []

        all_scores = np.concatenate(scores_list, axis=0)
        all_boxes = np.concatenate(bboxes_list, axis=0)
        all_kps = np.concatenate(kps_list, axis=0)

        keep = self._nms_boxes(all_boxes, all_scores, iou_thresh=0.40)
        detections: List[Tuple[np.ndarray, float, np.ndarray]] = []
        fw_lim, fh_lim = float(w), float(h)
        for i in keep:
            bx1 = max(0.0, min(fw_lim, float(all_boxes[i, 0])))
            by1 = max(0.0, min(fh_lim, float(all_boxes[i, 1])))
            bx2 = max(0.0, min(fw_lim, float(all_boxes[i, 2])))
            by2 = max(0.0, min(fh_lim, float(all_boxes[i, 3])))
            if bx2 <= bx1 + 4.0 or by2 <= by1 + 4.0:
                continue
            detections.append(
                (
                    np.array([bx1, by1, bx2, by2], dtype=np.float32),
                    float(all_scores[i]),
                    all_kps[i],
                )
            )
        return detections

    def _detect_faces_yolov7(
        self, bgr_img: np.ndarray, conf_thresh: float = 0.25
    ) -> List[Tuple[np.ndarray, float, np.ndarray]]:
        if self.det_sess is None:
            raise RuntimeError("Detector ONNX model is not loaded")

        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(640.0 / h, 640.0 / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top = (640 - nh) // 2
        bottom = 640 - nh - top
        left = (640 - nw) // 2
        right = 640 - nw - left
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

        inp = (padded.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.det_sess.run(None, {self.det_input_name: inp})[0]

        detections = []
        for row in out:
            score = float(row[6])
            if score < conf_thresh:
                continue
            x1 = max(0.0, min(float(w), (float(row[1]) - left) / scale))
            y1 = max(0.0, min(float(h), (float(row[2]) - top) / scale))
            x2 = max(0.0, min(float(w), (float(row[3]) - left) / scale))
            y2 = max(0.0, min(float(h), (float(row[4]) - top) / scale))
            if x2 <= x1 + 4 or y2 <= y1 + 4:
                continue

            lms = row[7:17].copy().astype(np.float32).reshape(5, 2)
            lms[:, 0] = (lms[:, 0] - left) / scale
            lms[:, 1] = (lms[:, 1] - top) / scale
            detections.append((np.array([x1, y1, x2, y2], dtype=np.float32), score, lms))
        return detections

    def align_face(
        self, bgr_img: np.ndarray, landmarks: np.ndarray, model_id: Optional[str] = None
    ) -> np.ndarray:
        """Align one face from a BGR frame into the recognizer's (3, 112, 112) tensor in [-1, 1].

        Respects the recognizer's expected alignment template (centered standard vs legacy)
        and channel ordering (BGR for AdaFace, RGB for WebFace/Glint).
        """
        spec = RECOGNIZERS.get(model_id or self.recognizer_id, {})
        ref = (
            STANDARD_ARCFACE_REF_LANDMARKS
            if spec.get("align_template") == "standard"
            else ARCFACE_REF_LANDMARKS
        )
        tfm, _ = cv2.estimateAffinePartial2D(
            np.asarray(landmarks, dtype=np.float32), ref, method=cv2.LMEDS
        )
        if tfm is None:
            aligned = cv2.resize(bgr_img, (112, 112))
        else:
            aligned = cv2.warpAffine(bgr_img, tfm, (112, 112), borderValue=(0, 0, 0))
        if spec.get("color_order", "rgb") == "bgr":
            arr = aligned
        else:
            arr = aligned[:, :, ::-1]
        inp = arr.astype(np.float32) / 127.5 - 1.0
        return inp.transpose(2, 0, 1)

    def extract_embedding(self, bgr_img: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        return self.extract_embeddings_batch(bgr_img, [landmarks])[0]

    @staticmethod
    def estimate_head_pose(lms: np.ndarray) -> Tuple[float, float, float]:
        """Estimate (yaw_deg, pitch_deg, roll_deg) from 5-point facial landmarks.

        Landmarks order: [left_eye, right_eye, nose, left_mouth, right_mouth].
        Returns signed degrees:
          - yaw_deg:   left/right turn (0 = frontal)
          - pitch_deg: up/down tilt (+ = looking up, - = looking down, 0 = frontal)
          - roll_deg:  in-plane head tilt (+ = clockwise, - = counter-clockwise)
        """
        pts = np.asarray(lms, dtype=np.float32).reshape(5, 2)
        le, re, nose, lm, rm = pts[0], pts[1], pts[2], pts[3], pts[4]

        dx = float(re[0] - le[0])
        dy = float(re[1] - le[1])
        eye_dist = float(np.hypot(dx, dy))
        if eye_dist < 1e-3:
            return 0.0, 0.0, 0.0

        roll_rad = float(np.arctan2(dy, dx))
        roll_deg = float(np.degrees(roll_rad))

        # De-rotate landmarks around eye midpoint so yaw & pitch are roll-invariant
        eye_mid = 0.5 * (le + re)
        c = float(np.cos(-roll_rad))
        s = float(np.sin(-roll_rad))

        def _rot(p: np.ndarray) -> Tuple[float, float]:
            px = float(p[0] - eye_mid[0])
            py = float(p[1] - eye_mid[1])
            return px * c - py * s, px * s + py * c

        nose_x, nose_y = _rot(nose)
        _, lm_y = _rot(lm)
        _, rm_y = _rot(rm)
        mouth_mid_y = 0.5 * (lm_y + rm_y)

        # Yaw from horizontal nose displacement relative to inter-ocular distance
        yaw_deg = float(np.degrees(np.arctan2(nose_x, 0.55 * eye_dist)))

        # Pitch from vertical nose ratio between eye line and mouth line (frontal ~ 0.50)
        eye_to_mouth = max(eye_dist * 0.35, mouth_mid_y)
        nose_ratio = nose_y / eye_to_mouth
        pitch_deg = float(np.degrees(np.arctan2(0.50 - nose_ratio, 0.45)))

        return (
            round(float(np.clip(yaw_deg, -90.0, 90.0)), 1),
            round(float(np.clip(pitch_deg, -90.0, 90.0)), 1),
            round(float(np.clip(roll_deg, -90.0, 90.0)), 1),
        )

    def extract_embeddings_with_norms(
        self, aligned_crops: List[np.ndarray]
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Run batched recognition inference with Flip-TTA, returning (unit_feats, pre_norms or None)."""
        with self.inference_slot():
            if self.rec_sess is None:
                raise RuntimeError("Recognition ONNX model is not loaded")
            feats, norms = self._embed_aligned_with_norms(
                self.rec_sess, self.rec_input_name, aligned_crops
            )
            spec = RECOGNIZERS.get(self.recognizer_id, {})
            if spec.get("norm_quality") and len(norms) > 0 and float(np.max(norms)) > 1.5:
                return feats, norms
            return feats, None

    def extract_embeddings_from_aligned(self, aligned_crops: List[np.ndarray]) -> np.ndarray:
        """Run a single batched ONNX recognition inference on pre-aligned (3, 112, 112) face tensors."""
        feats, _norms = self.extract_embeddings_with_norms(aligned_crops)
        return feats

    def extract_embeddings_batch(
        self, bgr_img: np.ndarray, landmarks_list: List[np.ndarray]
    ) -> np.ndarray:
        if self.rec_sess is None:
            raise RuntimeError("Recognition ONNX model is not loaded")
        if not landmarks_list:
            return np.zeros((0, 512), dtype=np.float32)

        aligned = [self.align_face(bgr_img, lms) for lms in landmarks_list]
        return self.extract_embeddings_from_aligned(aligned)

    def _rebuild_gallery_index(self) -> None:
        """Build per-person index maps and symmetric AS-Norm enrollment cohort statistics."""
        self._person_names = []
        self._person_indices = []
        self._label_to_pid = np.zeros((0,), dtype=np.int32)
        self._asnorm_enroll_mu = np.zeros((0,), dtype=np.float32)
        self._asnorm_enroll_std = np.ones((0,), dtype=np.float32)
        self._asnorm_mu_ref = 0.0
        self._asnorm_std_ref = 0.1
        self._asnorm_ready = False

        n_vecs = int(self.embeddings.shape[0]) if self.embeddings is not None else 0
        if n_vecs == 0 or not self.labels or len(self.labels) != n_vecs:
            return

        # Normalize stored gallery vectors defensively so cosine dot products are exact
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        if np.any(np.abs(norms - 1.0) > 1e-3):
            self.embeddings = (self.embeddings / (norms + 1e-8)).astype(np.float32)

        pid_by_name: Dict[str, int] = {}
        grouped: List[List[int]] = []
        row_pids = np.empty((n_vecs,), dtype=np.int32)
        for row_idx, name in enumerate(self.labels):
            pid = pid_by_name.get(name)
            if pid is None:
                pid = len(self._person_names)
                pid_by_name[name] = pid
                self._person_names.append(name)
                grouped.append([])
            grouped[pid].append(row_idx)
            row_pids[row_idx] = pid

        self._person_indices = [np.asarray(idxs, dtype=np.int32) for idxs in grouped]
        self._label_to_pid = row_pids

        n_people = len(self._person_names)
        if n_people < 10 or n_vecs < 15:
            return

        gram = self.embeddings @ self.embeddings.T
        enroll_mu = np.zeros((n_vecs,), dtype=np.float32)
        enroll_std = np.ones((n_vecs,), dtype=np.float32)
        k_top = min(self.asnorm_topk, n_vecs - 1)
        for i in range(n_vecs):
            imp_sims = gram[i, row_pids != row_pids[i]]
            if imp_sims.size == 0:
                continue
            k = min(k_top, imp_sims.size)
            if k < imp_sims.size:
                top_imp = np.partition(imp_sims, -k)[-k:]
            else:
                top_imp = imp_sims
            enroll_mu[i] = float(np.mean(top_imp))
            enroll_std[i] = max(0.04, float(np.std(top_imp)))

        self._asnorm_enroll_mu = enroll_mu
        self._asnorm_enroll_std = enroll_std
        self._asnorm_mu_ref = float(np.median(enroll_mu))
        self._asnorm_std_ref = max(0.04, float(np.median(enroll_std)))
        self._asnorm_ready = True

    def _score_people_locked(self, feat: np.ndarray) -> List[Tuple[str, float]]:
        """Score every enrolled person via multi-template aggregation and optional calibrated AS-Norm."""
        if not self._person_names or self.embeddings.shape[0] == 0:
            return []
        q = np.asarray(feat, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-8 and abs(q_norm - 1.0) > 1e-3:
            q = q / q_norm
        raw_sims = self.embeddings @ q

        if self.asnorm_enabled and self._asnorm_ready:
            # Identify provisional top-1 person so genuine matches do not skew probe imposter stats
            best_raw_pid = 0
            best_raw_score = -2.0
            for pid, idxs in enumerate(self._person_indices):
                sc = float(np.max(raw_sims[idxs]))
                if sc > best_raw_score:
                    best_raw_score = sc
                    best_raw_pid = pid

            imp_probe = raw_sims[self._label_to_pid != best_raw_pid]
            if imp_probe.size > 0:
                k = min(self.asnorm_topk, imp_probe.size)
                top_probe = np.partition(imp_probe, -k)[-k:] if k < imp_probe.size else imp_probe
                probe_mu = float(np.mean(top_probe))
                probe_std = max(0.04, float(np.std(top_probe)))
                z_probe = (raw_sims - probe_mu) / probe_std
                z_enroll = (raw_sims - self._asnorm_enroll_mu) / self._asnorm_enroll_std
                z_sym = 0.5 * (z_probe + z_enroll)
                scores = np.clip(self._asnorm_mu_ref + self._asnorm_std_ref * z_sym, -1.0, 1.0)
            else:
                scores = raw_sims
        else:
            scores = raw_sims

        ranked: List[Tuple[str, float]] = []
        top2 = self.multi_template_mode == "top2_mean"
        for pid, idxs in enumerate(self._person_indices):
            pscores = scores[idxs]
            if top2 and pscores.size >= 2:
                top_vals = np.partition(pscores, -2)[-2:]
                person_score = float(np.mean(top_vals))
            else:
                person_score = float(np.max(pscores))
            ranked.append((self._person_names[pid], person_score))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked

    def match_embedding(self, feat: np.ndarray, threshold: float) -> Tuple[str, float]:
        with self.inference_slot():
            return self._match_embedding_impl(feat, threshold)

    def _match_embedding_impl(self, feat: np.ndarray, threshold: float) -> Tuple[str, float]:
        if len(self.labels) == 0 or self.embeddings.shape[0] == 0:
            return "Unknown", 0.0
        if not self._person_names or len(self._label_to_pid) != self.embeddings.shape[0]:
            self._rebuild_gallery_index()
        ranked = self._score_people_locked(feat)
        if not ranked:
            return "Unknown", 0.0
        best_name, best_sim = ranked[0]
        if best_sim < threshold:
            return "Unknown", best_sim
        if len(ranked) >= 2 and self.match_margin > 0.0:
            second_sim = ranked[1][1]
            if (best_sim - second_sim) < self.match_margin:
                return "Unknown", best_sim
        return best_name, best_sim

    def get_db_fingerprint(self) -> str:
        """Return a short deterministic hash of the current face database and matching pipeline."""
        with self.lock:
            h = hashlib.sha1()
            h.update(
                (
                    f"model={self.recognizer_id};det={self.active_detector};"
                    f"tta={int(self.flip_tta)};margin={self.match_margin:.3f};"
                    f"asnorm={int(self.asnorm_enabled)};mt={self.multi_template_mode};"
                    f"n={len(self.labels)};"
                ).encode("utf-8")
            )
            if self.labels:
                h.update("|".join(self.labels).encode("utf-8"))
            if self.embeddings is not None and self.embeddings.shape[0] > 0:
                emb_sig = float(np.sum(self.embeddings[:, :8]))
                h.update(f";s={self.embeddings.shape[0]}x{self.embeddings.shape[1]}:{emb_sig:.4f}".encode("utf-8"))
            return h.hexdigest()[:16]

    def enroll_images(
        self,
        name: str,
        image_paths: List[Path],
        id_number: str = "",
        department: str = "",
        notes: str = "",
        library_group: str = "",
    ) -> dict:
        added = 0
        skipped = []
        new_vecs = []
        new_labels = []
        new_photos = []
        now_iso = datetime.now(timezone.utc).isoformat()

        for p in image_paths:
            img = cv2.imread(str(p))
            if img is None:
                skipped.append(f"{p.name}: unreadable image")
                continue
            dets = self.detect_faces(img, conf_thresh=0.2)
            if not dets:
                skipped.append(f"{p.name}: no face detected")
                continue
            # Pick largest face
            bbox, _, lms = max(dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
            vec = self.extract_embedding(img, lms)
            new_vecs.append(vec)
            new_labels.append(name)

            # Save padded face crop thumbnail for UI cards
            h, w = img.shape[:2]
            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            cx1 = max(0, int(bbox[0] - bw * 0.25))
            cy1 = max(0, int(bbox[1] - bh * 0.25))
            cx2 = min(w, int(bbox[2] + bw * 0.25))
            cy2 = min(h, int(bbox[3] + bh * 0.25))
            crop = img[cy1:cy2, cx1:cx2]
            thumb_name = f"thumb_{p.stem}.jpg"
            thumb_path = self.thumb_dir / thumb_name
            if crop.size > 0:
                cv2.imwrite(str(thumb_path), crop)
                thumb_url = f"/outputs/thumbnails/{thumb_name}"
            else:
                thumb_url = f"/outputs/uploads/enroll/{p.name}"

            new_photos.append(
                {
                    "photo_url": f"/outputs/uploads/enroll/{p.name}",
                    "thumb_url": thumb_url,
                    "enrolled_at": now_iso,
                }
            )
            added += 1

        if added == 0:
            raise ValueError("No faces detected in uploaded image(s): " + "; ".join(skipped))

        with self.lock:
            stacked = np.vstack(new_vecs).astype(np.float32)
            if self.embeddings.shape[0] == 0:
                self.embeddings = stacked
            else:
                self.embeddings = np.vstack([self.embeddings, stacked])
            self.labels.extend(new_labels)

            meta = self.metadata.setdefault(
                name,
                {
                    "name": name,
                    "id_number": "",
                    "department": "",
                    "library_group": library_group.strip() or "Friends Cast",
                    "notes": "",
                    "photos": [],
                    "enrolled_at": now_iso,
                },
            )
            if id_number.strip():
                meta["id_number"] = id_number.strip()
            if department.strip():
                meta["department"] = department.strip()
            if library_group.strip():
                meta["library_group"] = library_group.strip()
            elif not meta.get("library_group"):
                meta["library_group"] = "Friends Cast"
            if notes.strip():
                meta["notes"] = notes.strip()
            meta["photos"].extend(new_photos)
            meta["enrolled_at"] = now_iso

            self._save_db()
            total = len(self.labels)

        return {"added": added, "skipped": skipped, "total_vectors": total}

    def enroll_embeddings(
        self,
        name: str,
        embeddings: List[np.ndarray],
        photo_urls: List[str],
        id_number: str = "",
        department: str = "",
        notes: str = "",
        library_group: str = "",
    ) -> dict:
        import shutil
        import uuid

        if not embeddings:
            raise ValueError("No embeddings provided for enrollment")

        now_iso = datetime.now(timezone.utc).isoformat()
        new_vecs = []
        new_labels = []
        new_photos = []

        for idx, vec in enumerate(embeddings):
            v = np.asarray(vec, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(v))
            if norm > 1e-8:
                v = v / norm
            new_vecs.append(v)
            new_labels.append(name)

            src_url = photo_urls[idx] if idx < len(photo_urls) else ""
            thumb_url = src_url
            if src_url and src_url.startswith("/outputs/"):
                src_path = self.root / src_url.lstrip("/")
                if src_path.exists():
                    safe_name = name.replace(" ", "_")
                    thumb_name = f"thumb_{safe_name}_{uuid.uuid4().hex[:8]}{src_path.suffix or '.jpg'}"
                    dest = self.thumb_dir / thumb_name
                    shutil.copy2(src_path, dest)
                    thumb_url = f"/outputs/thumbnails/{thumb_name}"

            if thumb_url:
                new_photos.append(
                    {
                        "photo_url": thumb_url,
                        "thumb_url": thumb_url,
                        "enrolled_at": now_iso,
                    }
                )

        with self.lock:
            stacked = np.vstack(new_vecs).astype(np.float32)
            if self.embeddings.shape[0] == 0:
                self.embeddings = stacked
            else:
                self.embeddings = np.vstack([self.embeddings, stacked])
            self.labels.extend(new_labels)

            meta = self.metadata.setdefault(
                name,
                {
                    "name": name,
                    "id_number": "",
                    "department": "",
                    "library_group": library_group.strip() or "Friends Cast",
                    "notes": "",
                    "photos": [],
                    "enrolled_at": now_iso,
                },
            )
            if id_number.strip():
                meta["id_number"] = id_number.strip()
            if department.strip():
                meta["department"] = department.strip()
            if library_group.strip():
                meta["library_group"] = library_group.strip()
            elif not meta.get("library_group"):
                meta["library_group"] = "Friends Cast"
            if notes.strip():
                meta["notes"] = notes.strip()
            meta["photos"].extend(new_photos)
            meta["enrolled_at"] = now_iso

            self._save_db()
            total = len(self.labels)

        return {"added": len(new_vecs), "total_vectors": total}

    def recognize_image(
        self, image_path: Path, output_path: Path, threshold: float = 0.40
    ) -> dict:
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")

        dets = self.detect_faces(img, conf_thresh=0.25)
        annotated = img.copy()
        faces = []

        self.enter_inference()
        try:
            with self.lock:
                for bbox, det_score, lms in dets:
                    feat = self.extract_embedding(img, lms)
                    name, sim = self.match_embedding(feat, threshold)
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    color = (46, 204, 113) if name != "Unknown" else (60, 76, 231)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    tag = f"{name} ({sim:.2f})"
                    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    ty = max(th + 8, y1)
                    cv2.rectangle(annotated, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
                    cv2.putText(
                        annotated,
                        tag,
                        (x1 + 4, ty - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )
                    meta = self.metadata.get(name, {}) if name != "Unknown" else {}
                    faces.append(
                        {
                            "name": name,
                            "similarity": round(sim, 4),
                            "det_score": round(det_score, 4),
                            "bbox": [x1, y1, x2, y2],
                            "id_number": meta.get("id_number", ""),
                            "department": meta.get("department", ""),
                            "notes": meta.get("notes", ""),
                        }
                    )
                total = len(self.labels)
        finally:
            self.exit_inference()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), annotated)
        return {"faces": faces, "count": len(faces), "index_total": total}

    def process_video(
        self,
        source: str,
        output_path: Path,
        threshold: float = 0.40,
        max_frames: int = 300,
        tracker_type: str = "bytetrack",
        sticky_identity: bool = True,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> dict:
        from web.best_shot import BestShotSelector, SceneCutDetector
        from web.tracker import FaceTracker

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 1 or fps > 120:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(".tmp.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (width, height))
        tracker = FaceTracker(tracker_type=tracker_type)
        selector = BestShotSelector()  # sticky_identity is accepted for API compatibility only
        cut_detector = SceneCutDetector()

        frame_idx = 0
        total_dets = 0
        matched_names = set()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if cut_detector.is_cut(frame):
                    tracker.reset()  # a track must not continue across a hard cut
                    with self.lock:
                        selector.flush(frame_idx / fps, self.extract_embeddings_with_norms,
                                       lambda feat: self._match_embedding_impl(feat, threshold), same_video=True)
                        selector.windows.clear()
                dets = self.detect_faces(frame, conf_thresh=0.30)
                tracked = tracker.update(dets, frame)
                total_dets += len(tracked)

                now = frame_idx / fps  # video time, so windows follow the footage
                self.enter_inference()
                try:
                    with self.lock:
                        tracked = [t for t in tracked if t[0] is not None]
                        faces_in = [
                            (int(tid), bbox, det, lms, self.estimate_head_pose(lms))
                            for tid, bbox, det, lms in tracked
                        ]
                        views, finals = selector.step(
                            now, frame, faces_in, self.align_face, self.extract_embeddings_with_norms,
                            lambda feat: self._match_embedding_impl(feat, threshold),
                        )
                        for win, reason in finals:
                            selector.close(win, reason, now)
                        resolved = {
                            i: ((w.name or "Unknown") if w.evaluated else "Unknown", w.sim, False)
                            for i, (w, _q) in enumerate(views)
                        }

                        for i, (track_id, bbox, _, lms) in enumerate(tracked):
                            name, sim, sticky_held = resolved[i]
                            if name != "Unknown":
                                matched_names.add(name)
                            x1, y1, x2, y2 = [int(v) for v in bbox]
                            if name != "Unknown":
                                color = (245, 158, 11) if sticky_held else (46, 204, 113)
                            else:
                                color = (60, 76, 231)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            tag = f"{name} ({sim:.2f})"
                            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                            ty = max(th + 8, y1)
                            cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
                            cv2.putText(
                                frame,
                                tag,
                                (x1 + 4, ty - 4),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255, 255, 255),
                                2,
                            )
                finally:
                    self.exit_inference()

                writer.write(frame)
                if progress_cb and frame_idx % 25 == 0:
                    progress_cb(
                        f"Processed frame {frame_idx}"
                        + (f"/{total_frames}" if total_frames > 0 else "")
                        + f" | faces={total_dets} | matched={sorted(matched_names)}"
                    )
                if max_frames > 0 and frame_idx >= max_frames:
                    break
        finally:
            cap.release()
            writer.release()

        ffmpeg = subprocess.run(["which", "ffmpeg"], stdout=subprocess.PIPE, text=True).stdout.strip()
        if ffmpeg:
            conv = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(tmp_path),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if conv.returncode == 0 and output_path.exists():
                tmp_path.unlink(missing_ok=True)
            else:
                tmp_path.rename(output_path)
        else:
            tmp_path.rename(output_path)

        return {
            "frames_processed": frame_idx,
            "total_detections": total_dets,
            "matched_people": sorted(matched_names),
            **selector.stats(),
        }
