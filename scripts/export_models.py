#!/usr/bin/env python3
"""Export YOLO26 (det & pose, NMS-free e2e) and Roboflow RF-DETR models to ONNX & FP16 TensorRT engines.

Usage:
  python3 scripts/export_models.py --profile server
  python3 scripts/export_models.py --profile edge
  python3 scripts/export_models.py --models yolo26n,yolo26n-pose,rf-detr-base
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import onnx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "samples" / "models" / "person_detection"
PPE_MODELS_DIR = PROJECT_ROOT / "models"
PPE_OUT_DIR = PROJECT_ROOT / "samples" / "models" / "ppe_classifiers"

PPE_CLASSIFIER_CATALOG: Dict[str, List[str]] = {
    "helmet": ["best-helmet-cls-v1.pt"],
    "mask": ["best-face-mask-cls-v15.pt", "best-face-mask-cls-v14.pt"],
    "vest": ["best-vest-cls-v1.pt"],
    "gloves": ["best-gloves-cls-v2.pt", "best-gloves-cls-v1.pt"],
    "boots": ["best-boots-cls-v2.pt", "best-boots-cls-v1.pt"],
    "harness": ["best-harness-cls-v1.pt"],
}

MODEL_CATALOG: Dict[str, dict] = {
    "yolo26n": {"family": "yolo26", "weights": "yolo26n.pt", "imgsz": 640, "dynamic_batch": False},
    "yolo26s": {"family": "yolo26", "weights": "yolo26s.pt", "imgsz": 640, "dynamic_batch": False},
    "yolo26m": {"family": "yolo26", "weights": "yolo26m.pt", "imgsz": 640, "dynamic_batch": False},
    "yolo26n-pose": {"family": "yolo26", "weights": "yolo26n-pose.pt", "imgsz": 640, "dynamic_batch": True},
    "yolo26s-pose": {"family": "yolo26", "weights": "yolo26s-pose.pt", "imgsz": 640, "dynamic_batch": False},
    "yolo26m-pose": {"family": "yolo26", "weights": "yolo26m-pose.pt", "imgsz": 640, "dynamic_batch": False},
    "rf-detr-nano": {"family": "rfdetr", "cls": "RFDETRNano", "imgsz": 384, "dynamic_batch": False},
    "rf-detr-small": {"family": "rfdetr", "cls": "RFDETRSmall", "imgsz": 512, "dynamic_batch": False},
    "rf-detr-base": {"family": "rfdetr", "cls": "RFDETRBase", "imgsz": 560, "dynamic_batch": False},
}

PROFILE_MODELS: Dict[str, List[str]] = {
    "server": [
        "yolo26n",
        "yolo26s",
        "yolo26m",
        "yolo26n-pose",
        "yolo26s-pose",
        "yolo26m-pose",
        "rf-detr-base",
    ],
    "edge": [
        "yolo26n",
        "yolo26s",
        "yolo26n-pose",
        "yolo26s-pose",
        "rf-detr-nano",
        "rf-detr-small",
    ],
}


def load_tensorrt():
    """Preload TensorRT shared libs from tensorrt_libs and import tensorrt / tensorrt_bindings."""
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
    try:
        import tensorrt as trt  # type: ignore

        if hasattr(trt, "Builder"):
            return trt
    except ImportError:
        pass
    import tensorrt_bindings as trt  # type: ignore

    return trt


def describe_onnx(onnx_path: Path) -> Tuple[List[str], List[str]]:
    model = onnx.load(str(onnx_path), load_external_data=False)

    def _fmt(vi) -> str:
        dims = [
            d.dim_param if d.dim_param else int(d.dim_value)
            for d in vi.type.tensor_type.shape.dim
        ]
        return f"{vi.name}:{dims}"

    ins = [_fmt(i) for i in model.graph.input]
    outs = [_fmt(o) for o in model.graph.output]
    return ins, outs


def export_yolo26_onnx(model_name: str, out_onnx: Path, pt_cache_dir: Path) -> Path:
    from ultralytics import YOLO

    spec = MODEL_CATALOG[model_name]
    pt_cache_dir.mkdir(parents=True, exist_ok=True)
    pt_path = pt_cache_dir / spec["weights"]
    prev_cwd = Path.cwd()
    os.chdir(str(pt_cache_dir))
    try:
        model = YOLO(str(pt_path if pt_path.exists() else spec["weights"]))
        exported = Path(
            model.export(
                format="onnx",
                imgsz=spec["imgsz"],
                simplify=True,
                opset=17,
                dynamic=bool(spec["dynamic_batch"]),
            )
        )
        if not exported.is_absolute():
            exported = (pt_cache_dir / exported).resolve()
    finally:
        os.chdir(str(prev_cwd))

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), str(out_onnx))
    return out_onnx


def export_rfdetr_onnx(model_name: str, out_onnx: Path, pt_cache_dir: Path) -> Path:
    import rfdetr

    spec = MODEL_CATALOG[model_name]
    cls = getattr(rfdetr, spec["cls"])
    pt_cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{model_name}_export_") as tmp:
        tmp_dir = Path(tmp)
        prev_cwd = Path.cwd()
        os.chdir(str(pt_cache_dir))
        try:
            det = cls()
            det.export(
                output_dir=str(tmp_dir),
                format="onnx",
                opset_version=17,
                verbose=False,
                batch_size=1,
                dynamic_batch=False,
            )
        finally:
            os.chdir(str(prev_cwd))

        onnx_files = sorted(tmp_dir.glob("*.onnx"), key=lambda p: p.stat().st_size, reverse=True)
        if not onnx_files:
            raise RuntimeError(f"RF-DETR export produced no ONNX files in {tmp_dir}")
        out_onnx.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(onnx_files[0]), str(out_onnx))
    return out_onnx


def build_trt_engine(
    onnx_path: Path,
    engine_path: Path,
    fp16: bool = True,
    dynamic_batch: bool = False,
    imgsz: int = 640,
    max_batch: int = 16,
    workspace_gb: float = 4.0,
    opt_level: int = 3,
) -> Path:
    trt = load_tensorrt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT ONNX parse failed for {onnx_path.name}: {'; '.join(errs)}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1024 ** 3)))
    if hasattr(config, "builder_optimization_level"):
        config.builder_optimization_level = int(opt_level)
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    has_dynamic = any(-1 in list(network.get_input(i).shape) for i in range(network.num_inputs))
    if has_dynamic or dynamic_batch:
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            shape = list(inp.shape)
            c = shape[1] if len(shape) > 1 and shape[1] > 0 else 3
            h = shape[2] if len(shape) > 2 and shape[2] > 0 else imgsz
            w = shape[3] if len(shape) > 3 and shape[3] > 0 else imgsz
            profile.set_shape(
                inp.name,
                min=(1, c, h, w),
                opt=(min(4, max_batch), c, h, w),
                max=(max_batch, c, h, w),
            )
        config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path.name}")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    partial = engine_path.with_name(engine_path.name + ".partial")
    with open(partial, "wb") as f:
        f.write(bytes(serialized))
    partial.replace(engine_path)
    return engine_path


def export_model(
    model_name: str,
    out_dir: Path,
    pt_cache_dir: Path,
    onnx_only: bool = False,
    skip_existing: bool = True,
    fp16: bool = True,
) -> dict:
    if model_name not in MODEL_CATALOG:
        raise ValueError(f"Unknown model: {model_name}. Available: {sorted(MODEL_CATALOG)}")
    spec = MODEL_CATALOG[model_name]
    out_onnx = out_dir / f"{model_name}.onnx"
    out_engine = out_dir / f"{model_name}.engine"

    if not (skip_existing and out_onnx.exists() and out_onnx.stat().st_size > 100_000):
        print(f"[export] Exporting {model_name} -> {out_onnx.name} ...", flush=True)
        if spec["family"] == "yolo26":
            export_yolo26_onnx(model_name, out_onnx, pt_cache_dir)
        else:
            export_rfdetr_onnx(model_name, out_onnx, pt_cache_dir)
    else:
        print(f"[export] Keeping existing ONNX: {out_onnx}", flush=True)

    ins, outs = describe_onnx(out_onnx)
    print(f"[onnx]   {model_name}: inputs={ins} outputs={outs}", flush=True)

    built_engine = False
    if not onnx_only:
        if not (skip_existing and out_engine.exists() and out_engine.stat().st_size > 100_000):
            print(f"[trt]    Building FP16 engine {out_engine.name} ...", flush=True)
            build_trt_engine(
                out_onnx,
                out_engine,
                fp16=fp16,
                dynamic_batch=bool(spec["dynamic_batch"]),
                imgsz=int(spec["imgsz"]),
            )
            built_engine = True
            print(
                f"[trt]    Saved {out_engine.name} ({out_engine.stat().st_size / (1024 * 1024):.1f} MB)",
                flush=True,
            )
        else:
            print(f"[trt]    Keeping existing engine: {out_engine}", flush=True)

    return {
        "model": model_name,
        "onnx": str(out_onnx),
        "engine": str(out_engine) if out_engine.exists() else None,
        "inputs": ins,
        "outputs": outs,
        "built_engine": built_engine,
    }


def resolve_ppe_weights(ppe_key: str, models_dir: Path = PPE_MODELS_DIR) -> Path:
    candidates = PPE_CLASSIFIER_CATALOG.get(ppe_key)
    if not candidates:
        raise ValueError(f"Unknown PPE key: {ppe_key}. Available: {sorted(PPE_CLASSIFIER_CATALOG)}")
    for fname in candidates:
        p = models_dir / fname
        if p.exists():
            return p
    raise FileNotFoundError(f"No .pt weights found for '{ppe_key}' in {models_dir} (tried {candidates})")


def export_ppe_classifier(
    ppe_key: str,
    pt_path: Path,
    out_dir: Path = PPE_OUT_DIR,
    onnx_only: bool = False,
    skip_existing: bool = True,
    fp16: bool = True,
) -> dict:
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    out_onnx = out_dir / f"{ppe_key}.onnx"
    out_engine = out_dir / f"{ppe_key}.engine"
    labels_path = out_dir / f"{ppe_key}.labels.json"

    model = YOLO(str(pt_path))
    labels_payload = {
        "names": {str(k): str(v) for k, v in model.names.items()},
        "imgsz": 224,
        "weights": pt_path.name,
    }
    labels_path.write_text(json.dumps(labels_payload, indent=2), encoding="utf-8")

    if not (skip_existing and out_onnx.exists() and out_onnx.stat().st_size > 100_000):
        print(f"[ppe-export] Exporting {ppe_key} ({pt_path.name}) -> {out_onnx.name} ...", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"ppe_{ppe_key}_") as tmp:
            tmp_dir = Path(tmp)
            tmp_pt = tmp_dir / pt_path.name
            shutil.copy2(pt_path, tmp_pt)
            tmp_model = YOLO(str(tmp_pt))
            exported = Path(
                tmp_model.export(
                    format="onnx",
                    imgsz=224,
                    simplify=True,
                    opset=17,
                    dynamic=True,
                )
            )
            if not exported.is_absolute():
                exported = (tmp_dir / exported).resolve()
            shutil.move(str(exported), str(out_onnx))
    else:
        print(f"[ppe-export] Keeping existing ONNX: {out_onnx}", flush=True)

    ins, outs = describe_onnx(out_onnx)
    print(f"[ppe-onnx]   {ppe_key}: inputs={ins} outputs={outs}", flush=True)

    built_engine = False
    if not onnx_only:
        if not (skip_existing and out_engine.exists() and out_engine.stat().st_size > 100_000):
            print(f"[ppe-trt]    Building FP16 engine {out_engine.name} (batch 1..16, opt_level=2) ...", flush=True)
            build_trt_engine(
                out_onnx,
                out_engine,
                fp16=fp16,
                dynamic_batch=True,
                imgsz=224,
                max_batch=16,
                workspace_gb=1.0,
                opt_level=2,
            )
            built_engine = True
            print(
                f"[ppe-trt]    Saved {out_engine.name} ({out_engine.stat().st_size / (1024 * 1024):.1f} MB)",
                flush=True,
            )
        else:
            print(f"[ppe-trt]    Keeping existing engine: {out_engine}", flush=True)

    return {
        "ppe_key": ppe_key,
        "weights": pt_path.name,
        "labels": str(labels_path),
        "onnx": str(out_onnx),
        "engine": str(out_engine) if out_engine.exists() else None,
        "inputs": ins,
        "outputs": outs,
        "built_engine": built_engine,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLO26, RF-DETR, and PPE classifiers to ONNX + FP16 TensorRT")
    parser.add_argument("--profile", choices=["server", "edge"], default="server")
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated model list (overrides --profile), e.g. yolo26n,yolo26n-pose,rf-detr-base",
    )
    parser.add_argument("--ppe", action="store_true", help="Export the 6 PPE classifiers from models/ to TRT FP16")
    parser.add_argument("--ppe-items", default="", help="Comma-separated PPE items to export (default: all 6)")
    parser.add_argument("--ppe-models-dir", default=str(PPE_MODELS_DIR))
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--onnx-only", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 when building TRT engines")
    args = parser.parse_args()

    if args.ppe or args.ppe_items.strip():
        ppe_items = (
            [m.strip().lower() for m in args.ppe_items.split(",") if m.strip()]
            if args.ppe_items.strip()
            else list(PPE_CLASSIFIER_CATALOG.keys())
        )
        ppe_out = Path(args.output_dir) if args.output_dir else PPE_OUT_DIR
        ppe_src = Path(args.ppe_models_dir)
        for key in ppe_items:
            pt_path = resolve_ppe_weights(key, ppe_src)
            export_ppe_classifier(
                key,
                pt_path=pt_path,
                out_dir=ppe_out,
                onnx_only=args.onnx_only,
                skip_existing=not args.no_skip_existing,
                fp16=not args.fp32,
            )
        if not args.models.strip():
            return 0

    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models.strip()
        else PROFILE_MODELS[args.profile]
    )
    out_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUT_DIR
    pt_cache_dir = PROJECT_ROOT / "outputs" / "pt_cache"

    for name in models:
        export_model(
            name,
            out_dir=out_dir,
            pt_cache_dir=pt_cache_dir,
            onnx_only=args.onnx_only,
            skip_existing=not args.no_skip_existing,
            fp16=not args.fp32,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
