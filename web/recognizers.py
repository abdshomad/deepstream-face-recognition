"""Recognizer catalog and on-disk gallery filenames.

WebFace-R50 is the fast default. GlintR100 is the ResNet-100 network trained
on Glint360K from the InsightFace antelopev2 pack. AdaFace-R100 is an IR-101
network trained on WebFace12M with quality-adaptive margin. Each model keeps its
own gallery and candidate files so vectors from one network are never matched
against the other.
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

GLINTR100_ZIP_URL = (
    "https://github.com/deepinsight/insightface/releases/download/model-zoo/antelopev2.zip"
)

GLINTR100_LICENSE = (
    "InsightFace pretrained models, including GlintR100, are published for "
    "non-commercial research use only."
)

ADAFACE_IR101_URL = (
    "https://github.com/yakhyo/adaface-onnx/releases/download/weights/adaface_ir_101.onnx"
)

SCRFD_10G_URL = (
    "https://github.com/yakhyo/adaface-onnx/releases/download/weights/det_10g.onnx"
)

ADAFACE_LICENSE = (
    "AdaFace pretrained models are released under MIT/research license (see mk-minchul/AdaFace)."
)

RECOGNIZERS = {
    "webface_r50": {
        "id": "webface_r50",
        "label": "WebFace-R50",
        "description": (
            "ResNet-50. Faster forward pass. This is the network that built the original gallery."
        ),
        "filename": "webface_r50_norm_dynamic_simplify_cleanup.onnx",
        "color_order": "rgb",
        "align_template": "legacy",
        "norm_quality": False,
        "license": "",
    },
    "glintr100": {
        "id": "glintr100",
        "label": "GlintR100",
        "description": "ResNet-100 trained on Glint360K. Slower, and stronger on hard pairs.",
        "filename": "glintr100.onnx",
        "color_order": "rgb",
        "align_template": "legacy",
        "norm_quality": False,
        "license": GLINTR100_LICENSE,
    },
    "adaface_ir101": {
        "id": "adaface_ir101",
        "label": "AdaFace-R100",
        "description": (
            "AdaFace IR-101 trained on WebFace12M. Quality-adaptive margin; strong on low-res, "
            "motion-blurred, and angled faces."
        ),
        "filename": "adaface_ir_101.onnx",
        "color_order": "bgr",
        "align_template": "standard",
        "norm_quality": True,
        "license": ADAFACE_LICENSE,
    },
}


def detector_dir(root: Path) -> Path:
    return root / "samples" / "models" / "Primary_Detector"


def model_dir(root: Path) -> Path:
    return root / "samples" / "models" / "Secondary_Recognition"


def onnx_path(root: Path, model_id: str) -> Path:
    return model_dir(root) / RECOGNIZERS[model_id]["filename"]


def gallery_path(root: Path, model_id: str) -> Path:
    return root / "outputs" / f"face_db_{model_id}.npz"


def legacy_gallery_path(root: Path) -> Path:
    return root / "outputs" / "face_db.npz"


def candidate_paths(root: Path, model_id: str) -> tuple[Path, Path]:
    out = root / "outputs"
    return (
        out / f"unknown_candidates_{model_id}.json",
        out / f"unknown_candidates_{model_id}.npz",
    )


def legacy_candidate_paths(root: Path) -> tuple[Path, Path]:
    out = root / "outputs"
    return out / "unknown_candidates.json", out / "unknown_candidates.npz"


def download_file(
    url: str,
    dest: Path,
    label: str,
    progress: Optional[Callable[[str], None]] = None,
) -> None:
    """Download an ONNX file atomically via a .partial temporary file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return

    partial = dest.with_name(dest.name + ".partial")
    if progress:
        progress(f"Downloading {label}")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "deepstream-face-recognition"},
    )
    with urllib.request.urlopen(request, timeout=180) as response, open(partial, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        got = 0
        next_report = 0
        while True:
            chunk = response.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            got += len(chunk)
            if progress and total > 0 and got >= next_report:
                progress(f"Downloading {label} {got / 1e6:.0f} / {total / 1e6:.0f} MB")
                next_report = got + 8 * 1024 * 1024

    if not partial.exists() or partial.stat().st_size < 1_000_000:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded {label} looks incomplete")
    partial.replace(dest)


def download_adaface_ir101(dest: Path, progress: Optional[Callable[[str], None]] = None) -> None:
    """Download AdaFace IR-101 ONNX weights to dest."""
    download_file(ADAFACE_IR101_URL, dest, "AdaFace-R100", progress=progress)


def download_scrfd_10g(dest: Path, progress: Optional[Callable[[str], None]] = None) -> None:
    """Download SCRFD-10G ONNX detector weights to dest."""
    download_file(SCRFD_10G_URL, dest, "SCRFD-10G", progress=progress)


def download_glintr100(dest: Path, progress: Optional[Callable[[str], None]] = None) -> None:
    """Download antelopev2.zip and store only glintr100.onnx at dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return

    partial_zip = dest.parent / "antelopev2.zip.partial"
    partial_onnx = dest.parent / "glintr100.onnx.partial"
    if progress:
        progress("Downloading GlintR100 (antelopev2.zip)")

    request = urllib.request.Request(
        GLINTR100_ZIP_URL,
        headers={"User-Agent": "deepstream-face-recognition"},
    )
    with urllib.request.urlopen(request, timeout=120) as response, open(partial_zip, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        got = 0
        next_report = 0
        while True:
            chunk = response.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            got += len(chunk)
            if progress and total > 0 and got >= next_report:
                progress(f"Downloading GlintR100 {got / 1e6:.0f} / {total / 1e6:.0f} MB")
                next_report = got + 8 * 1e6

    if progress:
        progress("Extracting glintr100.onnx")
    with zipfile.ZipFile(partial_zip) as archive:
        member = next(
            (
                name
                for name in archive.namelist()
                if name.endswith("glintr100.onnx") and not name.endswith("/")
            ),
            None,
        )
        if member is None:
            raise RuntimeError("antelopev2.zip does not contain glintr100.onnx")
        with archive.open(member) as src, open(partial_onnx, "wb") as out:
            shutil.copyfileobj(src, out)
    partial_onnx.replace(dest)
    partial_zip.unlink(missing_ok=True)
