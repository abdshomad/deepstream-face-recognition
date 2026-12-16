"""Recognizer catalog and on-disk gallery filenames.

WebFace-R50 is the fast default. GlintR100 is the ResNet-100 network trained
on Glint360K from the InsightFace antelopev2 pack. Each model keeps its own
gallery and candidate files so vectors from one network are never matched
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

RECOGNIZERS = {
    "webface_r50": {
        "id": "webface_r50",
        "label": "WebFace-R50",
        "description": (
            "ResNet-50. Faster forward pass. This is the network that built the current gallery."
        ),
        "filename": "webface_r50_norm_dynamic_simplify_cleanup.onnx",
        "license": "",
    },
    "glintr100": {
        "id": "glintr100",
        "label": "GlintR100",
        "description": "ResNet-100 trained on Glint360K. Slower, and stronger on hard pairs.",
        "filename": "glintr100.onnx",
        "license": GLINTR100_LICENSE,
    },
}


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
