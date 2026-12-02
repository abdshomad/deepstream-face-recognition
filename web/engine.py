import json
import os
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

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


class FaceRecognitionEngine:
    def __init__(self, project_root: Path):
        self.root = project_root
        self.det_path = (
            self.root / "samples" / "models" / "Primary_Detector" / "yolov7-tiny41-nms.onnx"
        )
        self.rec_path = (
            self.root
            / "samples"
            / "models"
            / "Secondary_Recognition"
            / "webface_r50_norm_dynamic_simplify_cleanup.onnx"
        )
        self.db_path = self.root / "outputs" / "face_db.npz"
        self.meta_path = self.root / "outputs" / "face_metadata.json"
        self.thumb_dir = self.root / "outputs" / "thumbnails"
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        self.labels_path = self.root / "labels.txt"
        self.lock = threading.Lock()

        self.det_sess: Optional[ort.InferenceSession] = None
        self.rec_sess: Optional[ort.InferenceSession] = None
        self.det_input_name = "images"
        self.rec_input_name = "input.1"
        self.providers = ort.get_available_providers()
        self._load_models()

        self.embeddings = np.zeros((0, 512), dtype=np.float32)
        self.labels: List[str] = []
        self.metadata: Dict[str, dict] = {}
        self._load_db()

    def _load_models(self):
        preferred = [
            p
            for p in ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if p in self.providers
        ] or ["CPUExecutionProvider"]
        if self.det_path.exists():
            self.det_sess = ort.InferenceSession(str(self.det_path), providers=preferred)
            self.det_input_name = self.det_sess.get_inputs()[0].name
        if self.rec_path.exists():
            self.rec_sess = ort.InferenceSession(str(self.rec_path), providers=preferred)
            self.rec_input_name = self.rec_sess.get_inputs()[0].name

    def is_ready(self) -> bool:
        return self.det_sess is not None and self.rec_sess is not None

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

    def _save_meta(self):
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(self.metadata, indent=2))

    def _save_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(self.db_path),
            embeddings=self.embeddings.astype(np.float32),
            labels=np.array(self.labels, dtype=str),
        )
        self.labels_path.write_text("\n".join(self.labels) + ("\n" if self.labels else ""))
        self._save_meta()

    def clear_db(self):
        with self.lock:
            self.embeddings = np.zeros((0, 512), dtype=np.float32)
            self.labels = []
            self.metadata = {}
            for p in [self.db_path, self.labels_path, self.meta_path]:
                if p.exists():
                    p.unlink()

    def get_people_details(self) -> List[dict]:
        with self.lock:
            counts: Dict[str, int] = {}
            for lbl in self.labels:
                counts[lbl] = counts.get(lbl, 0) + 1

            people = []
            for name in sorted(counts.keys()):
                meta = self.metadata.get(name, {})
                photos = meta.get("photos", [])
                primary_photo = photos[-1]["thumb_url"] if photos else None
                full_photo = photos[-1]["photo_url"] if photos else None
                people.append(
                    {
                        "name": name,
                        "samples": counts[name],
                        "id_number": meta.get("id_number", ""),
                        "department": meta.get("department", ""),
                        "notes": meta.get("notes", ""),
                        "photo_url": full_photo,
                        "thumb_url": primary_photo,
                        "photos": photos,
                        "enrolled_at": meta.get("enrolled_at", ""),
                    }
                )
            return people

    def update_person_details(
        self,
        name: str,
        id_number: Optional[str] = None,
        department: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> dict:
        with self.lock:
            if name not in self.labels and name not in self.metadata:
                raise KeyError(f"Person not found: {name}")
            meta = self.metadata.setdefault(
                name,
                {
                    "name": name,
                    "id_number": "",
                    "department": "",
                    "notes": "",
                    "photos": [],
                    "enrolled_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            if id_number is not None:
                meta["id_number"] = id_number.strip()
            if department is not None:
                meta["department"] = department.strip()
            if notes is not None:
                meta["notes"] = notes.strip()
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
            self._save_db()
            return {"deleted": name, "vectors_removed": removed_count, "total_vectors": len(self.labels)}

    def detect_faces(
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

    def extract_embedding(self, bgr_img: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        if self.rec_sess is None:
            raise RuntimeError("Recognition ONNX model is not loaded")

        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        tfm, _ = cv2.estimateAffinePartial2D(
            landmarks.astype(np.float32), ARCFACE_REF_LANDMARKS, method=cv2.LMEDS
        )
        if tfm is None:
            aligned = cv2.resize(rgb, (112, 112))
        else:
            aligned = cv2.warpAffine(rgb, tfm, (112, 112), borderValue=(0, 0, 0))

        inp = ((aligned.astype(np.float32) / 255.0) - 0.5) / 0.5
        inp = inp.transpose(2, 0, 1)[None]
        feat = self.rec_sess.run(None, {self.rec_input_name: inp})[0][0].astype(np.float32)
        norm = float(np.linalg.norm(feat)) + 1e-8
        return feat / norm

    def match_embedding(self, feat: np.ndarray, threshold: float) -> Tuple[str, float]:
        if len(self.labels) == 0 or self.embeddings.shape[0] == 0:
            return "Unknown", 0.0
        sims = self.embeddings @ feat
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim >= threshold:
            return self.labels[best_idx], best_sim
        return "Unknown", best_sim

    def enroll_images(
        self,
        name: str,
        image_paths: List[Path],
        id_number: str = "",
        department: str = "",
        notes: str = "",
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
                    "notes": "",
                    "photos": [],
                    "enrolled_at": now_iso,
                },
            )
            if id_number.strip():
                meta["id_number"] = id_number.strip()
            if department.strip():
                meta["department"] = department.strip()
            if notes.strip():
                meta["notes"] = notes.strip()
            meta["photos"].extend(new_photos)
            meta["enrolled_at"] = now_iso

            self._save_db()
            total = len(self.labels)

        return {"added": added, "skipped": skipped, "total_vectors": total}

    def recognize_image(
        self, image_path: Path, output_path: Path, threshold: float = 0.40
    ) -> dict:
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")

        dets = self.detect_faces(img, conf_thresh=0.25)
        annotated = img.copy()
        faces = []

        with self.lock:
            for bbox, det_score, lms in dets:
                feat = self.extract_embedding(img, lms)
                name, sim = self.match_embedding(feat, threshold)
                x1, y1, x2, y2 = [int(v) for v in bbox]
                color = (46, 204, 113) if name != "Unknown" else (60, 76, 231)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                for lx, ly in lms:
                    cv2.circle(annotated, (int(lx), int(ly)), 2, (0, 215, 255), -1)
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
        tracker = FaceTracker(tracker_type=tracker_type, sticky_identity=sticky_identity)

        frame_idx = 0
        total_dets = 0
        matched_names = set()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                dets = self.detect_faces(frame, conf_thresh=0.30)
                tracked = tracker.update(dets, frame)
                total_dets += len(tracked)

                with self.lock:
                    for track_id, bbox, _, lms in tracked:
                        feat = self.extract_embedding(frame, lms)
                        raw_name, raw_sim = self.match_embedding(feat, threshold)
                        name, sim, sticky_held = tracker.resolve_identity(
                            track_id, raw_name, raw_sim
                        )
                        if name != "Unknown":
                            matched_names.add(name)
                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        if name != "Unknown":
                            color = (245, 158, 11) if sticky_held else (46, 204, 113)
                        else:
                            color = (60, 76, 231)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        id_prefix = f"#{track_id} " if track_id is not None else ""
                        hold_suffix = " [track]" if sticky_held else f" ({sim:.2f})"
                        tag = f"{id_prefix}{name}{hold_suffix}"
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
        }
