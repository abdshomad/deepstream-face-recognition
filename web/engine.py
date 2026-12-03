import json
import os
import re
import subprocess
import threading
import uuid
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
        self.poi_path = self.root / "outputs" / "poi_libraries.json"
        self.thumb_dir = self.root / "outputs" / "thumbnails"
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        self.labels_path = self.root / "labels.txt"
        self.lock = threading.RLock()

        self.det_sess: Optional[ort.InferenceSession] = None
        self.rec_sess: Optional[ort.InferenceSession] = None
        self.det_input_name = "images"
        self.rec_input_name = "input.1"
        self.active_provider = "CPU"
        self.providers = ort.get_available_providers()
        self._load_models()

        self.embeddings = np.zeros((0, 512), dtype=np.float32)
        self.labels: List[str] = []
        self.metadata: Dict[str, dict] = {}
        self.poi_libraries: Dict[str, dict] = {}
        self._load_db()
        self._load_poi_libraries()

    def _load_models(self):
        # Allow onnxruntime-gpu to discover CUDA/cuDNN shared libs bundled with PyTorch/system
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass
        self.providers = ort.get_available_providers()

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        preferred = []
        if "CUDAExecutionProvider" in self.providers:
            preferred.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                )
            )
        preferred.append("CPUExecutionProvider")

        if self.det_path.exists():
            self.det_sess = ort.InferenceSession(
                str(self.det_path), sess_options=sess_opts, providers=preferred
            )
            self.det_input_name = self.det_sess.get_inputs()[0].name
        if self.rec_path.exists():
            self.rec_sess = ort.InferenceSession(
                str(self.rec_path), sess_options=sess_opts, providers=preferred
            )
            self.rec_input_name = self.rec_sess.get_inputs()[0].name

        if self.det_sess is not None and "CUDAExecutionProvider" in self.det_sess.get_providers():
            self.active_provider = "CUDA GPU"
        else:
            self.active_provider = "CPU"

        # Warm up both sessions so CUDA kernels are initialized before first request
        try:
            if self.det_sess is not None:
                dummy_det = np.zeros((1, 3, 640, 640), dtype=np.float32)
                self.det_sess.run(None, {self.det_input_name: dummy_det})
            if self.rec_sess is not None:
                dummy_rec = np.zeros((1, 3, 112, 112), dtype=np.float32)
                self.rec_sess.run(None, {self.rec_input_name: dummy_rec})
        except Exception:
            pass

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
            for p in [self.db_path, self.labels_path, self.meta_path]:
                if p.exists():
                    p.unlink()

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
        if img is None:
            return None
        dets = self.detect_faces(img, conf_thresh=0.15)
        if not dets:
            return None
        _, _, lms = max(dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
        return self.extract_embedding(img, lms)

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

    def _align_and_preprocess(self, rgb_img: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        tfm, _ = cv2.estimateAffinePartial2D(
            landmarks.astype(np.float32), ARCFACE_REF_LANDMARKS, method=cv2.LMEDS
        )
        if tfm is None:
            aligned = cv2.resize(rgb_img, (112, 112))
        else:
            aligned = cv2.warpAffine(rgb_img, tfm, (112, 112), borderValue=(0, 0, 0))
        inp = ((aligned.astype(np.float32) / 255.0) - 0.5) / 0.5
        return inp.transpose(2, 0, 1)

    def extract_embedding(self, bgr_img: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        return self.extract_embeddings_batch(bgr_img, [landmarks])[0]

    def extract_embeddings_batch(
        self, bgr_img: np.ndarray, landmarks_list: List[np.ndarray]
    ) -> np.ndarray:
        if self.rec_sess is None:
            raise RuntimeError("Recognition ONNX model is not loaded")
        if not landmarks_list:
            return np.zeros((0, 512), dtype=np.float32)

        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        batch = np.stack(
            [self._align_and_preprocess(rgb, lms) for lms in landmarks_list], axis=0
        ).astype(np.float32)
        feats = self.rec_sess.run(None, {self.rec_input_name: batch})[0].astype(np.float32)
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
        return feats / norms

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
                    fr_needed = []
                    resolved = {}
                    for i, (track_id, bbox, _, lms) in enumerate(tracked):
                        if not tracker.should_run_fr(track_id, frame_idx):
                            resolved[i] = tracker.get_cached_identity(track_id)
                        else:
                            fr_needed.append((i, track_id, lms))

                    if fr_needed:
                        batch_feats = self.extract_embeddings_batch(
                            frame, [item[2] for item in fr_needed]
                        )
                        for (i, track_id, _), feat in zip(fr_needed, batch_feats):
                            raw_name, raw_sim = self.match_embedding(feat, threshold)
                            resolved[i] = tracker.record_fr_result(
                                track_id, frame_idx, raw_name, raw_sim
                            )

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
            **tracker.get_fr_stats(),
        }
