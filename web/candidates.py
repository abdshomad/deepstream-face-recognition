import json
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from web.recognizers import candidate_paths, legacy_candidate_paths


class UnknownCandidateClusterer:
    """
    Collects Unknown face detections from live streams, clusters them online into
    Candidate Persons using 512-dim ArcFace cosine similarity, and persists them
    to outputs/unknown_candidates.json + outputs/unknown_candidates.npz.
    """

    def __init__(
        self,
        project_root: Path,
        cluster_threshold: float = 0.45,
        max_clusters: int = 120,
        max_samples_per_cluster: int = 12,
        model_id: str = "webface_r50",
    ):
        self.root = project_root
        self.outputs_dir = self.root / "outputs"
        self.cand_img_dir = self.outputs_dir / "candidates"
        self.cand_img_dir.mkdir(parents=True, exist_ok=True)
        self.model_id = model_id
        self.json_path, self.npz_path = candidate_paths(self.root, model_id)

        self.lock = threading.Lock()
        self.cluster_threshold = float(cluster_threshold)
        self.max_clusters = max_clusters
        self.max_samples_per_cluster = max_samples_per_cluster

        self._next_num = 1
        # Each cluster: {id, label, sightings, first_seen, last_seen, cameras: [str], samples: [{id, url, camera, det_score, timestamp}], centroid: np.ndarray, embeddings: [np.ndarray]}
        self.clusters: List[dict] = []
        self._last_save_ts = 0.0
        self._load()

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            v = v / norm
        return v

    def _copy_to_candidates_dir(self, capture_url: str) -> str:
        """Copy capture crop from /outputs/captures/... into /outputs/candidates/... so it persists."""
        if not capture_url:
            return ""
        if capture_url.startswith("/outputs/candidates/"):
            return capture_url
        try:
            rel = capture_url.lstrip("/")
            src = self.root / rel
            if src.exists():
                fname = f"cand_{uuid.uuid4().hex[:10]}{src.suffix or '.jpg'}"
                dest = self.cand_img_dir / fname
                shutil.copy2(src, dest)
                return f"/outputs/candidates/{fname}"
        except Exception:
            pass
        return capture_url

    def _load(self):
        if not self.json_path.exists():
            return
        try:
            meta = json.loads(self.json_path.read_text(encoding="utf-8"))
            self.cluster_threshold = float(meta.get("cluster_threshold", self.cluster_threshold))
            self._next_num = int(meta.get("next_num", 1))
            emb_map: Dict[str, np.ndarray] = {}
            if self.npz_path.exists():
                data = np.load(str(self.npz_path), allow_pickle=False)
                for k in data.files:
                    emb_map[k] = data[k].astype(np.float32)

            loaded = []
            for c in meta.get("clusters", []):
                cid = c["id"]
                embs = []
                valid_samples = []
                for s in c.get("samples", []):
                    key = f"{cid}_{s['id']}"
                    if key in emb_map:
                        embs.append(self._normalize(emb_map[key]))
                        valid_samples.append(s)
                if not embs:
                    continue
                centroid = self._normalize(np.mean(np.stack(embs, axis=0), axis=0))
                loaded.append(
                    {
                        "id": cid,
                        "label": c.get("label", f"Candidate #{self._next_num}"),
                        "library_group": c.get("library_group") or "Friends Cast",
                        "sightings": int(c.get("sightings", len(valid_samples))),
                        "first_seen": c.get("first_seen", ""),
                        "last_seen": c.get("last_seen", ""),
                        "cameras": list(c.get("cameras", [])),
                        "samples": valid_samples,
                        "embeddings": embs,
                        "centroid": centroid,
                    }
                )
            self.clusters = loaded
        except Exception:
            self.clusters = []

    def _save_locked(self, force: bool = False):
        now = time.time()
        if not force and (now - self._last_save_ts) < 2.0:
            return
        self._last_save_ts = now
        try:
            meta_clusters = []
            emb_dict: Dict[str, np.ndarray] = {}
            for c in self.clusters:
                meta_clusters.append(
                    {
                        "id": c["id"],
                        "label": c["label"],
                        "library_group": c.get("library_group") or "Friends Cast",
                        "sightings": c["sightings"],
                        "first_seen": c["first_seen"],
                        "last_seen": c["last_seen"],
                        "cameras": c["cameras"],
                        "samples": c["samples"],
                    }
                )
                for s, e in zip(c["samples"], c["embeddings"]):
                    emb_dict[f"{c['id']}_{s['id']}"] = e.astype(np.float32)

            payload = {
                "cluster_threshold": self.cluster_threshold,
                "next_num": self._next_num,
                "clusters": meta_clusters,
            }
            tmp_json = self.json_path.with_suffix(".json.tmp")
            tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_json.replace(self.json_path)

            if emb_dict:
                np.savez(str(self.npz_path), **emb_dict)
            elif self.npz_path.exists():
                self.npz_path.unlink(missing_ok=True)
        except Exception:
            pass

    def add_unknown(
        self,
        embedding: np.ndarray,
        capture_url: str,
        camera: str,
        det_score: float = 0.0,
        timestamp: Optional[str] = None,
        library_group: str = "Friends Cast",
        track_id: Optional[int] = None,
        slot_id: Optional[int] = None,
        run_id: Optional[int] = None,
    ) -> Optional[dict]:
        if embedding is None or not capture_url:
            return None
        feat = self._normalize(embedding)
        if feat.size != 512:
            return None
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        lg = (library_group or "Friends Cast").strip() or "Friends Cast"
        persisted_url = self._copy_to_candidates_dir(capture_url)
        sample_id = uuid.uuid4().hex[:8]
        sample = {
            "id": sample_id,
            "url": persisted_url,
            "camera": camera or "Unknown Camera",
            "library_group": lg,
            "det_score": round(float(det_score), 4),
            "timestamp": ts,
            "source_capture_url": capture_url,
        }
        if track_id is not None:
            sample["track_id"] = int(track_id)
        if slot_id is not None:
            sample["slot_id"] = int(slot_id)
        if run_id is not None:
            sample["run_id"] = int(run_id)

        with self.lock:
            best_idx = -1
            best_sim = -1.0
            for idx, c in enumerate(self.clusters):
                if (c.get("library_group") or "Friends Cast") != lg:
                    continue
                sim = float(np.dot(c["centroid"], feat))
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx

            if best_idx >= 0 and best_sim >= self.cluster_threshold:
                c = self.clusters[best_idx]
                c["sightings"] += 1
                c["last_seen"] = ts
                if camera and camera not in c["cameras"]:
                    c["cameras"].append(camera)
                if len(c["samples"]) < self.max_samples_per_cluster:
                    c["samples"].append(sample)
                    c["embeddings"].append(feat)
                else:
                    # Replace the lowest det_score sample if this one is sharper, else keep newest slot
                    worst_i = min(range(len(c["samples"])), key=lambda k: c["samples"][k].get("det_score", 0.0))
                    if sample["det_score"] >= c["samples"][worst_i].get("det_score", 0.0):
                        old_url = c["samples"][worst_i].get("url", "")
                        c["samples"][worst_i] = sample
                        c["embeddings"][worst_i] = feat
                        self._unlink_cand_image(old_url)
                    else:
                        self._unlink_cand_image(persisted_url)
                c["centroid"] = self._normalize(np.mean(np.stack(c["embeddings"], axis=0), axis=0))
                res = {"id": c["id"], "label": c["label"], "matched_sim": round(best_sim, 4)}
            else:
                if len(self.clusters) >= self.max_clusters:
                    # Evict oldest least-seen cluster
                    evict_i = min(
                        range(len(self.clusters)),
                        key=lambda k: (self.clusters[k]["sightings"], self.clusters[k]["last_seen"]),
                    )
                    evicted = self.clusters.pop(evict_i)
                    for s in evicted["samples"]:
                        self._unlink_cand_image(s.get("url", ""))

                cid = f"cand_{uuid.uuid4().hex[:8]}"
                label = f"Candidate #{self._next_num}"
                self._next_num += 1
                new_cluster = {
                    "id": cid,
                    "label": label,
                    "library_group": lg,
                    "sightings": 1,
                    "first_seen": ts,
                    "last_seen": ts,
                    "cameras": [camera] if camera else [],
                    "samples": [sample],
                    "embeddings": [feat],
                    "centroid": feat,
                }
                self.clusters.append(new_cluster)
                res = {"id": cid, "label": label, "matched_sim": 1.0}

            self._save_locked(force=False)
            return res

    def _unlink_cand_image(self, url: str):
        if url and url.startswith("/outputs/candidates/"):
            try:
                (self.root / url.lstrip("/")).unlink(missing_ok=True)
            except Exception:
                pass

    def list_candidates(self) -> dict:
        with self.lock:
            items = []
            for c in sorted(self.clusters, key=lambda x: (x["sightings"], x["last_seen"]), reverse=True):
                # Pick highest-det_score sample as cover portrait
                best_sample = max(c["samples"], key=lambda s: s.get("det_score", 0.0))
                items.append(
                    {
                        "id": c["id"],
                        "label": c["label"],
                        "library_group": c.get("library_group") or "Friends Cast",
                        "sightings": c["sightings"],
                        "sample_count": len(c["samples"]),
                        "first_seen": c["first_seen"],
                        "last_seen": c["last_seen"],
                        "cameras": list(c["cameras"]),
                        "cover_url": best_sample["url"],
                        "samples": list(c["samples"]),
                    }
                )
            return {
                "total_candidates": len(items),
                "total_samples": sum(x["sample_count"] for x in items),
                "cluster_threshold": self.cluster_threshold,
                "candidates": items,
            }

    def recluster(self, new_threshold: float) -> dict:
        thresh = max(0.20, min(0.85, float(new_threshold)))
        with self.lock:
            self.cluster_threshold = thresh
            all_pairs: List[Tuple[dict, np.ndarray, str]] = []
            for c in self.clusters:
                c_lg = c.get("library_group") or "Friends Cast"
                for s, e in zip(c["samples"], c["embeddings"]):
                    s_lg = s.get("library_group") or c_lg
                    all_pairs.append((s, e, s_lg))

            # Sort by timestamp ascending for deterministic grouping
            all_pairs.sort(key=lambda pair: pair[0].get("timestamp", ""))
            new_clusters: List[dict] = []
            num = 1
            for s, feat, s_lg in all_pairs:
                best_i = -1
                best_sim = -1.0
                for idx, nc in enumerate(new_clusters):
                    if nc.get("library_group") != s_lg:
                        continue
                    sim = float(np.dot(nc["centroid"], feat))
                    if sim > best_sim:
                        best_sim = sim
                        best_i = idx
                if best_i >= 0 and best_sim >= thresh:
                    nc = new_clusters[best_i]
                    nc["sightings"] += 1
                    nc["last_seen"] = max(nc["last_seen"], s.get("timestamp", ""))
                    cam = s.get("camera", "")
                    if cam and cam not in nc["cameras"]:
                        nc["cameras"].append(cam)
                    if len(nc["samples"]) < self.max_samples_per_cluster:
                        nc["samples"].append(s)
                        nc["embeddings"].append(feat)
                        nc["centroid"] = self._normalize(np.mean(np.stack(nc["embeddings"], axis=0), axis=0))
                else:
                    cid = f"cand_{uuid.uuid4().hex[:8]}"
                    new_clusters.append(
                        {
                            "id": cid,
                            "label": f"Candidate #{num}",
                            "library_group": s_lg,
                            "sightings": 1,
                            "first_seen": s.get("timestamp", ""),
                            "last_seen": s.get("timestamp", ""),
                            "cameras": [s["camera"]] if s.get("camera") else [],
                            "samples": [s],
                            "embeddings": [feat],
                            "centroid": feat,
                        }
                    )
                    num += 1
            self.clusters = new_clusters
            self._next_num = num
            self._save_locked(force=True)
        return self.list_candidates()

    def get_candidate_centroid(self, cid: str) -> Optional[np.ndarray]:
        with self.lock:
            for c in self.clusters:
                if c["id"] == cid:
                    return c["centroid"].copy()
        return None

    def pop_candidate(self, cid: str) -> Optional[dict]:
        with self.lock:
            for idx, c in enumerate(self.clusters):
                if c["id"] == cid:
                    removed = self.clusters.pop(idx)
                    self._save_locked(force=True)
                    return removed
        return None

    def pop_sample(self, source_cluster_id: str, sample_id: str) -> Optional[dict]:
        """Remove and return a single sample + embedding from a candidate cluster."""
        with self.lock:
            src_idx = -1
            for i, c in enumerate(self.clusters):
                if c["id"] == source_cluster_id:
                    src_idx = i
                    break
            if src_idx < 0:
                return None
            src = self.clusters[src_idx]
            s_idx = -1
            for j, s in enumerate(src["samples"]):
                if s.get("id") == sample_id:
                    s_idx = j
                    break
            if s_idx < 0:
                return None
            sample = src["samples"].pop(s_idx)
            emb = src["embeddings"].pop(s_idx)
            lg = src.get("library_group") or "Friends Cast"
            cluster_removed = False
            if not src["samples"]:
                self.clusters.pop(src_idx)
                cluster_removed = True
            else:
                src["sightings"] = max(len(src["samples"]), src["sightings"] - 1)
                src["centroid"] = self._normalize(np.mean(np.stack(src["embeddings"], axis=0), axis=0))
            self._save_locked(force=True)
            return {
                "sample": sample,
                "embedding": emb,
                "library_group": lg,
                "cluster_removed": cluster_removed,
            }

    def move_sample(self, source_cluster_id: str, sample_id: str, target_cluster_id: str) -> dict:
        """Move a single unknown image sample from source_cluster_id to target_cluster_id (or '__new__')."""
        with self.lock:
            src_idx = -1
            tgt_idx = -1
            for i, c in enumerate(self.clusters):
                if c["id"] == source_cluster_id:
                    src_idx = i
                if c["id"] == target_cluster_id:
                    tgt_idx = i
            if src_idx < 0:
                raise KeyError(f"Source cluster not found: {source_cluster_id}")
            if target_cluster_id != "__new__":
                if target_cluster_id == source_cluster_id:
                    return {"status": "noop", "target_cluster_id": target_cluster_id}
                if tgt_idx < 0:
                    raise KeyError(f"Target cluster not found: {target_cluster_id}")

            src = self.clusters[src_idx]
            s_idx = -1
            for j, s in enumerate(src["samples"]):
                if s.get("id") == sample_id:
                    s_idx = j
                    break
            if s_idx < 0:
                raise KeyError(f"Sample not found: {sample_id}")

            sample = src["samples"].pop(s_idx)
            emb = src["embeddings"].pop(s_idx)
            src_lg = src.get("library_group") or "Friends Cast"

            if target_cluster_id == "__new__":
                new_cid = f"cand_{uuid.uuid4().hex[:8]}"
                new_label = f"Candidate #{self._next_num}"
                self._next_num += 1
                sample["library_group"] = src_lg
                new_cluster = {
                    "id": new_cid,
                    "label": new_label,
                    "library_group": src_lg,
                    "sightings": 1,
                    "first_seen": sample.get("timestamp", ""),
                    "last_seen": sample.get("timestamp", ""),
                    "cameras": [sample["camera"]] if sample.get("camera") else [],
                    "samples": [sample],
                    "embeddings": [emb],
                    "centroid": emb,
                }
                self.clusters.append(new_cluster)
                final_target_id = new_cid
                final_target_label = new_label
            else:
                tgt = self.clusters[tgt_idx]
                tgt_lg = tgt.get("library_group") or "Friends Cast"
                sample["library_group"] = tgt_lg
                tgt["samples"].append(sample)
                tgt["embeddings"].append(emb)
                tgt["sightings"] = max(len(tgt["samples"]), tgt["sightings"] + 1)
                ts = sample.get("timestamp", "")
                if ts:
                    tgt["last_seen"] = max(tgt.get("last_seen", ""), ts)
                cam = sample.get("camera", "")
                if cam and cam not in tgt["cameras"]:
                    tgt["cameras"].append(cam)
                tgt["centroid"] = self._normalize(np.mean(np.stack(tgt["embeddings"], axis=0), axis=0))
                final_target_id = tgt["id"]
                final_target_label = tgt["label"]

            cluster_removed = False
            if not src["samples"]:
                self.clusters.pop(src_idx)
                cluster_removed = True
            else:
                src["sightings"] = max(len(src["samples"]), src["sightings"] - 1)
                src["centroid"] = self._normalize(np.mean(np.stack(src["embeddings"], axis=0), axis=0))

            self._save_locked(force=True)
            return {
                "status": "moved",
                "source_cluster_id": source_cluster_id,
                "target_cluster_id": final_target_id,
                "target_cluster_label": final_target_label,
                "sample_id": sample_id,
                "source_removed": cluster_removed,
            }

    def build_graph(
        self,
        known_persons: List[dict],
        threshold: float = 0.45,
        library_group: str = "",
        max_unknown_nodes: int = 220,
        max_edges_per_node: int = 6,
    ) -> dict:
        """Build a similarity network graph of individual unknown image nodes + known person nodes."""
        thresh = max(0.20, min(0.95, float(threshold)))
        lg_filter = (library_group or "").strip()
        if lg_filter.upper() == "ALL":
            lg_filter = ""

        nodes: List[dict] = []
        vecs: List[np.ndarray] = []
        clusters_summary: List[dict] = []

        with self.lock:
            sorted_clusters = sorted(
                self.clusters,
                key=lambda x: (x["sightings"], x["last_seen"]),
                reverse=True,
            )
            unk_count = 0
            for c in sorted_clusters:
                c_lg = c.get("library_group") or "Friends Cast"
                if lg_filter and c_lg != lg_filter:
                    continue
                if unk_count >= max_unknown_nodes:
                    break
                added_for_cluster = 0
                for s, emb in zip(c["samples"], c["embeddings"]):
                    if unk_count >= max_unknown_nodes:
                        break
                    nid = f"unk:{c['id']}:{s['id']}"
                    nodes.append(
                        {
                            "id": nid,
                            "type": "unknown",
                            "cluster_id": c["id"],
                            "cluster_label": c["label"],
                            "sample_id": s["id"],
                            "label": c["label"],
                            "url": s.get("url", ""),
                            "camera": s.get("camera", ""),
                            "det_score": s.get("det_score", 0.0),
                            "timestamp": s.get("timestamp", ""),
                            "library_group": c_lg,
                            "sightings": c["sightings"],
                        }
                    )
                    vecs.append(emb)
                    unk_count += 1
                    added_for_cluster += 1
                if added_for_cluster > 0:
                    clusters_summary.append(
                        {
                            "id": c["id"],
                            "label": c["label"],
                            "library_group": c_lg,
                            "sample_count": added_for_cluster,
                            "sightings": c["sightings"],
                        }
                    )

        known_count = 0
        for kp in known_persons:
            cvec = kp.get("centroid")
            if cvec is None:
                continue
            nodes.append(
                {
                    "id": f"known:{kp['name']}",
                    "type": "known",
                    "name": kp["name"],
                    "label": kp["name"],
                    "url": kp.get("thumb_url", ""),
                    "samples": kp.get("samples", 0),
                    "department": kp.get("department", ""),
                    "library_group": kp.get("library_group") or "Friends Cast",
                }
            )
            vecs.append(self._normalize(cvec))
            known_count += 1

        edges: List[dict] = []
        n = len(nodes)
        if n >= 2:
            mat = np.stack(vecs, axis=0).astype(np.float32)
            sim_mat = mat @ mat.T
            np.fill_diagonal(sim_mat, -1.0)
            seen_pairs = set()
            for i in range(n):
                row = sim_mat[i]
                cand_js = np.where(row >= thresh)[0]
                if cand_js.size == 0:
                    continue
                if cand_js.size > max_edges_per_node:
                    top_part = np.argpartition(row[cand_js], -max_edges_per_node)[-max_edges_per_node:]
                    cand_js = cand_js[top_part]
                for j in cand_js:
                    a, b = (i, int(j)) if i < int(j) else (int(j), i)
                    if (a, b) in seen_pairs:
                        continue
                    seen_pairs.add((a, b))
                    edges.append(
                        {
                            "source": nodes[a]["id"],
                            "target": nodes[b]["id"],
                            "weight": round(float(sim_mat[a, b]), 4),
                        }
                    )

        return {
            "threshold": thresh,
            "library_group": lg_filter or "ALL",
            "total_unknown_nodes": unk_count,
            "total_known_nodes": known_count,
            "clusters": clusters_summary,
            "nodes": nodes,
            "edges": edges,
        }

    def claim_matching_clusters(self, embeddings: np.ndarray, labels: List[str], threshold: float) -> List[dict]:
        """Drop a whole cluster when its average embedding clears the active threshold."""
        gallery = np.asarray(embeddings, dtype=np.float32)
        if gallery.ndim != 2 or gallery.shape[0] == 0 or gallery.shape[1] != 512:
            return []
        if len(labels) != gallery.shape[0]:
            return []
        norms = np.linalg.norm(gallery, axis=1, keepdims=True)
        gallery = gallery / np.maximum(norms, 1e-8)
        threshold = float(threshold)
        claimed: List[dict] = []
        with self.lock:
            kept = []
            for cluster in self.clusters:
                centroid = self._normalize(cluster["centroid"])
                sims = gallery @ centroid
                best_i = int(np.argmax(sims))
                best_sim = float(sims[best_i])
                person = labels[best_i]
                if person and person != "Unknown" and best_sim >= threshold:
                    best_sample = max(cluster["samples"], key=lambda s: s.get("det_score", 0.0))
                    claimed.append(
                        {
                            "cluster_id": cluster["id"],
                            "person_name": person,
                            "similarity": best_sim,
                            "capture_url": self._durable_capture(best_sample.get("url", "")),
                            "camera": best_sample.get("camera") or (cluster["cameras"][0] if cluster.get("cameras") else ""),
                            "timestamp": best_sample.get("timestamp") or cluster.get("last_seen") or "",
                            "slot_id": int(best_sample.get("slot_id") or 0),
                        }
                    )
                    for sample in cluster["samples"]:
                        self._unlink_cand_image(sample.get("url", ""))
                else:
                    kept.append(cluster)
            self.clusters = kept
            if claimed:
                self._save_locked(force=True)
        return claimed

    def take_track_samples(self, slot_id: int, run_id: int, track_id: int) -> List[dict]:
        """Remove only this playback's samples for one track. Delete a cluster when it is empty."""
        if run_id is None or track_id is None:
            return []
        slot_id = int(slot_id)
        run_id = int(run_id)
        track_id = int(track_id)
        taken: List[dict] = []
        with self.lock:
            kept = []
            changed = False
            for cluster in self.clusters:
                keep_samples = []
                keep_embs = []
                removed_here = 0
                for sample, emb in zip(cluster["samples"], cluster["embeddings"]):
                    if (
                        sample.get("slot_id") is not None
                        and sample.get("run_id") == run_id
                        and int(sample.get("slot_id")) == slot_id
                        and sample.get("track_id") == track_id
                    ):
                        capture_url = sample.get("source_capture_url") or ""
                        if not capture_url:
                            capture_url = self._durable_capture(sample.get("url", ""))
                        taken.append(
                            {
                                "id": sample.get("id"),
                                "capture_url": capture_url,
                                "source_capture_url": sample.get("source_capture_url") or "",
                                "camera": sample.get("camera") or "",
                                "timestamp": sample.get("timestamp") or "",
                                "slot_id": slot_id,
                                "det_score": sample.get("det_score", 0.0),
                            }
                        )
                        self._unlink_cand_image(sample.get("url", ""))
                        removed_here += 1
                        changed = True
                    else:
                        keep_samples.append(sample)
                        keep_embs.append(emb)
                if not keep_samples:
                    continue
                cluster["samples"] = keep_samples
                cluster["embeddings"] = keep_embs
                cluster["centroid"] = self._normalize(np.mean(np.stack(keep_embs, axis=0), axis=0))
                cluster["sightings"] = max(len(keep_samples), int(cluster.get("sightings", 0)) - removed_here)
                kept.append(cluster)
            self.clusters = kept
            if changed:
                self._save_locked(force=True)
        return taken

    def _durable_capture(self, url: str) -> str:
        """Copy a candidate crop into captures so a sighting still has an image after the cluster is removed."""
        if not url:
            return ""
        if url.startswith("/outputs/captures/"):
            return url
        try:
            src = self.root / url.lstrip("/")
            if not src.is_file():
                return url
            dest_dir = self.outputs_dir / "captures"
            dest_dir.mkdir(parents=True, exist_ok=True)
            fname = f"resolved_{uuid.uuid4().hex[:10]}{src.suffix or '.jpg'}"
            shutil.copy2(src, dest_dir / fname)
            return f"/outputs/captures/{fname}"
        except Exception:
            return url

    def dismiss_candidate(self, cid: str) -> bool:
        with self.lock:
            for idx, c in enumerate(self.clusters):
                if c["id"] == cid:
                    removed = self.clusters.pop(idx)
                    for s in removed["samples"]:
                        self._unlink_cand_image(s.get("url", ""))
                    self._save_locked(force=True)
                    return True
        return False

    @staticmethod
    def copy_legacy_once(project_root: Path) -> None:
        """Copy the untouched candidate files once into the WebFace-R50 names."""
        dest_json, dest_npz = candidate_paths(project_root, "webface_r50")
        legacy_json, legacy_npz = legacy_candidate_paths(project_root)
        dest_json.parent.mkdir(parents=True, exist_ok=True)
        if not dest_json.exists() and legacy_json.exists():
            shutil.copy2(legacy_json, dest_json)
        if not dest_npz.exists() and legacy_npz.exists():
            shutil.copy2(legacy_npz, dest_npz)

    def files_ready(self, model_id: str) -> bool:
        json_path, _npz_path = candidate_paths(self.root, model_id)
        return json_path.exists()

    def activate(self, model_id: str):
        with self.lock:
            self.model_id = model_id
            self.json_path, self.npz_path = candidate_paths(self.root, model_id)
            self.clusters = []
            self._next_num = 1
            self._load()

    def _sample_image(self, url: str):
        if not url:
            return None
        path = self.root / url.lstrip("/")
        if not path.is_file():
            return None
        image = cv2.imread(str(path))
        if image is None or image.size == 0:
            return None
        return image

    def _clusters_from_json(self, json_path: Path) -> List[dict]:
        if not json_path.exists():
            return []
        try:
            meta = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        loaded = []
        for cluster in meta.get("clusters", []):
            samples = list(cluster.get("samples") or [])
            if not samples:
                continue
            loaded.append(
                {
                    "id": cluster.get("id") or uuid.uuid4().hex[:8],
                    "label": cluster.get("label") or "Candidate",
                    "library_group": cluster.get("library_group") or "Friends Cast",
                    "sightings": int(cluster.get("sightings", len(samples))),
                    "first_seen": cluster.get("first_seen", ""),
                    "last_seen": cluster.get("last_seen", ""),
                    "cameras": list(cluster.get("cameras") or []),
                    "samples": samples,
                }
            )
        return loaded

    def rebuild_files(
        self,
        model_id: str,
        embed_bgr: Callable,
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> List[str]:
        """Re-embed sample images into this model's candidate files.

        Existing model files are left as they are. Samples whose image is missing
        or has no detectable face are dropped from the new file.
        """
        dest_json, dest_npz = candidate_paths(self.root, model_id)
        if dest_json.exists():
            return []

        with self.lock:
            self._save_locked(force=True)
            if self.clusters:
                source = []
                for cluster in self.clusters:
                    source.append(
                        {
                            "id": cluster["id"],
                            "label": cluster["label"],
                            "library_group": cluster.get("library_group") or "Friends Cast",
                            "sightings": cluster["sightings"],
                            "first_seen": cluster["first_seen"],
                            "last_seen": cluster["last_seen"],
                            "cameras": list(cluster["cameras"]),
                            "samples": list(cluster["samples"]),
                        }
                    )
            else:
                r50_json, _r50_npz = candidate_paths(self.root, "webface_r50")
                legacy_json, _legacy_npz = legacy_candidate_paths(self.root)
                source = self._clusters_from_json(r50_json) or self._clusters_from_json(legacy_json)

        sample_count = sum(len(cluster["samples"]) for cluster in source)
        dropped: List[str] = []
        built = []
        emb_dict: Dict[str, np.ndarray] = {}
        done = 0
        for cluster in source:
            kept_samples = []
            kept_embs = []
            for sample in cluster["samples"]:
                done += 1
                if progress:
                    progress(done, sample_count)
                image = self._sample_image(str(sample.get("url") or ""))
                if image is None:
                    dropped.append(f"{cluster['label']}: missing image")
                    continue
                feat = embed_bgr(image)
                if feat is None:
                    dropped.append(f"{cluster['label']}: no face detected")
                    continue
                vec = self._normalize(feat)
                if vec.size != 512:
                    dropped.append(f"{cluster['label']}: bad embedding")
                    continue
                kept_samples.append(sample)
                kept_embs.append(vec)
                emb_dict[f"{cluster['id']}_{sample['id']}"] = vec.astype(np.float32)
            if not kept_samples:
                continue
            built.append({**cluster, "samples": kept_samples, "embeddings": kept_embs})

        meta_clusters = []
        for cluster in built:
            meta_clusters.append(
                {
                    "id": cluster["id"],
                    "label": cluster["label"],
                    "library_group": cluster.get("library_group") or "Friends Cast",
                    "sightings": cluster["sightings"],
                    "first_seen": cluster["first_seen"],
                    "last_seen": cluster["last_seen"],
                    "cameras": cluster["cameras"],
                    "samples": cluster["samples"],
                }
            )
        payload = {
            "cluster_threshold": self.cluster_threshold,
            "next_num": self._next_num,
            "model_id": model_id,
            "clusters": meta_clusters,
        }
        dest_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_json = dest_json.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_json.replace(dest_json)
        if emb_dict:
            partial = dest_npz.with_name(dest_npz.name + ".partial.npz")
            np.savez(str(partial), **emb_dict)
            partial.replace(dest_npz)
        elif dest_npz.exists():
            dest_npz.unlink(missing_ok=True)
        return dropped

    def clear_all(self) -> int:
        with self.lock:
            count = len(self.clusters)
            for c in self.clusters:
                for s in c["samples"]:
                    self._unlink_cand_image(s.get("url", ""))
            self.clusters = []
            self._next_num = 1
            self._save_locked(force=True)
            return count
