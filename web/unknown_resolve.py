"""Match saved unknown clusters to the active gallery and record sightings.

The crop stays a capture. It is not added to the enrolled gallery.
"""

import threading
from datetime import datetime, timezone

import numpy as np

_guard = threading.Lock()
_running = False
_again = False
_target = None


def schedule_claim(engine, clusterer, analytics_db, location_lookup=None) -> None:
    """Run the embedding pass in the background. Overlapping calls collapse into one extra run."""
    global _running, _again, _target
    if clusterer is None or engine is None:
        return
    with _guard:
        _target = (engine, clusterer, analytics_db, location_lookup)
        if _running:
            _again = True
            return
        _running = True
    threading.Thread(target=_loop, name="unknown-resolve", daemon=True).start()


def _loop() -> None:
    global _running, _again
    while True:
        with _guard:
            engine, clusterer, analytics_db, location_lookup = _target
        try:
            claim_saved_clusters(engine, clusterer, analytics_db, location_lookup)
        except Exception:
            pass
        with _guard:
            if _again:
                _again = False
                continue
            _running = False
            return


def claim_saved_clusters(engine, clusterer, analytics_db, location_lookup=None) -> int:
    """Drop every cluster whose average embedding clears the active model's threshold."""
    with engine.lock:
        embeddings = getattr(engine, "embeddings", None)
        labels = list(getattr(engine, "labels", []) or [])
        threshold = float(getattr(engine, "threshold", 0.40))
        if embeddings is None or len(embeddings) == 0 or not labels:
            return 0
        gallery = np.asarray(embeddings, dtype=np.float32).copy()
    claimed = clusterer.claim_matching_clusters(gallery, labels, threshold)
    for item in claimed:
        record_resolved_sighting(analytics_db, item, location_lookup)
    return len(claimed)


def record_resolved_sightings(analytics_db, person_name: str, similarity: float, samples, location_lookup=None) -> None:
    """One sighting per track sample. Reuse the original unknown row when it is still there."""
    if analytics_db is None:
        return
    pct = round(float(similarity) * 100.0, 2)
    for sample in samples:
        source_url = sample.get("source_capture_url") or ""
        if source_url and analytics_db.adopt_unknown_sighting(source_url, person_name, pct):
            continue
        record_resolved_sighting(
            analytics_db,
            {
                "person_name": person_name,
                "similarity": similarity,
                "capture_url": sample.get("capture_url") or source_url,
                "camera": sample.get("camera") or "",
                "timestamp": sample.get("timestamp") or "",
                "slot_id": sample.get("slot_id") or 0,
            },
            location_lookup,
        )


def record_resolved_sighting(analytics_db, item: dict, location_lookup=None) -> None:
    if analytics_db is None:
        return
    ts_iso = item.get("timestamp") or ""
    ts = _parse_ts(ts_iso)
    slot_id = int(item.get("slot_id") or 0)
    camera = item.get("camera") or ""
    source, location, lat, lng = "", camera, None, None
    if location_lookup is not None:
        try:
            source, location, lat, lng = location_lookup(slot_id, camera)
        except Exception:
            source, location, lat, lng = "", camera, None, None
    analytics_db.record_sighting(
        person_name=item.get("person_name") or "Unknown",
        is_unknown=False,
        camera=camera or "CAM",
        stream_source=source or "",
        slot_id=slot_id,
        location_name=location or camera or "Unknown Location",
        lat=lat,
        lng=lng,
        similarity=round(float(item.get("similarity") or 0.0) * 100.0, 2),
        capture_url=item.get("capture_url") or "",
        ts=ts,
        ts_iso=ts_iso or None,
    )


def _parse_ts(ts_iso: str):
    if not ts_iso:
        return None
    try:
        parsed = datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except Exception:
        return None
