# Compute-Preserving Face Recognition Strategy (Track-ID Caching)

## Overview

Running face recognition (ArcFace / WebFace-R50 feature extraction + vector matching) on every detected face on every video frame is expensive and redundant when a face tracker already maintains persistent **`track_id`**s across frames.

This service uses **Ultralytics Tracking** (`ByteTrack` / `BoT-SORT`) together with a **track-aware Face Recognition (FR) scheduling policy** that skips FR inference on already-recognized tracks and throttles retries on `Unknown` tracks.

### Observed Impact (`Friends.mp4` Benchmark)
| Metric | Before (FR every frame) | After (Track-ID FR Skipping) |
| :--- | :---: | :---: |
| Throughput | ~5.4–6.4 FPS | **20.0 FPS** (>3× speedup) |
| FR Calls Executed | 159 / 159 detections | **8 / 159 detections** |
| FR Calls Skipped | 0 (0%) | **151 (95.0% saved)** |

---

## Decision Flow

```mermaid
flowchart TD
    A["Face Detected + Assigned track_id (ByteTrack / BoT-SORT)"] --> B{"Is track_id Locked?"}
    B -- Yes --> C{"frames since last FR >= 150?"}
    C -- No --> D["SKIP FR Inference\nReuse locked name, similarity & metadata\n(fr_skipped += 1)"]
    C -- Yes --> E["Run Safety Re-check FR\n(fr_run += 1)"]
    E --> F{"Matched person?"}
    F -- "Same person" --> G["Refresh best_sim & reset 150-frame timer"]
    F -- "Different person AND sim > best_sim + 0.05" --> H["Update lock to new person"]
    F -- "Unknown or weaker match" --> I["Keep locked name (sticky_held = true)"]

    B -- No --> J{"Pending consensus hit > 0?"}
    J -- Yes --> K["Run FR immediately to confirm"]
    J -- No --> L{"frame_idx >= next_fr_frame?"}
    L -- No --> M["SKIP FR Inference (Unknown backoff)\nReturn cached Unknown (fr_skipped += 1)"]
    L -- Yes --> K

    K --> N{"FR matched enrolled person?"}
    N -- Yes --> O["Increment consistent hit count\nLock track when hits >= 2"]
    N -- No --> P["Reset pending hits\nAdvance exponential backoff:\n+4, +10, +30, +60 frames"]
```

---

## Policy Rules & Defaults

Implemented in `FaceTracker` (`web/tracker.py`):

1. **Consensus Locking (`confirm_hits = 2`)**
   - A new `track_id` must match the **same** enrolled person on **2 consistent FR evaluations** before becoming locked.
   - If a track has `1` hit (`pending_hits > 0`), FR runs immediately on the next frame to confirm quickly.
   - Prevents a single-frame false positive from permanently locking onto a track.

2. **Skip FR on Locked Tracks + Periodic Safety Re-check (`reverify_interval = 150`)**
   - Once locked (`locked = True`), `should_run_fr(track_id, frame_idx)` returns `False` and both `extract_embedding()` and `match_embedding()` are **completely skipped**.
   - Every **150 frames**, one safety re-check runs to guard against rare tracker ID switches:
     - **Same person**: refreshes `best_sim` and resets the 150-frame timer.
     - **Unknown** (e.g., side profile, blur, partial occlusion): **keeps the locked person's name** (`sticky_held = True`).
     - **Different enrolled person**: only replaces the lock if the new match exceeds the locked score by a strict margin (`similarity > best_sim + 0.05`).

3. **Exponential Backoff on `Unknown` Tracks**
   - Unrecognized tracks (e.g., passersby not in the database) do not run FR on every frame.
   - Retry delays follow `UNKNOWN_BACKOFF_DELTAS = (4, 10, 30, 60)` — evaluating FR at relative frame offsets **`1, 5, 15, 45`**, then every **`60` frames** thereafter.

4. **Smart Cache Invalidation**
   - **New person enrolled (`POST /api/faces/enroll`)**: calls `invalidate_unknowns()`, resetting backoff timers on all unlocked/`Unknown` tracks so newly enrolled people in frame are recognized immediately while keeping existing locked tracks intact.
   - **Person deleted or DB cleared (`DELETE /api/faces/{name}`, `DELETE /api/faces`)**: calls `invalidate_all_identities()`, clearing all track locks and backoffs without resetting tracker IDs.
   - **Threshold slider changed significantly (`PATCH /api/stream/config`, `|Δ| ≥ 0.05`)**: calls `invalidate_all_identities()` so active tracks re-evaluate under the new threshold.
   - **Video loop or playlist item change**: calls `tracker.reset()` to start clean on the new scene.

---

## Codebase Integration & Telemetry

- **Core Logic**: `web/tracker.py` (`FaceTracker.should_run_fr`, `get_cached_identity`, `record_fr_result`, `invalidate_unknowns`, `invalidate_all_identities`, `get_fr_stats`)
- **Live Video / RTSP / YouTube Stream**: `web/stream.py` (`LiveStreamManager._worker`, `on_face_enrolled`, `on_faces_changed`, `update_config`)
- **Export MP4 Pipeline**: `web/engine.py` (`FaceRecognitionEngine.process_video`)
- **API Hooks**: `web/app.py` (`POST /api/faces/enroll`, `DELETE /api/faces/{name}`, `DELETE /api/faces`, `GET /api/stream/status`)
- **UI Telemetry**: `web/static/index.html` displays a live **`FR Saved: XX%`** badge in the stream HUD (hovering shows `FR skipped` vs `FR run` counts).

### Telemetry Fields (`GET /api/stream/status`)
```json
{
  "fr_run": 8,
  "fr_skipped": 151,
  "fr_saved_pct": 95.0
}
```
