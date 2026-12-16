# End-to-End Performance & Compute-Preserving FR Strategy

## Overview

This document combines the GPU speedup architecture and the track-aware Face Recognition (FR) compute-preservation strategy implemented on the **NVIDIA L40 (CUDA 12.8)** host to maximize throughput, minimize latency, and eliminate redundant FR inference across live RTSP/YouTube streams and VOD playback.

### Measured Before vs. After Benchmarks (`Friends.mp4` + `docs/A.png`)

| Stage / Metric | Baseline (CPU, FR every frame) | CPU + Track-ID FR Skipping | **GPU + Batched FR + Lean Stream** | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Face Detection (`yolov7-tiny41-nms.onnx`) | 51.7 ms | 51.7 ms | **4.25 ms** | **12.2×** |
| Face Recognition (`webface_r50`, batch=1) | 124.7 ms | 124.7 ms | **2.04 ms** | **61.1×** |
| Batched FR (`webface_r50`, batch=4) | ~498.8 ms (4× sequential) | — | **8.70 ms** (2.17 ms/face) | **57.3×** |
| Live Stream Throughput (`Friends.mp4`) | ~5.4 FPS | 20.0 FPS | **104.0 FPS** | **19.3×** |
| FR Calls Skipped (Track-ID Caching) | 0% | 95.0% (151 / 159) | **96.8%** (454 skipped / 15 run) | — |

---

## Part 1: GPU & Streaming Optimization Pillars

### 1. GPU Acceleration (`onnxruntime-gpu` + `CUDAExecutionProvider`)
- Replaced CPU-only `onnxruntime` with **`onnxruntime-gpu==1.23.2`** (CUDA 12 + cuDNN 9 compatible with the host's CUDA 12.8 / PyTorch 2.9 runtime).
- Calls `ort.preload_dlls(cuda=True, cudnn=True)` at startup so ONNXRuntime automatically loads CUDA/cuDNN shared libraries.
- Enables `ORT_ENABLE_ALL` graph optimizations and configures `CUDAExecutionProvider` with `cudnn_conv_algo_search: HEURISTIC` and `arena_extend_strategy: kSameAsRequested`.
- Runs a startup warmup forward pass on both `yolov7-tiny41-nms.onnx` (`1x3x640x640`) and `webface_r50_norm_dynamic_simplify_cleanup.onnx` (`1x3x112x112`) to eliminate first-request CUDA kernel initialization jitter.
- Surfaces the active execution provider (`CUDA GPU` vs `CPU`) in `GET /api/health` and the Web UI header.

### 2. Multi-Frame Batched GPU Face Recognition (`extract_embeddings_from_aligned` & `match_embedding_batch`)
- Rather than invoking `rec_sess.run()` per face per frame, uncached faces are aligned into `(3, 112, 112)` tensors, buffered per `track_id` (`FR_BATCH_SIZE`, default `6`, max wait `FR_BATCH_MAX_WAIT_FRAMES=15`), and stacked into a single `[N, 3, 112, 112]` GPU batch forward pass.
- `match_embedding_batch()` combines the L2-normalized **mean (centroid) embedding** with **best individual crop** similarity scoring to improve recognition accuracy and reject noisy/blurry single frames.
- **Head-Pose Gate**: 5-point landmark pose estimation (`estimate_head_pose()`) filters faces by configurable `.env` limits (`FR_MAX_YAW_DEG`, `FR_MAX_PITCH_DEG`, `FR_MAX_ROLL_DEG`) before entering the recognition batch.

### 3. Decoupled Capture & Async AI Pipeline
- For live streams (`rtsp://` and YouTube Live), `_LatestFrameGrabber` in `web/stream.py` drains `cap.read()` on a dedicated reader thread so inference always consumes the freshest frame with near-zero buffer lag.
- Video playback (`_worker`) and AI inference (`_ai_worker`) are decoupled via a 1-slot latest-frame mailbox, while face crops, panoramic snapshots, alarms, and clustering run on a dedicated `_io_worker` thread.
- Annotated stream frames are capped at **960px max dimension** and encoded at **JPEG quality 75**, cutting JPEG encode time and browser MJPEG bandwidth while keeping overlays crisp.

### 4. Per-Video Recognition Result Caching (`RecognitionResultCache`)
- For non-live videos (local files and YouTube VODs), per-frame recognition results are saved to compressed files in `outputs/rec_cache/<video_key>.json.gz` (toggleable via `FR_RESULT_CACHE=true`).
- On subsequent plays, cached frame results replay directly with **zero GPU detection/recognition** while still emitting live alarms, captures, and analytics with standard cooldown.
- Each cache file is tagged with a deterministic fingerprint of the face database and recognition config (`threshold`, `FR_BATCH_SIZE`, `FR_MAX_*_DEG`, `FR_DET_CONF`, `FR_REVERIFY_SKIP_FRAMES`), automatically invalidating stale caches whenever faces are enrolled, deleted, renamed, or settings change.

### End-to-End Architecture Flow

```mermaid
flowchart LR
    A["RTSP / YouTube Live\n(_LatestFrameGrabber Thread)"] -->|"Always freshest frame"| B["Resize <= 960px"]
    A2["Local / YouTube VOD\n(Frame-accurate read)"] --> B
    B --> C0{"VOD Cache Hit?\n(outputs/rec_cache)"}
    C0 -- Yes --> H["Annotate + JPEG q=75\n(0 ms GPU, Replay Overlays & Alarms)"]
    C0 -- No --> C["YOLOv7-Face ONNX\n(CUDA GPU: ~4.25 ms)"]
    C --> D["Ultralytics Tracker\n(ByteTrack / BoT-SORT)"]
    D --> E{"FR Needed?\n(should_run_fr + Pose Gate)"}
    E -- No --> F["Cached Identity\n(0 ms, ~92-98% of faces)"]
    E -- Yes --> G["Batched WebFace-R50\n(CUDA GPU: ~2 ms/face)"]
    F --> H
    G --> H
```

---

## Part 2: Compute-Preserving FR Scheduling (Track-ID Caching & Continuous Re-Verification)

Running face recognition on every detected face on every video frame is expensive and redundant when a tracker already maintains persistent **`track_id`**s across frames. This service pairs **Ultralytics Tracking** (`ByteTrack` / `BoT-SORT`) with a **track-aware FR scheduling policy** in `FaceTracker` (`web/tracker.py`).

### Decision Flow

```mermaid
flowchart TD
    A["Face Detected + Assigned track_id (ByteTrack / BoT-SORT)"] --> B{"Is track_id Locked?"}
    B -- Yes --> C{"frames since last FR >= FR_REVERIFY_SKIP_FRAMES?"}
    C -- No --> D["SKIP FR Inference\nReuse locked name & boosted confidence\n(fr_skipped += 1)"]
    C -- Yes --> E["Single-Frame Re-check (if pose_ok)\n(fr_run += 1)"]
    E --> F{"Matched person?"}
    F -- "Same person" --> G["Boost confidence toward 0.99\n& reset skip-frame timer"]
    F -- "Different person" --> H["Recalculate weighted votes\nSwitch if challenger wins; else keep with -0.03 dip"]
    F -- "Unknown" --> I["Keep locked name (sticky_held = true)"]

    B -- No --> J{"Pending consensus hit > 0?"}
    J -- Yes --> K["Run FR / Batch Buffer (if pose_ok)"]
    J -- No --> L{"frame_idx >= next_fr_frame?"}
    L -- No --> M["SKIP FR Inference (Unknown backoff)\n(fr_skipped += 1)"]
    L -- Yes --> K

    K --> N{"FR matched enrolled person?"}
    N -- Yes --> O["Increment consistent hit count\nLock track when hits >= confirm_hits"]
    N -- No --> P["Reset pending hits\nAdvance exponential backoff:\n+4, +10, +30, +60 frames"]
```

### Policy Rules & Defaults

Implemented in `FaceTracker` (`web/tracker.py`) and `LiveStreamManager` (`web/stream.py`):

1. **Consensus Locking (`confirm_hits`)**
   - Uses `confirm_hits = 1` when multi-frame batching (`FR_BATCH_SIZE > 1`) already provides consensus across `N` frames, or `confirm_hits = 2` for single-frame mode.
   - Prevents a single-frame false positive from permanently locking onto a track.

2. **Skip-Frame Continuous Re-Verification (`FR_REVERIFY_SKIP_FRAMES`, default `15`)**
   - Once locked (`locked = True`), `should_run_fr(track_id, frame_idx)` skips FR for `FR_REVERIFY_SKIP_FRAMES` frames (`fr_skipped += 1`), then runs a fast single-frame re-check when the face pose is within range:
     - **Same person**: accumulates hits and smoothly boosts confidence toward `0.99` via `1 - (1 - max_sim) * 0.85^(hits - 1)`.
     - **Different enrolled person**: updates per-candidate weighted votes (`score_sum + 0.15 * hits`) and switches identity if the challenger's cumulative evidence beats the current leader (or beats a 1-hit lock by `+0.12`); otherwise keeps the current leader with a small `-0.03` confidence dip.
     - **Unknown** (e.g., blur, motion, partial occlusion): **keeps the locked person's name** (`sticky_held = True`).

3. **Exponential Backoff on `Unknown` Tracks**
   - Unrecognized tracks (passersby not in the database) do not run FR on every frame.
   - Retry delays follow `UNKNOWN_BACKOFF_DELTAS = (4, 10, 30, 60)` — evaluating FR at relative frame offsets **`1, 5, 15, 45`**, then every **`60` frames** thereafter.

4. **Smart Cache & Lock Invalidation**
   - **New person enrolled (`POST /api/faces/enroll`)**: calls `invalidate_unknowns()`, resetting backoff timers on all unlocked/`Unknown` tracks so newly enrolled people in frame are recognized immediately while keeping existing locked tracks intact.
   - **Person deleted, renamed, or DB cleared**: calls `invalidate_all_identities()`, clearing track locks and crop buffers without resetting tracker IDs, and changes the database fingerprint to auto-invalidate VOD recognition caches.
   - **Threshold changed significantly (`|Δ| ≥ 0.05`)**: calls `invalidate_all_identities()` and invalidates stale VOD caches.
   - **Video loop or playlist item change**: calls `tracker.reset()` to start clean on the new scene.

---

## Codebase Integration & Telemetry

- **Core Engine**: `web/engine.py` — `CUDAExecutionProvider` setup, `preload_dlls`, startup warmup, `estimate_head_pose()`, `align_face_rgb()`, `extract_embeddings_from_aligned()`, `match_embedding_batch()`, `get_db_fingerprint()`, `active_provider` reporting.
- **Tracker Policy**: `web/tracker.py` — `FaceTracker.should_run_fr`, `is_locked`, `get_cached_identity`, `record_fr_result` (weighted voting & confidence boosting), `invalidate_unknowns`, `invalidate_all_identities`, `get_fr_stats`.
- **Live & VOD Stream Pipeline**: `web/stream.py` — `_LatestFrameGrabber`, `RecognitionResultCache`, per-track crop buffering, pose gating, skip-frame single re-check, `960px` / JPEG quality `75` MJPEG output.
- **API & Cache Management**: `web/app.py` — `GET /api/health`, `GET /api/stream/status`, `GET /api/cache/recognition`, `DELETE /api/cache/recognition`, enrollment/delete invalidation hooks.
- **UI Telemetry**: `web/static/index.html` displays the active GPU provider and a live **`FR Saved: XX%`** badge in the stream HUD.

### Telemetry Fields (`GET /api/stream/status`)
```json
{
  "fr_run": 11,
  "fr_skipped": 140,
  "fr_saved_pct": 92.7,
  "fr_batch_size": 6,
  "fr_reverify_skip_frames": 15,
  "fr_max_yaw_deg": 75.0,
  "fr_max_pitch_deg": 55.0,
  "fr_max_roll_deg": 60.0,
  "fr_det_conf": 0.2,
  "cache_hit": true,
  "cached_frames": 70
}
```
