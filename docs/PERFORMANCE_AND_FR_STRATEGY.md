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

### 2. Best-Shot Face Recognition per Track (`web/best_shot.py`)
- Recognition runs on a track's **best** few shots, not on every frame. See Part 2.
- The top-K aligned `(3, 112, 112)` crops of every track due for a decision are stacked into one `[N, 3, 112, 112]` batch (`extract_embeddings_from_aligned`).

### 3. Decoupled Capture & Async AI Pipeline
- For live streams (`rtsp://` and YouTube Live), `_LatestFrameGrabber` in `web/stream.py` drains `cap.read()` on a dedicated reader thread so inference always consumes the freshest frame with near-zero buffer lag.
- Video playback (`_worker`) and AI inference (`_ai_worker`) are decoupled via a 1-slot latest-frame mailbox, while face crops, panoramic snapshots, alarms, and clustering run on a dedicated `_io_worker` thread.
- Annotated stream frames are capped at **960px max dimension** and encoded at **JPEG quality 75**, cutting JPEG encode time and browser MJPEG bandwidth while keeping overlays crisp.

### 4. Per-Video Recognition Result Caching (`RecognitionResultCache`)
- For non-live videos (local files and YouTube VODs), per-frame recognition results are saved to compressed files in `outputs/rec_cache/<video_key>.json.gz` (toggleable via `FR_RESULT_CACHE=true`).
- On subsequent plays, cached frame results replay directly with **zero GPU detection/recognition** while still emitting live alarms, captures, and analytics with standard cooldown.
- Each cache file is tagged with a deterministic fingerprint of the face database and recognition config (`threshold`, `FR_TOPK`, `FR_MAX_*_DEG`, `FR_MIN_EYE_PX`, `FR_EARLY_QUALITY`, `FR_MAX_WAIT_SEC`, `FR_DET_CONF`), automatically invalidating stale caches whenever faces are enrolled, deleted, renamed, or settings change.

### End-to-End Architecture Flow

```mermaid
flowchart LR
    A["RTSP / YouTube Live\n(_LatestFrameGrabber Thread)"] -->|"Always freshest frame"| B["Resize <= 960px"]
    A2["Local / YouTube VOD\n(Frame-accurate read)"] --> B
    B --> C0{"VOD Cache Hit?\n(outputs/rec_cache)"}
    C0 -- Yes --> H["Annotate + JPEG q=75\n(0 ms GPU, Replay Overlays & Alarms)"]
    C0 -- No --> C["YOLOv7-Face ONNX\n(CUDA GPU: ~4.25 ms)"]
    C --> D["Ultralytics Tracker\n(ByteTrack / BoT-SORT)"]
    D --> E{"Best-shot window:\nscore quality, keep top-K\ndecision due?"}
    E -- No --> F["Current track decision\n(0 ms, ~90%+ of faces)"]
    E -- Yes --> G["Batched WebFace-R50 on top-K\n(CUDA GPU: ~2 ms/face)"]
    F --> H
    G --> H
```

---

## Part 2: Best-Shot Recognition per Track

Same idea as the ISHS window finalizer: a person seen in 200 frames is recognized from the best few of those 200 frames, not from every frame and not from the first ones.

### Flow

```mermaid
flowchart TD
    A["Face detected + track_id (ByteTrack / BoT-SORT)"] --> B["Align 112x112 + quality score\n(size, pose, sharpness, det score)"]
    B --> C{"Usable?\n(eye distance >= FR_MIN_EYE_PX,\nyaw/pitch within gate)"}
    C -- No --> W["Track stays open, shot ignored"]
    C -- Yes --> D["Keep in the track's top-K (FR_TOPK)"]
    D --> E{"Early decision due?\nbest quality >= FR_EARLY_QUALITY,\nor FR_MAX_WAIT_SEC elapsed,\nor a better shot by FR_REEVAL_MARGIN"}
    E -- Yes --> F["Embed top-K, quality-weighted mean,\ndrop outlier shots, match gallery\n-> name on screen"]
    E -- No --> W
    W --> G{"Track lost (FR_TRACK_LOST_SEC)\nor window full (FR_WINDOW_SEC)?"}
    F --> G
    G -- Yes --> H["Final decision on top-K\n1 event with the best shot as snapshot"]
```

### Rules & Defaults (`.env`)

| Variable | Default | Meaning |
| :--- | :---: | :--- |
| `FR_TOPK` | 5 | Shots kept per track and embedded together |
| `FR_MAX_YAW_DEG` / `FR_MAX_PITCH_DEG` | 45 / 35 | Hard pose gate. Roll is not gated: alignment removes it |
| `FR_MIN_EYE_PX` | 10 | Faces smaller than this between the eyes are never used |
| `FR_EARLY_QUALITY` | 0.65 | First decision as soon as one shot is this good |
| `FR_MAX_WAIT_SEC` | 1.5 | ...or after this long with any usable shot |
| `FR_REEVAL_MARGIN` | 0.10 | Re-decide while in view when the best shot improves by this |
| `FR_TRACK_LOST_SEC` | 1.5 | Track unseen this long: final decision, window closed |
| `FR_WINDOW_SEC` | 10 | Long-staying track: final decision, window rolled (identity kept) |
| `FR_PRESENCE_INTERVAL_SEC` | 60 | Same track, same identity: report again only after this |
| `FR_MIN_EVENT_QUALITY` | 0.30 | Known-person appearances whose best shot is worse are not reported |
| `FR_MIN_UNKNOWN_QUALITY` | 0.50 | "Unknown" (stranger) needs a good face: a poor face is no evidence of a stranger |

- **Quality score** (0..1) = `0.30 pose + 0.25 sharpness + 0.25 size + 0.20 det score`. Sharpness is the Laplacian variance of the aligned crop.
- **Not a face**: a detection is unusable when its eyes sit below 70% of the box height or the box is wider than 1.4x or narrower than 0.5x its height. Example: the top of a bowed head under a ceiling camera, where 5-point pose still looks frontal. On ChokePoint CCTV this cut no recognized face.
- **Fusion**: quality-weighted mean of the top-K embeddings. Shots with cosine < 0.30 to the mean are dropped (catches a tracker ID switch). The best shot is always kept.
- **Cost**: a shot is aligned only if it can still enter the top-K (size, pose and det score are known first; sharpness adds at most 0.25). Each shot is embedded at most once and its feature is kept, so a final decision only embeds shots added since the last one. Early and final decisions of one frame share one batch. A gallery change re-matches the kept features without re-embedding.
- **Similarity is the real cosine score**: there is no confidence boosting.
- **Events**: one per appearance, sent at the final decision. The event carries the best shot: the capture image, and the **time and frame the person was seen**, not the decision time. A new event for the same track only when its identity changes or after `FR_PRESENCE_INTERVAL_SEC`.
- **Split or revived tracks**: ByteTrack can revive a lost id, or split one walk into two ids. Neither is reported twice: the same enrolled name, or an Unknown with cosine >= 0.5, seen by this camera within `FR_PRESENCE_INTERVAL_SEC` is the same appearance. Unknown -> known is still reported.
- **End of video / stop**: windows still open are decided and reported, and the I/O queue is drained before the threads exit.
- **Invalidation**: enrolling re-decides Unknown tracks in view from their kept shots. Deleting, renaming, or a threshold change of `|Δ| ≥ 0.05` re-decides every track. A new video item or tracker change finalizes all open windows.

### Validation on CCTV (ChokePoint P1E_S1, 25 people, gallery from still photos)

| Camera | Version | Correct | Wrong name | Missed | Extra events | Stray | Mean similarity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| C1 (frontal) | before (21b1441) | 25 | 0 | 0 | 4 | 1 | 0.597 |
| C1 (frontal) | best-shot | **25** | **0** | **0** | **0** | **0** | **0.752** |
| C2 (angled) | before (21b1441) | 25 | 0 | 0 | 0 | 2 | 0.615 |
| C2 (angled) | best-shot | **25** | **0** | **0** | **0** | **0** | **0.721** |

Dataset: [ChokePoint](https://zenodo.org/records/815657) (CC BY-NC 4.0), 800x600 @ 30 fps, faces ~17 px between the eyes.

---

## Codebase Integration & Telemetry

- **Core Engine**: `web/engine.py` — `CUDAExecutionProvider` setup, `preload_dlls`, startup warmup, `estimate_head_pose()`, `align_face_rgb()`, `extract_embeddings_from_aligned()`, `get_db_fingerprint()`, `active_provider` reporting.
- **Tracking**: `web/tracker.py` — `FaceTracker` wraps ByteTrack / BoT-SORT only.
- **Best-shot policy**: `web/best_shot.py` — `face_quality`, `BestShotSelector` (`observe`, `due_for_early`, `due_for_final`, `evaluate`, `should_emit`, `close`, `stats`).
- **Live & VOD Stream Pipeline**: `web/stream.py` — `_LatestFrameGrabber`, `RecognitionResultCache`, best-shot windows wired into `_ai_worker`, one event per appearance, `960px` / JPEG quality `75` MJPEG output.
- **API & Cache Management**: `web/app.py` — `GET /api/health`, `GET /api/stream/status`, `GET /api/cache/recognition`, `DELETE /api/cache/recognition`, enrollment/delete invalidation hooks.
- **UI Telemetry**: `web/static/index.html` displays the active GPU provider and a live **`FR Saved: XX%`** badge in the stream HUD.

### Telemetry Fields (`GET /api/stream/status`)
```json
{
  "fr_run": 11,
  "fr_skipped": 140,
  "fr_saved_pct": 92.7,
  "fr_top_k": 5,
  "fr_early_quality": 0.65,
  "fr_window_sec": 10.0,
  "fr_max_yaw_deg": 45.0,
  "fr_max_pitch_deg": 35.0,
  "fr_tracks_open": 2,
  "fr_det_conf": 0.2,
  "cache_hit": true,
  "cached_frames": 70
}
```

### Update (merge of upstream 39faf2b: TRT FP16, SCRFD-10G, AdaFace-R100, Flip-TTA, AS-Norm)

ChokePoint P1E_S1, cameras C1–C3 (75 walk-throughs, gallery of 29 ChokePoint people enrolled
from the dataset stills plus 6 unrelated people), live pipeline, result cache off, threshold 0.40:

| Setting | Correct | Wrong name | Only Unknown | Missed |
|---|---|---|---|---|
| AS-Norm on (upstream default) | 70/75 | 0 | 4 | 1 |
| **AS-Norm off (new default)** | **74/75** | **0** | 0 | 1 |

AS-Norm rescales scores, so the 0.40 threshold no longer fits; it is now off by default
(`FR_ASNORM_ENABLED=true` re-enables it, with a re-tuned threshold).

**Scene cuts (edited video).** In TV/YouTube footage a track could continue across a hard cut onto
whoever stood at the same spot, and cached replay then painted the first name onto that person.
`SceneCutDetector` (colour histogram distance > 0.30 *and* > 30% of thumbnail pixels changed)
now ends all tracks at a cut; track ids keep increasing across tracker resets. Measured: Friends
cuts change 42–71% of pixels, fixed CCTV at most 13%; 0 of 73 Friends tracks cross a cut, and
ChokePoint stays 74/75.

Tools: `outputs/eval/tools/chokepoint_eval.py`, `check_cuts.py`, `make_report.py`, `record_demo.py`.
