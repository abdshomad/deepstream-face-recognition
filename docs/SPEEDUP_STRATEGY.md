# End-to-End Speedup Strategy (NVIDIA L40 GPU + Low-Latency Streaming)

## Overview

This document captures the optimization strategy implemented to accelerate face detection, tracking, recognition, and live MJPEG streaming on the **NVIDIA L40 (CUDA 12.8)** host.

### Measured Before vs. After Benchmarks (`Friends.mp4` + `docs/A.png`)

| Stage / Metric | Baseline (CPU, FR every frame) | CPU + Track-ID FR Skipping | **GPU + Batched FR + Lean Stream** | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Face Detection (`yolov7-tiny41-nms.onnx`) | 51.7 ms | 51.7 ms | **4.25 ms** | **12.2×** |
| Face Recognition (`webface_r50`, batch=1) | 124.7 ms | 124.7 ms | **2.04 ms** | **61.1×** |
| Batched FR (`webface_r50`, batch=4) | ~498.8 ms (4× sequential) | — | **8.70 ms** (2.17 ms/face) | **57.3×** |
| Live Stream Throughput (`Friends.mp4`) | ~5.4 FPS | 20.0 FPS | **104.0 FPS** | **19.3×** |
| FR Calls Skipped (Track-ID Caching) | 0% | 95.0% | **96.8%** (454 skipped / 15 run) | — |

---

## Optimization Pillars

### 1. GPU Acceleration (`onnxruntime-gpu` + `CUDAExecutionProvider`)
- Replaced CPU-only `onnxruntime` with **`onnxruntime-gpu==1.23.2`** (CUDA 12 + cuDNN 9 compatible with the host's CUDA 12.8 / PyTorch 2.9 runtime).
- Calls `ort.preload_dlls(cuda=True, cudnn=True)` at startup so ONNXRuntime automatically loads the CUDA/cuDNN shared libraries.
- Enables `ORT_ENABLE_ALL` graph optimizations and configures `CUDAExecutionProvider` with `cudnn_conv_algo_search: HEURISTIC` and `arena_extend_strategy: kSameAsRequested`.
- Runs a startup warmup forward pass on both `yolov7-tiny41-nms.onnx` (`1x3x640x640`) and `webface_r50_norm_dynamic_simplify_cleanup.onnx` (`1x3x112x112`) to eliminate first-request CUDA kernel initialization jitter.
- Surfaces the active execution provider (`CUDA GPU` vs `CPU`) in `GET /api/health` and the Web UI header.

### 2. Batched GPU Face Recognition (`extract_embeddings_batch`)
- Previously, every uncached face in a frame invoked `rec_sess.run()` individually in a Python loop.
- Now, `FaceRecognitionEngine.extract_embeddings_batch()` aligns all uncached faces in the frame, stacks them into a single `[N, 3, 112, 112]` tensor, runs **one single GPU forward pass**, and L2-normalizes all `N` embeddings in one vectorized NumPy operation.
- Used across both Live Stream (`web/stream.py`) and Export MP4 (`web/engine.py`).

### 3. Decoupled Latest-Frame Capture Thread (Live RTSP & YouTube Live)
- For live streams (`rtsp://` and YouTube Live), `_LatestFrameGrabber` in `web/stream.py` runs a dedicated background reader thread that continuously drains `cap.read()` and keeps only the most recent frame.
- Inference always consumes the freshest frame (`read_latest()`), preventing OpenCV/FFmpeg buffer buildup and keeping end-to-end latency near zero even if network jitter occurs.
- Local/VOD files remain frame-accurate without dropping frames, and artificial `sleep(0.01)` throttling was removed.

### 4. Every-Frame GPU Detection + Lean MJPEG Encoding
- Because GPU face detection takes only **4.25 ms**, detection runs on every frame so bounding boxes and 5-point landmarks stay tight even during fast motion.
- Annotated stream frames are capped at **960px width** and encoded at **JPEG quality 75**, cutting JPEG encode time and browser MJPEG bandwidth while keeping face labels crisp.

### 5. Track-ID FR Skipping (Compounding Gain)
- Combined with the track-aware FR policy documented in [FR_PRESERVATION_STRATEGY.md](./FR_PRESERVATION_STRATEGY.md) (2-frame consensus locking, 150-frame safety re-check, and exponential backoff on `Unknown` tracks), **96.8%** of FR calls are eliminated on continuous video streams.

---

## Architecture Flow

```mermaid
flowchart LR
    A["RTSP / YouTube Live\n(_LatestFrameGrabber Thread)"] -->|"Always freshest frame"| B["Resize <= 960px"]
    A2["Local / YouTube VOD\n(Frame-accurate read)"] --> B
    B --> C["YOLOv7-Face ONNX\n(CUDA GPU: ~4.25 ms)"]
    C --> D["Ultralytics Tracker\n(ByteTrack / BoT-SORT)"]
    D --> E{"FR Needed?\n(should_run_fr)"}
    E -- No --> F["Cached Identity\n(0 ms, ~96.8% of faces)"]
    E -- Yes --> G["Batched WebFace-R50\n(CUDA GPU: ~2 ms/face)"]
    F --> H["Annotate + JPEG q=75\n(MJPEG Stream)"]
    G --> H
```

---

## Files Modified
- `web/engine.py` — `CUDAExecutionProvider` setup, `preload_dlls`, startup warmup, `extract_embeddings_batch()`, `active_provider` reporting.
- `web/stream.py` — `_LatestFrameGrabber` thread for live streams, batched FR calls, `960px` / JPEG quality `75` MJPEG output, removed artificial sleep.
- `web/app.py` — Exposes `active_provider` and GPU provider label in `GET /api/health`.
