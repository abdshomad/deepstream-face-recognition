# DeepStream & GPU Face Detection & Recognition

Real-time face detection, multi-object tracking, and **Best-Shot face recognition** platform supporting both a **GPU-accelerated FastAPI Web Service** (`onnxruntime-gpu` + ByteTrack/BoT-SORT) and the **native NVIDIA DeepStream 6.0.1 / TensorRT C++ pipeline**.

Demo output video: [![DeepStream Face Detection & Recognition](https://img.youtube.com/vi/eim-uTRNYtg/0.jpg)](https://www.youtube.com/watch?v=eim-uTRNYtg)

---

## Key Features

- **Face Detection & Alignment**: `YOLOv7-Face` ONNX (`yolov7-tiny41-nms.onnx`) with 5-point facial landmarks and ArcFace `112×112` affine alignment.
- **Selectable Recognition Models**:
  - **WebFace-R50** (default): Fast ResNet-50 backbone (`~2.0 ms/face` on NVIDIA L40).
  - **GlintR100**: ResNet-100 trained on Glint360K (from InsightFace `antelopev2`, stronger on hard pairs, isolated per-model gallery).
- **Best-Shot Face Recognition per Track** ([web/best_shot.py](web/best_shot.py)):
  - Scores every tracked face by pose, sharpness, eye-distance size, and detector confidence, keeping only the **top-K** shots per track.
  - Performs **quality-weighted embedding fusion** with automatic outlier rejection (`cosine < 0.30`) to handle tracker ID switches and poor crops.
  - Filters out non-faces (e.g., top of bowed heads under ceiling cameras) and suppresses low-quality "Unknown" false alarms.
  - Emits **one event per appearance** with deduplication across tracker revivals and split tracks.
- **Multi-Stream Live & VOD Engine**:
  - Supports **RTSP**, **YouTube Live / VOD** (via `yt-dlp`), and **local video files**.
  - Decoupled capture (`_LatestFrameGrabber`), async AI inference, and I/O threads with MJPEG streaming (`960px` max, JPEG quality 75).
  - Multi-camera slots, stream presets, playlist resolution, and automatic stream cycling.
- **Per-Video Recognition Caching**: Compressed frame-level VOD caching (`outputs/rec_cache/`) with deterministic gallery + config fingerprinting for zero-GPU replay.
- **Gallery, POI Libraries, Unknown Clustering & Analytics**:
  - Face enrollment, merging, sample management, and Person-of-Interest (POI) libraries.
  - Automatic clustering of unknown faces into candidate groups with graph inspection and one-click enrollment.
  - Alarms, person dossier, CCTV timeline, companion analysis, and co-appearance search.
- **Native DeepStream 6.0.1 Support**: TensorRT `.trt` engine export and Docker/Jetson support (see [DeepStream Section](#nvidia-deepstream-601--tensorrt-pipeline) and [JETSON.md](./JETSON.md)).

---

## Architecture & Best-Shot Recognition Flow

Instead of running face recognition on every frame or locking onto the first (often blurry/angled) frame of a track, the pipeline tracks each face and recognizes it from its **best few shots**:

```mermaid
flowchart LR
    A["RTSP / YouTube Live\n(_LatestFrameGrabber)"] --> B["Resize <= 960px"]
    A2["Local / YouTube VOD"] --> B
    B --> C0{"VOD Cache Hit?"}
    C0 -- Yes --> H["Annotate + MJPEG\n(0 ms GPU)"]
    C0 -- No --> C["YOLOv7-Face ONNX\n(CUDA GPU ~4.25 ms)"]
    C --> D["ByteTrack / BoT-SORT\n(web/tracker.py)"]
    D --> E["Best-Shot Window\n(web/best_shot.py)\nScore quality, keep Top-K"]
    E -- "Decision not due (~90%+)" --> F["Reuse current decision (0 ms)"]
    E -- "Early / Re-eval / Final" --> G["Batched WebFace-R50 / GlintR100\nQuality-weighted mean + outlier drop"]
    F --> H
    G --> H
```

### How Best-Shot Scoring Works

1. **Hard Gates**: Detections are ignored if eye distance `< FR_MIN_EYE_PX` (default `10px`), `|yaw| > FR_MAX_YAW_DEG` (`45°`), `|pitch| > FR_MAX_PITCH_DEG` (`35°`), or if `plausible_face()` fails (eyes below 70% of box height, or aspect ratio outside `0.50–1.40`).
2. **Quality Score (`0..1`)**:
   ```text
   quality = 0.30 * pose + 0.25 * sharpness + 0.25 * size + 0.20 * det_score
   ```
   Alignment and Laplacian sharpness are computed lazily—only when a shot's base score can still enter the track's top-K.
3. **Decision Triggers**:
   - **Early decision**: as soon as `best_quality >= FR_EARLY_QUALITY` (`0.65`) or `FR_MAX_WAIT_SEC` (`1.5s`) elapses.
   - **Re-evaluation**: while in view, whenever a new shot improves quality by `>= FR_REEVAL_MARGIN` (`0.10`).
   - **Final decision**: when the track is unseen for `FR_TRACK_LOST_SEC` (`1.5s`) or reaches `FR_WINDOW_SEC` (`10s`).
4. **Fusion & Reporting**:
   - Top-K features are combined via quality-weighted mean; shots with cosine `< 0.30` to the mean are dropped (the best shot is always kept).
   - Similarity reported is the **raw cosine score** (no artificial confidence boosting).
   - Unknown tracks require `best_quality >= FR_MIN_UNKNOWN_QUALITY` (`0.50`) to be reported as strangers.

For deeper engineering notes, see [docs/PERFORMANCE_AND_FR_STRATEGY.md](docs/PERFORMANCE_AND_FR_STRATEGY.md).

---

## Benchmarks & Accuracy Validation

### Throughput & Latency (NVIDIA L40, CUDA 12.8, `Friends.mp4`)

| Stage / Metric | Baseline (CPU, FR every frame) | CPU + Track-ID Skipping | **GPU + Batched FR + Lean Stream** | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Face Detection (`yolov7-tiny41-nms.onnx`) | 51.7 ms | 51.7 ms | **4.25 ms** | **12.2×** |
| Face Recognition (`webface_r50`, batch=1) | 124.7 ms | 124.7 ms | **2.04 ms** | **61.1×** |
| Batched FR (`webface_r50`, batch=4) | ~498.8 ms | — | **8.70 ms** (2.17 ms/face) | **57.3×** |
| Live Stream Throughput | ~5.4 FPS | 20.0 FPS | **104.0 FPS** | **19.3×** |
| FR Calls Skipped | 0% | 95.0% | **96.8%** | — |

### CCTV Recognition Accuracy (ChokePoint P1E_S1, 25 people, still-photo gallery)

| Camera | Algorithm | Correct | Wrong Name | Missed | Extra Events | Stray Detections | Mean Similarity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| C1 (frontal) | Previous sticky-lock (`21b1441`) | 25 | 0 | 0 | 4 | 1 | 0.597 |
| C1 (frontal) | **Best-Shot (`7c30fa7`)** | **25** | **0** | **0** | **0** | **0** | **0.752 (+0.155)** |
| C2 (angled) | Previous sticky-lock (`21b1441`) | 25 | 0 | 0 | 0 | 2 | 0.615 |
| C2 (angled) | **Best-Shot (`7c30fa7`)** | **25** | **0** | **0** | **0** | **0** | **0.721 (+0.106)** |

*Dataset: [ChokePoint](https://zenodo.org/records/815657) (CC BY-NC 4.0), 800×600 @ 30 fps, faces ~17 px between eyes.*

---

## Project Structure

```text
.
├── web/
│   ├── app.py                # FastAPI REST API & web dashboard server
│   ├── engine.py             # ONNXRuntime GPU/CPU detector, alignment, pose, embedder, gallery
│   ├── best_shot.py          # Per-track Best-Shot quality scoring, top-K fusion & deduplication
│   ├── tracker.py            # Ultralytics ByteTrack / BoT-SORT wrapper
│   ├── stream.py             # Multi-stream RTSP/YouTube/VOD worker, MJPEG & VOD cache
│   ├── recognizers.py        # WebFace-R50 / GlintR100 model registry & downloader
│   ├── candidates.py         # Unknown face clustering & candidate graph
│   ├── unknown_resolve.py    # Unknown identity resolution helpers
│   ├── analytics.py          # Timeline, person dossier, companions & co-appearance search
│   ├── static/               # Web UI frontend (index.html, assets)
│   └── requirements.txt      # Python dependencies for the web service
├── tests/
│   └── test_best_shot.py     # Unit tests for Best-Shot selection, fusion & deduplication
├── docs/
│   └── PERFORMANCE_AND_FR_STRATEGY.md
├── samples/
│   ├── models/               # ONNX detector & recognizer models
│   ├── engines/              # TensorRT .trt engines (DeepStream)
│   ├── configs/              # DeepStream app configs
│   └── videos/               # Sample videos
├── scripts/                  # ONNX cleanup & CLI face enrollment scripts
├── sources/                  # Native DeepStream C++ source & build scripts
├── ecosystem.config.js       # PM2 process manager configuration
└── .env.example              # Environment variable template
```

---

## Quick Start (Web Service)

### 1. Prerequisites

- Python **3.10+**
- **GPU (recommended)**: NVIDIA GPU with **CUDA 12 + cuDNN 9** (for `onnxruntime-gpu>=1.20`; use `onnxruntime` on CPU-only hosts).

### 2. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r web/requirements.txt
```

### 3. Prepare Models

Place the ONNX models in `samples/models/`:
- **Detector**: `samples/models/Primary_Detector/yolov7-tiny41-nms.onnx` (from [yolov7-face-detection v0.1](https://github.com/hiennguyen9874/yolov7-face-detection/releases/tag/v0.1))
- **Recognizer (default)**: `samples/models/Secondary_Recognition/webface_r50_norm_dynamic_simplify_cleanup.onnx` (from [deepstream-face-recognition v0.1](https://github.com/hiennguyen9874/deepstream-face-recognition/releases/tag/v0.1))
- **Recognizer (optional)**: `glintr100.onnx` can be selected and auto-downloaded from the Web UI or `/api/recognizer/select`.

### 4. Configure Environment

```bash
cp .env.example .env
# Edit .env as needed (port, thresholds, Best-Shot parameters)
```

### 5. Run the Server

**Direct via Uvicorn:**
```bash
uvicorn web.app:app --host 0.0.0.0 --port 4060
```

**Or with PM2:**
```bash
pm2 start ecosystem.config.js
```

Open `http://<host>:4060` in your browser to access the dashboard.

---

## Configuration (`.env`)

### Service & General Recognition

| Variable | Default | Description |
| :--- | :---: | :--- |
| `APP_NAME` | `deepstream-face-recognition` | Service / PM2 process name |
| `HOST` / `PORT` | `0.0.0.0` / `4060` | FastAPI listen address and port |
| `SIMILARITY_THRESHOLD` | `0.40` | Cosine similarity threshold for a known match |
| `FR_DET_CONF` | `0.20` | YOLOv7-Face detection confidence threshold |
| `FR_RESULT_CACHE` | `true` | Enable compressed VOD recognition result caching |

### Best-Shot Per-Track Parameters

| Variable | Default | Description |
| :--- | :---: | :--- |
| `FR_TOPK` | `5` | Number of best shots kept and fused per track |
| `FR_MAX_YAW_DEG` / `FR_MAX_PITCH_DEG` | `45` / `35` | Hard head-pose gates in degrees (roll is removed by alignment) |
| `FR_MIN_EYE_PX` | `10` | Minimum inter-eye distance in pixels |
| `FR_EARLY_QUALITY` | `0.65` | Quality score to trigger an immediate early decision |
| `FR_MAX_WAIT_SEC` | `1.5` | Max seconds to wait before early decision with any usable shot |
| `FR_REEVAL_MARGIN` | `0.10` | Quality gain required to re-evaluate while in view |
| `FR_TRACK_LOST_SEC` | `1.5` | Seconds unseen before finalizing and closing a track |
| `FR_WINDOW_SEC` | `10` | Window duration (seconds) for long-staying tracks |
| `FR_PRESENCE_INTERVAL_SEC` | `60` | Minimum interval before re-reporting the same person on a camera |
| `FR_MIN_EVENT_QUALITY` | `0.30` | Minimum best-shot quality to emit a known-person event |
| `FR_MIN_UNKNOWN_QUALITY` | `0.50` | Minimum best-shot quality to report an Unknown (stranger) event |

---

## REST API Overview

| Group | Key Endpoints |
| :--- | :--- |
| **Health & Service** | `GET /api/health`, `POST /api/service/restart` |
| **Recognizer** | `GET /api/recognizer`, `POST /api/recognizer/select`, `PATCH /api/recognizer/threshold` |
| **Face Gallery** | `GET /api/faces`, `POST /api/faces/enroll`, `POST /api/faces/enroll-capture`, `PUT /api/faces/{name}`, `DELETE /api/faces/{name}`, `POST /api/faces/{source_name}/merge`, `POST /api/recognize/image` |
| **POI Libraries** | `GET /api/poi-libraries`, `POST /api/poi-libraries`, `PUT /api/poi-libraries/{lib_id}`, `PUT /api/faces/{name}/poi-libraries` |
| **Single & Multi-Stream** | `POST /api/stream/start`, `POST /api/stream/stop`, `GET /api/stream/status`, `GET /api/stream/mjpeg`, `POST /api/streams/start-all`, `POST /api/streams/{slot_id}/start`, `GET /api/streams/status`, `GET /api/streams/{slot_id}/mjpeg`, `GET/POST /api/streams/presets` |
| **Recognition Cache** | `GET /api/cache/recognition`, `DELETE /api/cache/recognition` |
| **Unknown Candidates** | `GET /api/candidates`, `GET /api/candidates/graph`, `POST /api/candidates/{cid}/enroll`, `POST /api/candidates/recluster` |
| **Alarms & Analytics** | `POST /api/alarms/{alarm_id}/status`, `POST /api/alarms/{alarm_id}/reassign`, `GET /api/analytics/summary`, `GET /api/analytics/timeline`, `GET /api/analytics/person-dossier`, `GET /api/analytics/companions`, `POST /api/analytics/co-search` |

---

## Testing

Run the Best-Shot unit test suite:

```bash
python3 tests/test_best_shot.py
# or with pytest:
python3 -m pytest tests/
```

---

## NVIDIA DeepStream 6.0.1 & TensorRT Pipeline

Supported upstream DeepStream versions:
- DeepStream 6.0.1: [github.com/hiennguyen9874/deepstream-face-recognition/tree/ds-6.0.1](https://github.com/hiennguyen9874/deepstream-face-recognition/tree/ds-6.0.1)
- DeepStream 6.1.1: [github.com/hiennguyen9874/deepstream-face-recognition/tree/ds-6.1.1](https://github.com/hiennguyen9874/deepstream-face-recognition/tree/ds-6.1.1)

The instructions below target **dGPU**; for **Jetson**, see [./JETSON.md](./JETSON.md).

### Export TensorRT `.trt` Engines

#### Face Detection Model
- Export checkpoint to ONNX via [yolov7-face-detection](https://github.com/hiennguyen9874/yolov7-face-detection/tree/using-landmark), or download from [v0.1 release](https://github.com/hiennguyen9874/yolov7-face-detection/releases/tag/v0.1):
  ```bash
  python3 export.py --weights ./weights/yolov7-tiny33.pt --img-size 640 --batch-size 1 --dynamic-batch --grid --end2end --max-wh 640 --topk-all 100 --iou-thres 0.5 --conf-thres 0.2 --device 1 --simplify --cleanup --trt
  ```
- Build TensorRT engine:
  ```bash
  /usr/src/tensorrt/bin/trtexec \
    --onnx=samples/models/Primary_Detector/yolov7-tiny41-nms-trt.onnx \
    --saveEngine=samples/engines/Primary_Detector/yolov7-tiny41-nms-trt.trt \
    --workspace=14336 --fp16 \
    --minShapes=images:1x3x640x640 --optShapes=images:1x3x640x640 --maxShapes=images:4x3x640x640 \
    --shapes=images:1x3x640x640
  ```

#### Face Recognition Model
- Download `webface_r50.onnx` from [InsightFace model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) (or [v0.1 release](https://github.com/hiennguyen9874/deepstream-face-recognition/releases/tag/v0.1)) and clean:
  ```bash
  python3 scripts/onnx_clean.py --onnx-path samples/models/Secondary_Recognition/webface_r50.onnx --image-size 112,112 --batch-size 1 --simplify --dynamic --cleanup --add-norm
  ```
- Build TensorRT engine:
  ```bash
  /usr/src/tensorrt/bin/trtexec \
    --onnx=samples/models/Secondary_Recognition/webface_r50_norm_dynamic_simplify_cleanup.onnx \
    --saveEngine=samples/engines/Secondary_Recognition/webface_r50_norm_dynamic_simplify_cleanup.trt \
    --workspace=14336 --fp16 \
    --minShapes=input.1:1x3x112x112 --optShapes=input.1:4x3x112x112 --maxShapes=input.1:16x3x112x112 \
    --shapes=input.1:4x3x112x112
  ```

#### Download Demo Video
- Download [Friends.mp4](https://github.com/hiennguyen9874/deepstream-face-recognition/releases/download/v0.1/Friends.mp4) into `samples/videos/` and update `uri` in [./samples/configs/deepstream_app.txt](./samples/configs/deepstream_app.txt).

### Run with Docker

Prerequisites: `Docker`, `nvidia-driver`, `nvidia-docker2`.

```bash
docker pull hiennguyen9874/deepstream-face-recognition:deepstream-6.0.1
docker run --runtime nvidia --rm -it -v $(pwd):/app hiennguyen9874/deepstream-face-recognition:deepstream-6.0.1

# Inside container:
python3 scripts/add_face_from_file.py A docs/A.png docs/A2.png
python3 scripts/add_face_from_file.py B docs/B.png docs/B2.png
python3 scripts/add_face_from_file.py C docs/C.png docs/C2.png
bash sources/install.sh
./bin/deepstream-app -c samples/configs/deepstream_app.txt
# Output saved in ./outputs/videos/
```

### Run without Docker

Prerequisites: DeepStream 6.0.1, TensorRT & Python TensorRT ([hiennguyen9874/TensorRT](https://github.com/hiennguyen9874/TensorRT)), [Faiss](./FAISS.md), and `pip3 install opencv-python numpy scikit-image pycuda pillow matplotlib`.

```bash
python3 scripts/add_face_from_file.py A docs/A.png docs/A2.png
python3 scripts/add_face_from_file.py B docs/B.png docs/B2.png
python3 scripts/add_face_from_file.py C docs/C.png docs/C2.png
sudo bash sources/install.sh
./bin/deepstream-app -c samples/configs/deepstream_app.txt
```
