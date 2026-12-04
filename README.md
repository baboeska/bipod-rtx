<img width="832" height="448" alt="bipodlogo" src="https://github.com/user-attachments/assets/f8055a42-7422-494b-99c2-928745becdde" />

# BIPOD-RTX
**High-Speed NVIDIA TensorRT Computer Vision Tools**

BIPOD-RTX is the NVIDIA GPU-accelerated edition of [AI BIPOD](https://github.com/baboeska/bipod), built around **RF-DETR Large**, **TensorRT**, and **ByteTrack**.

It is designed for processing large collections of images, archived recordings, and live multi-camera streams on NVIDIA RTX hardware—turning hours of empty footage and thousands of unorganized photos into searchable, sorted events.

The goal is simple:

> **Help humans spend less time watching footage and more time reviewing events.**

---

## Included Applications

### 📷 Bipod Images (`bipod-rtx-images.py`)
Batch image processing with automatic object-based sorting.

Bipod Images scans large photo libraries, detects objects with RF-DETR TensorRT, and copies images into organized folders based on the highest-priority detected class.

**Typical Uses**
- Security camera image archives
- Time-lapse photography
- Wildlife and trail camera collections
- <img width="135" height="69" alt="cam_10_20261204_190424_7f8967ce768e_9c683277fb_track-1_bird" src="https://github.com/user-attachments/assets/62d0de45-b781-42b0-891a-5c3941d35186" /><img width="140" height="85" alt="cam_10_20261204_191153_38e36c00ba49_fd66c77ab1_track1_bird" src="https://github.com/user-attachments/assets/1249f14f-3f8f-46c3-a070-e8890b8ffbc7" />
- MotionEye image events
- Large photo libraries requiring categorization

**Features**
- RF-DETR Large object detection (TensorRT FP16/FP32 accelerated)
- Intelligent `resize`, `tile`, and `both` processing modes
- Automatic priority-based folder sorting
- <img width="1353" height="441" alt="picturefolders" src="https://github.com/user-attachments/assets/148c785e-c51b-44e0-a555-85fd2d24c022" />
- Duplicate filename protection & `--dry-run` preview mode
- Detailed summary reporting & `failures.csv` error logging
- <img width="1343" height="153" alt="logs" src="https://github.com/user-attachments/assets/9dfab7cc-bff9-4dfe-bdd0-94818edc38f1" />


---

### 🎬 Bipod Video (`bipod-rtx-video.py` & `bipod-rtx-video-recovery.py`)
Batch video processing with AI-powered event extraction.

Rather than sorting video files into folders, Bipod Video samples frames, tracks objects across time using ByteTrack, and generates searchable CSV timelines and padded object snapshots describing what occurred and when.

- **`bipod-rtx-video.py`**: Standard cross-platform video event extractor.
- **`bipod-rtx-video-recovery.py`**: Linux/WSL2 edition with built-in **`untrunc`** auto-recovery for incomplete `.partial.mp4` recordings (missing `moov` atoms).

**Typical Uses**
- MiBee camera archives
- Frigate exports
- MotionEye recordings
- Dashcam footage
- Trail and wildlife recordings
- Generic NVR / CCTV exports

**Features**
- TensorRT-accelerated RF-DETR Large inference
- ByteTrack multi-frame object tracking (`trackers` package)
- Priority-based video classification (`person` > pets/wildlife > vehicles)
- Peak-confidence cropped object snapshots (with 10% bounding-box padding and path-hash deduplication)
- <img width="700" height="280" alt="snapshots" src="https://github.com/user-attachments/assets/af15de2b-5250-4afb-95e8-ca850080d37a" />
- Searchable CSV event database (`events.csv`) & per-video summary reports (`video_summary.csv`)
- <img width="1451" height="370" alt="camerasql" src="https://github.com/user-attachments/assets/10cd5bab-2544-4089-81a7-a359dcc44697" />
- Fault-tolerant processing with track/snapshot safety caps (`500` tracks / `200` snapshots per video) and `failures.csv` logging

Instead of manually watching ten hours of footage, you can search `video_summary.csv` or `events.csv` for **Person**, **Car**, **Dog**, **Cat**, **Bird**, **Bicycle**, or **Truck** and jump straight to the relevant timestamp and snapshot.

---

### 📹 Bipod Live (`bipod-rtx-live.py`)
Multi-camera real-time AI event recording and monitoring.

Bipod Live monitors live camera streams using a shared TensorRT inference engine and records footage only when meaningful activity occurs.

Instead of endlessly recording empty driveways, paddocks, workshops, or hallways, Bipod Live captures events with bounded pre-event buffers, crash-safe recording, automatic recovery, SQLite indexing, and CSV track logging for later review.

<img width="1380" height="550" alt="cameravideos" src="https://github.com/user-attachments/assets/7d36e78a-06c3-4453-b137-6226b2db3fba" />

**Typical Uses**
- Home security
- Farm and rural property monitoring
- Wildlife observation
- Workshops and sheds
- Small businesses

**Key Features**
- Multi-camera real-time monitoring
- <img width="1876" height="280" alt="cameralogs" src="https://github.com/user-attachments/assets/56b39b7f-559d-47cb-a2de-8e5fce142bb3" />
- Shared RF-DETR TensorRT inference worker
- Per-camera ByteTrack object tracking
- Pre-event ring buffering & event-based recording
- SQLite WAL event indexing & completed object track CSV logging (`tracks.csv`)
- Partial `.mp4` recovery and `.protect` file preservation
- Automatic crash recovery, disk quota/retention management, and health/watchdog monitoring

**Architecture**
- **Camera Workers (`bipod-camera-<name>`)**: Isolated child processes handling RTSP, OpenCV, and HTTP MJPEG streams with automatic reconnection, frozen-frame detection, and frame publishing.
- **Inference Worker (`bipod-inference`)**: Single shared TensorRT detection model serving multiple cameras with automatic tiling, Non-Maximum Suppression (NMS), class filtering, and independent ByteTrack trackers per camera.
- **Supervisor & Recorder (Main Process)**: Manages event recordings, pre-event ring buffers, SQLite WAL indexing, `tracks.csv` exports, disk retention/quotas, health reporting, and `systemd` watchdog integration.

---

## Performance

Benchmarks performed on an **NVIDIA RTX 4060 Laptop GPU (8GB)** under WSL2 on Windows 11:

| Application | Mode | Approximate Speed |
|---|---|---|
| **Bipod Images** (`bipod-rtx.py`) | Resize | **60–80 img/s** |
| **Bipod Images** (`bipod-rtx.py`) | Tile (`704x704`) | **15–25 img/s** |
| **Bipod Video** (`bipod-rtx-video.py`) | Resize (`--sample-sec 2.0`) | **~10s per 2-minute video (~12× real-time)** |

- **Storage matters:** Keep media libraries and live recording buffers on WSL2's native Linux filesystem (`~/...`), not `/mnt/c/` or Windows-mounted USB drives (where I/O drops throughput by 10–16×).
- **Tiling trade-off:** For high-resolution stills (`1080p`/`4K`), `--mode tile` improves small/distant object detection by ~1.45× at ~4× processing time. For video, `--mode resize` is recommended by default so passing vehicles aren't sliced across tile borders.

---

## Quick Installation

### Requirements
- NVIDIA GPU with CUDA 12.x support (`nvidia-smi` working)
- WSL2 (Ubuntu/Debian) or native Linux *(Experimental: native Windows with Python 3.12)*
- Python 3.10+ (tested on Python 3.12, RF-DETR 1.12.0, Transformers 5.15.1, Torch 2.5.1+cu121)

### Option 1: Automated Install Script
```bash
./install-bipod-rtx.sh
source rfdetr-env/bin/activate
```

### Option 2: Manual Setup

1. **Install OS dependencies:**
   ```bash
   sudo apt update && sudo apt upgrade -y
   sudo apt install -y python3-pycuda python3-venv ffmpeg libgl1 chrony

   # Optional: only needed for bipod-rtx-video-recovery.py (.partial.mp4 moov recovery)
   sudo apt install -y untrunc
   ```

2. **Create virtual environment & install Python packages:**
   ```bash
   cd ~
   python3 -m venv rfdetr-env
   source rfdetr-env/bin/activate

   pip install --upgrade pip
   pip install tqdm opencv-python-headless av supervision trackers PyYAML psutil
   pip install "inference-models[trt10]"
   pip install "rfdetr[tensorrt]"
   ```

3. **Pin PyTorch to CUDA 12.1 (avoids CUDA 13 segfaults):**
   ```bash
   pip uninstall -y torch torchvision
   pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
   ```

4. **Verify the stack:**
   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   python -c "import tensorrt as trt; trt.Builder(trt.Logger(trt.Logger.WARNING)); print('TRT OK')"
   python -c "import pycuda.autoinit; print('pycuda OK')"
   ```
   *Expected: `2.5.1+cu121 True`, `TRT OK`, `pycuda OK`.*

5. **Build the TensorRT engine (one-time per GPU):**
   ```bash
   cd ~
   python - <<'EOF'
   from rfdetr import RFDETRLarge

   model = RFDETRLarge()
   engine_path = model.export(format="trt", output_dir="rfdetr_trt_model")
   print("Engine:", engine_path)
   EOF
   ```
   *For faster (slightly less accurate) inference, substitute `RFDETRMedium` or `RFDETRSmall` and pass `-m` to the scripts.*

---

## Usage

Always activate your virtual environment first:
```bash
source ~/rfdetr-env/bin/activate
```

### Image Processing (`bipod-rtx.py`)
```bash
# Preview routing decisions without copying files
python bipod-rtx.py -i ~/Pictures -o ~/Pictures_Sorted --mode both --dry-run

# Sort images
python bipod-rtx.py -i ~/Pictures -o ~/Pictures_Sorted --mode both

# Use a specific TensorRT engine
python bipod-rtx.py -i ~/Pictures -o ~/Pictures_Sorted     -m ~/rfdetr_trt_model/rfdetr-medium_fp16.trt --mode both
```

### Video Processing (`bipod-rtx-video.py` & `bipod-rtx-video-recovery.py`)
```bash
# Standard video event extraction
python bipod-rtx-video.py     -i ~/Videos     -o ~/Video_Events     -m ~/rfdetr_trt_model/rfdetr-large_fp16.trt

# Faster scan (sample every 5 seconds)
python bipod-rtx-video.py     -i ~/Videos     -o ~/Video_Events     --sample-sec 5

# Recover interrupted .partial.mp4 clips (Linux/WSL2 with untrunc)
python bipod-rtx-video-recovery.py     -i ~/Videos     -o ~/Video_Events     --sample-sec 0.5
```

### Live Camera Monitoring (`bipod-rtx-live.py`)
```bash
# Start live multi-camera monitoring
python bipod-rtx-live.py -c bipod-live-config.yaml
```

Useful Bipod Live command-line flags:
- `-c, --config <path>`: Specify the YAML config file (defaults to `bipod-live-config.yaml`)
- `--check-config`: Validate configuration and check whether the TensorRT engine path exists, then exit
- `--self-test`: Run built-in reliability self-tests in a temporary directory and exit
- `--version`: Print the Bipod Live version and exit

---

## Detection Priority Order

In `bipod-rtx.py` and `bipod-rtx-video.py`, files and videos are classified by the highest-priority object detected:

1. Person
2. Dog
3. Cat
4. Bird
5. Horse
6. Sheep
7. Cow
8. Motorcycle
9. Bicycle
10. Car
11. Truck
12. Bus
13. Train
14. Boat

---

## Video Output Files

- **`events.csv`**: Every tracked object with `video_file`, `video_primary_class`, `class_name`, `start_time_sec`, `end_time_sec`, `duration_sec`, `peak_confidence`, `track_id`, and `snapshot_file`.
- **`video_summary.csv`**: Per-video summary with `primary_class`, `total_unique_objects`, and JSON `class_counts`.
- **`snapshots/`**: Peak-confidence object crops (e.g., `cam_front_a1b2c3d4e5_track12_car.jpg`) for fast visual review.
- **`failures.csv`**: Logs corrupted or unreadable media without stopping the batch.

---

## Known Pitfalls & Troubleshooting

- **WSL2 Storage Location:** Keep media and live recording outputs on the native Linux filesystem, not `/mnt/c/` or USB mounts.
- **GPU-Specific Engines:** Rebuild `.trt` engines on the exact machine and TensorRT version where you run them.
- **CUDA 12.1 Pinning:** Keep `torch==2.5.1+cu121` to prevent CUDA 13 wheel conflicts.
- **`supervision >= 0.31.0`:** `ByteTrackTracker` is provided by the separate `trackers` package.
- **Headless Linux OpenCV:** Use `opencv-python-headless` rather than `opencv-python` on headless Linux/WSL environments, and avoid installing both into the same virtual environment.
- **If a file or stream fails:** Check `failures.csv` (or `--check-config` for Bipod Live), test playback in VLC, verify `nvidia-smi`, and ensure your `rfdetr-env` virtual environment is active.

---

## License & Acknowledgements

**Apache 2.0** — Do good things, share and share alike. Provided without warranty; work in progress.

Many thanks to **Roboflow (RF-DETR & Supervision)**, **NVIDIA TensorRT**, **ByteTrack**, **DeepSeek**, **Copilot**, **ChatGPT**, **Gemini**, **Gemma**, and **Google Search AI**.


---

# Disclaimer

This software is provided as-is without warranty.

Users are responsible for complying with all local laws, regulations, privacy requirements and surveillance legislation applicable in their jurisdiction.
