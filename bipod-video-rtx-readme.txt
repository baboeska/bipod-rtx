# AI BIPOD for Video (NVIDIA TensorRT)

## Ultra-fast video indexing with AI object detection

AI Bipod for Video scans entire video archives and creates a searchable event database using RF-DETR Large running on NVIDIA TensorRT.

Instead of watching hours of footage, Bipod identifies what appeared in each video, when it appeared, how long it remained visible, and saves representative snapshots for rapid review.

Work in progress, enjoy this beta that might work for you :)

Designed for:

- MiBee camera archives
- Frigate exports
- MotionEye recordings
- Dashcam footage
- Trail and wildlife cameras
- General CCTV and security footage

---

## Features

✅ RF-DETR Large object detection (TensorRT accelerated)

✅ ByteTrack object tracking

✅ Priority-based event classification

✅ Automatic snapshot extraction

✅ CSV event database generation

✅ Video summary reports

✅ Fault-tolerant processing of large archives

✅ Protection against excessive object tracks and snapshot generation

---

## Performance

Because Bipod samples frames (default: every 2 seconds) and performs inference using TensorRT, video archives can be processed significantly faster than real time.

Typical results:

| Hardware | Performance |
|-----------|-----------|
| RTX 4060 Laptop GPU | Approximately 10 seconds for a 2-minute video |

Actual performance depends on:

- Video resolution
- Sampling interval
- Tiling mode
- Number of objects present
- GPU model

---

## Detection Priority

Videos are automatically classified according to the highest-priority object detected.

Current priority order:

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

For example:

- Person + Car → classified as Person
- Dog + Car → classified as Dog
- Bird + Truck → classified as Bird

---

## Requirements

You must have:

- NVIDIA GPU
- CUDA-compatible drivers
- TensorRT environment installed
- RF-DETR TensorRT engine generated

Required Python packages:

```bash
pip install av supervision tqdm opencv-python trackers rfdetr
```

The TensorRT engine must already exist:

```text
rfdetr-large_fp16.trt
```

---

## Usage

```bash
python bipod-video-rtx.py \
    -i ~/Videos \
    -o ~/Video_Events \
    -m ~/rfdetr_trt_model/rfdetr-large_fp16.trt
```

---

## Performance Tuning

### Increase Processing Speed

Sample fewer frames:

```bash
python bipod-video-rtx.py \
    -i ~/Videos \
    -o ~/Video_Events \
    --sample-sec 5
```

Larger values:

- Faster processing
- Lower GPU usage
- Slightly reduced temporal accuracy

### Processing Modes

Automatic mode (default):

```bash
--mode auto
```

Force resize mode:

```bash
--mode resize
```

Force tiled inference:

```bash
--mode tile
```

Resize mode is usually the fastest.

Tile mode provides improved small-object detection at the cost of processing speed.

---

## Output Files

### events.csv

Detailed object event database.

| Column | Description |
|----------|-----------|
| video_file | Source video |
| video_primary_class | Highest-priority class detected |
| class_name | Object detected |
| start_time_sec | First appearance time |
| end_time_sec | Last appearance time |
| duration_sec | Time object remained visible |
| peak_confidence | Highest confidence seen |
| track_id | ByteTrack identifier |
| snapshot_file | Representative snapshot image |

---

### video_summary.csv

Summary of each processed video.

Example:

```json
{
  "primary_class": "person",
  "total_unique_objects": 7,
  "class_counts": {
    "person": 2,
    "car": 4,
    "dog": 1
  }
}
```

---

### snapshots/

Contains cropped object snapshots automatically extracted from videos.

Examples:

```text
camera1_track12_person.jpg
camera1_track17_car.jpg
camera1_track25_dog.jpg
```

Snapshots are useful for quickly reviewing events without opening the source footage.

(Note: A unique hash is added to the filename to prevent snapshots from different folders overwriting each other).

---

### failures.csv

If a video cannot be processed, Bipod logs the error and continues scanning.

Examples:

- Corrupted video files
- Missing codecs
- Invalid containers
- FFmpeg decoding failures

This allows large archives to be processed without stopping on a single bad file.

---

## Built-in Safety Features

To improve stability when processing unknown or potentially corrupted media:

- Maximum tracked objects per video: 500
- Maximum snapshots per video: 200
- Graceful error handling
- Failure logging
- Safe continuation after errors

---

## Example Workflow

1. Point Bipod at a directory containing months of CCTV footage.
2. Let Bipod analyse the archive.
3. Open `video_summary.csv`.
4. Search for videos classified as `person`.
5. Review the generated snapshots.
6. Open only the relevant recordings.

---

## Intended Usage

The goal is simple:

**Find interesting footage without watching hours of empty video.**

Whether you're reviewing security camera recordings, wildlife footage, or dashcam archives, Bipod transforms unstructured video collections into a searchable event database.

---

## Problems?

If a file fails:

1. Check `failures.csv`
2. Verify the video can be played normally in VLC
3. Confirm the TensorRT engine loads correctly
4. Ensure NVIDIA drivers are installed and CUDA is available
5. Ensure your system software is updated as appropriate, and you have correct software versions.
6. Try re-running the installer and re-activating the virtual environment as this software is picky re versions.

If all else fails:

Ask your favourite AI.
