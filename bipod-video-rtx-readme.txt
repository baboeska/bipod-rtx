markdown

# AI BIPOD for Video (NVIDIA TensorRT)

## Batch video processor with object event extraction.

This script scans a directory of video files, samples a frame every few seconds, and uses RF-DETR Large (via TensorRT) to log object events into a searchable CSV. 

Instead of sorting files, it creates a timeline: it tells you exactly when a person, car, or animal entered the frame and how long they stayed. 

**Performance:**
Because it samples frames (default: 1 frame every 2 seconds) and uses GPU acceleration, it processes video archives at incredible speeds. 
- **RTX 4060M (TensorRT):** Processes a 10-minute video in just a few seconds.

Intended usage: Rapidly indexing MiBee, Frigate, MotionEye, or generic security camera archives to find out *what* happened and *when*, without watching hours of empty footage.

---

## Requirements

You need the `rfdetr` TensorRT environment set up (see the main RTX image README), plus the `av` and `supervision` libraries:

```bash
source ~/rfdetr-env/bin/activate
pip install av supervision

You also need the TensorRT engine (e.g., rfdetr-large_fp16.trt) already built for your GPU.
Usage

Point the script at your folder of videos.
bash

python bipod-video-rtx.py -i ~/Videos -o ~/Video_Events -m ~/rfdetr_trt_model/rfdetr-large_fp16.trt

Performance Tuning

By default, it samples 1 frame every 2 seconds. If you want it to process even faster, you can increase the sample time (e.g., check every 5 seconds):
bash

python bipod-video-rtx.py -i ~/Videos -o ~/Video_Events --sample-sec 5.0

Understanding the Output

The script creates two files in your output directory:
1. events.csv

This is the main output. It appends to this file every time you run the script, creating a permanent database of your video archive.
Column	Description
video_file	The name of the video file.
class_name	The object detected (e.g., person, car, dog).
start_time_sec	The exact timestamp in the video where the object first appeared (e.g., 145.2 for 2:25.2).
end_time_sec	The timestamp where the object was last seen.
duration_sec	How long the object was on screen (End - Start).
peak_confidence	The highest confidence score recorded for this object.
track_id	The internal ID ByteTrack assigned to the object.
2. failures.csv

If a video is corrupted, 0 bytes, or missing a codec, the script logs the exact FFmpeg error message here and safely moves on to the next file.
Problems?

If a specific camera format fails, the error will be logged in failures.csv. If you need help, raise an issue here, or consult your favourite AI.