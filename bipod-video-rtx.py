#!/usr/bin/env python3
"""
Video event extractor using RF-DETR TensorRT.

Requires:
    pip install rfdetr opencv-python tqdm supervision av trackers

Example:
    python bipod-video-rtx.py -i ~/Videos -o ~/Video_Events \
        -m ~/rfdetr_trt_model/rfdetr-large_fp16.trt --sample-sec 2.0
"""

import os
import sys
import csv
import json
import argparse
import av
import cv2
import supervision as sv
from trackers import ByteTrackTracker

from collections import Counter
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from rfdetr import RFDETRInference


# --- CONFIGURATION ---
MODEL_PATH = "~/rfdetr_trt_model/rfdetr-large_fp16.trt"
DEFAULT_SOURCE = "~/Videos"
DEFAULT_OUTPUT = "~/Video_Events"
DEFAULT_CONF = 0.40
DEFAULT_SAMPLE_SEC = 2.0
MAX_TRACKS_PER_VIDEO = 500
MAX_SNAPSHOTS_PER_VIDEO = 200

# First matching class wins when choosing a video's primary classification.
PRIORITY = [
    # Humans first
    "person",

    # Animals
    "dog",
    "cat",
    "bird",
    "horse",
    "sheep",
    "cow",

    # Vehicles
    "motorcycle",
    "bicycle",
    "car",
    "truck",
    "bus",
    "train",
    "boat",

    # Everything else
]

ALLOWED_CLASSES = {
    "person",
    "dog",
    "cat",
    "bird",
    "horse",
    "sheep",
    "cow",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "boat",
    "train",
}

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".mjpg"
}


def pick_primary(detected):
    """Choose the highest-priority detected class."""
    for class_name in PRIORITY:
        if class_name in detected:
            return class_name
    return sorted(detected)[0] if detected else "empty_or_unknown"


def parse_args():
    parser = argparse.ArgumentParser(prog="bipod-video-rtx")
    parser.add_argument("--input", "-i", default=DEFAULT_SOURCE)
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT)
    parser.add_argument("--model", "-m", default=MODEL_PATH)
    parser.add_argument("--conf", "-c", type=float, default=DEFAULT_CONF)
    parser.add_argument(
        "--sample-sec", type=float, default=DEFAULT_SAMPLE_SEC,
        help="Process 1 frame every X seconds"
    )

    # Tiling / resizing flags.
    parser.add_argument(
        "--mode", choices=["resize", "tile", "auto"], default="auto",
        help="resize: fast; tile: slow/high accuracy; auto: resize small, tile large"
    )
    parser.add_argument(
        "--tile-threshold", type=int, default=1000,
        help="Tile frames larger than this in auto mode"
    )
    parser.add_argument(
        "--tile-size", type=int, default=704,
        help="Tile dimensions (704 matches RF-DETR Large)"
    )
    parser.add_argument(
        "--tile-overlap", type=int, default=100,
        help="Tile overlap in pixels"
    )
    parser.add_argument(
        "--max-edge", type=int, default=1920,
        help="Downscale frames larger than this before processing"
    )
    return parser.parse_args()


def log_failure(log_path, video_path, reason):
    path = Path(log_path)
    is_new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(["timestamp", "video_file", "reason"])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            str(video_path),
            reason
        ])


def predict_frame(img, predictor, conf_thresh, args):
    """Apply max-edge downscaling and optional tiling; return detections and image."""
    long_edge = max(img.shape[:2])

    if long_edge > args.max_edge:
        scale = args.max_edge / long_edge
        new_size = (
            max(1, int(img.shape[1] * scale)),
            max(1, int(img.shape[0] * scale))
        )
        img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
        long_edge = max(img.shape[:2])

    def rtdetr_predict(arr):
        # RF-DETR Inference returns sv.Detections natively.
        return predictor.predict(arr, threshold=conf_thresh)

    use_tiles = (
        args.mode == "tile"
        or (args.mode == "auto" and long_edge >= args.tile_threshold)
    )

    if use_tiles:
        slicer = sv.InferenceSlicer(
            callback=rtdetr_predict,
            slice_wh=(args.tile_size, args.tile_size),
            overlap_wh=(args.tile_overlap, args.tile_overlap),
            overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
        )
        detections = slicer(img)
    else:
        detections = rtdetr_predict(img)
        print(type(detections))
        print(dir(detections))

        if hasattr(detections, "data"):
            print(detections.data)

    return detections, img


def process_video(video_path, predictor, args, snapshot_dir):
    events = []
    video_basename = os.path.basename(video_path)

    snapshot_count = 0
    snapshot_limit_reached = False

    with av.open(video_path) as container:

        try:
            stream = container.streams.video[0]
        except Exception as exc:
            raise ValueError(
                f"FFmpeg failed to find a video stream: {exc}"
            )

        if stream.average_rate is None:
            raise ValueError(
                "Could not determine the video's average frame rate"
            )

        native_fps = float(stream.average_rate)

        if native_fps <= 0:
            raise ValueError(
                f"Invalid video frame rate: {native_fps}"
            )

        frames_to_skip = max(
            1,
            int(native_fps * args.sample_sec)
        )

        tracker = ByteTrackTracker(
            frame_rate=max(
                1,
                int(1.0 / args.sample_sec)
            )
        )

        active_tracks = {}
        frame_idx = 0

        try:

            for frame in container.decode(video=0):

                if frame_idx % frames_to_skip != 0:
                    frame_idx += 1
                    continue

                img = frame.to_ndarray(format="bgr24")

                timestamp_sec = (
                    float(frame.time)
                    if frame.time is not None
                    else frame_idx / native_fps
                )

                detections, proc_img = predict_frame(
                    img,
                    predictor,
                    args.conf,
                    args
                )

                detections = tracker.update(detections)

                if (
                    detections.tracker_id is None
                    or detections.data is None
                    or "class_name" not in detections.data
                ):
                    frame_idx += 1
                    continue

                class_names = detections.data["class_name"]

                for xyxy, conf, class_name, track_id in zip(
                    detections.xyxy,
                    detections.confidence,
                    class_names,
                    detections.tracker_id
                ):

                    if track_id is None:
                        continue

                    track_id = int(track_id)

                    class_name = str(class_name)

                    if class_name not in ALLOWED_CLASSES:
                        continue

                    conf_float = float(conf)
                    is_new_peak = False

                    if track_id not in active_tracks:

                        if len(active_tracks) >= MAX_TRACKS_PER_VIDEO:
                            continue

                        active_tracks[track_id] = {
                            "class_name": class_name,
                            "start_time": timestamp_sec,
                            "last_seen": timestamp_sec,
                            "peak_conf": conf_float,
                            "snapshot_file": ""
                        }

                        is_new_peak = True

                    else:

                        active_tracks[track_id]["last_seen"] = (
                            timestamp_sec
                        )

                        if (
                            conf_float >
                            active_tracks[track_id]["peak_conf"]
                        ):
                            active_tracks[track_id]["peak_conf"] = (
                                conf_float
                            )
                            is_new_peak = True

                    if is_new_peak:

                        x1, y1, x2, y2 = map(
                            int,
                            xyxy
                        )

                        pad_x = int(
                            (x2 - x1) * 0.1
                        )

                        pad_y = int(
                            (y2 - y1) * 0.1
                        )

                        cx1 = max(
                            0,
                            x1 - pad_x
                        )

                        cy1 = max(
                            0,
                            y1 - pad_y
                        )

                        cx2 = min(
                            proc_img.shape[1],
                            x2 + pad_x
                        )

                        cy2 = min(
                            proc_img.shape[0],
                            y2 + pad_y
                        )

                        crop = proc_img[
                            cy1:cy2,
                            cx1:cx2
                        ]

                        if crop.size > 0:

                            if (
                                snapshot_count >=
                                MAX_SNAPSHOTS_PER_VIDEO
                            ):

                                if not snapshot_limit_reached:
                                    print(
                                        f"[warn] "
                                        f"{video_basename}: "
                                        f"snapshot limit "
                                        f"({MAX_SNAPSHOTS_PER_VIDEO}) "
                                        f"reached"
                                    )

                                    snapshot_limit_reached = True

                                continue

                            snap_name = (
                                f"{os.path.splitext(video_basename)[0]}"
                                f"_track{track_id}"
                                f"_{class_name}.jpg"
                            )

                            snap_path = os.path.join(
                                snapshot_dir,
                                snap_name
                            )

                            if cv2.imwrite(
                                snap_path,
                                crop
                            ):
                                active_tracks[track_id][
                                    "snapshot_file"
                                ] = snap_name

                                snapshot_count += 1

                frame_idx += 1

        except Exception as exc:
            raise ValueError(
                f"Error during frame decoding or inference: {exc}"
            ) from exc

    class_counts = Counter(
        track["class_name"]
        for track in active_tracks.values()
    )

    primary_class = pick_primary(
        set(class_counts)
    )

    total_objects = sum(
        class_counts.values()
    )

    for track_id, track in active_tracks.items():

        duration = (
            track["last_seen"]
            - track["start_time"]
        )

        events.append({
            "video_file": video_basename,
            "video_primary_class": primary_class,
            "class_name": track["class_name"],
            "start_time_sec": round(
                track["start_time"],
                2
            ),
            "end_time_sec": round(
                track["last_seen"],
                2
            ),
            "duration_sec": round(
                duration,
                2
            ),
            "peak_confidence": round(
                track["peak_conf"],
                2
            ),
            "track_id": track_id,
            "snapshot_file": track["snapshot_file"],
        })

    summary = {
        "video_file": video_basename,
        "primary_class": primary_class,
        "total_unique_objects": total_objects,
        "class_counts": dict(class_counts),
    }

    return events, summary


def open_compatible_csv(output_dir, filename, fieldnames):
    """
    Append to a CSV with a matching header.
    If an older file has a different schema, preserve it and use a new filename.
    """
    path = os.path.join(output_dir, filename)

    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "r", newline="", encoding="utf-8") as existing_file:
            existing_header = next(csv.reader(existing_file), [])

        if existing_header != fieldnames:
            stem, extension = os.path.splitext(filename)
            path = os.path.join(output_dir, f"{stem}_enhanced{extension}")

            if os.path.exists(path) and os.path.getsize(path) > 0:
                with open(path, "r", newline="", encoding="utf-8") as existing_file:
                    enhanced_header = next(csv.reader(existing_file), [])
                if enhanced_header != fieldnames:
                    raise ValueError(
                        f"{path} exists but has an incompatible CSV header. "
                        "Please rename it or choose another output directory."
                    )

    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    file_handle = open(path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(file_handle, fieldnames=fieldnames)

    if not file_exists:
        writer.writeheader()

    return file_handle, writer, path


def main():
    args = parse_args()

    if args.sample_sec <= 0:
        print("Error: --sample-sec must be greater than zero.", file=sys.stderr)
        return 2
    if args.conf < 0 or args.conf > 1:
        print("Error: --conf must be between 0 and 1.", file=sys.stderr)
        return 2
    if args.max_edge <= 0 or args.tile_size <= 0:
        print("Error: --max-edge and --tile-size must be greater than zero.", file=sys.stderr)
        return 2
    if args.tile_overlap < 0 or args.tile_overlap >= args.tile_size:
        print("Error: --tile-overlap must be >= 0 and smaller than --tile-size.", file=sys.stderr)
        return 2

    cumulative_counts = Counter()
    source_dir = os.path.abspath(os.path.expanduser(args.input))
    output_root = os.path.abspath(os.path.expanduser(args.output))
    model_path = os.path.abspath(os.path.expanduser(args.model))

    if not os.path.isdir(source_dir):
        print(f"Error: input directory does not exist: {source_dir}", file=sys.stderr)
        return 2

    snapshot_dir = os.path.join(output_root, "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)

    print(f"--> Loading TensorRT engine: {model_path}")
    predictor = RFDETRInference(model_path)
    print(type(predictor))
    print(dir(predictor))
    print("Class names:")
    print(predictor.class_names)
    print(type(predictor.class_names))


    print(f"--> Scanning for videos in {source_dir}...")
    all_videos = []
    for root, _, files in os.walk(source_dir):
        for filename in files:
            if Path(filename).suffix.lower() in VIDEO_EXTENSIONS:
                all_videos.append(os.path.join(root, filename))

    all_videos.sort()
    print(
        f"--> Found {len(all_videos)} videos. "
        f"Mode: {args.mode}, Sample: {args.sample_sec}s"
    )

    os.makedirs(output_root, exist_ok=True)

    event_fields = [
        "video_file", "video_primary_class", "class_name",
        "start_time_sec", "end_time_sec", "duration_sec",
        "peak_confidence", "track_id", "snapshot_file"
    ]
    summary_fields = [
        "video_file", "primary_class",
        "total_unique_objects", "class_counts"
    ]

    csv_file, writer, csv_out = open_compatible_csv(
        output_root, "events.csv", event_fields
    )
    summary_file, summary_writer, csv_sum = open_compatible_csv(
        output_root, "video_summary.csv", summary_fields
    )
    csv_err = os.path.join(output_root, "failures.csv")

    try:
        pbar = tqdm(all_videos, desc="Processing Videos", unit="vid")

        for vid_path in pbar:
            try:
                events, summary = process_video(
                    vid_path, predictor, args, snapshot_dir
                )

                for event in events:
                    writer.writerow(event)
                csv_file.flush()

                summary_writer.writerow({
                    "video_file": summary["video_file"],
                    "primary_class": summary["primary_class"],
                    "total_unique_objects": summary["total_unique_objects"],
                    "class_counts": json.dumps(
                        summary["class_counts"], sort_keys=True
                    ),
                })
                summary_file.flush()

                cumulative_counts.update(summary["class_counts"])
                running_total = sum(cumulative_counts.values())
                running_text = ", ".join(
                    f"{name}:{count}"
                    for name, count in cumulative_counts.most_common()
                )

                pbar.set_postfix_str(
                    f"video={summary['primary_class']} "
                    f"({summary['total_unique_objects']}) | "
                    f"total={running_total} | {running_text}"
                )

            except Exception as exc:
                print(
                    f"\n[skip] {os.path.basename(vid_path)}: {exc}",
                    file=sys.stderr
                )
                log_failure(csv_err, vid_path, str(exc))

    finally:
        csv_file.close()
        summary_file.close()

    print(f"\nAll done! Events saved to: {csv_out}")
    print(f"Video summaries saved to: {csv_sum}")
    print(f"Snapshots saved to: {snapshot_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
