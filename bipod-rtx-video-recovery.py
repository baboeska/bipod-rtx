#!/usr/bin/env python3
"""
Video event extractor using RF-DETR TensorRT.

Requires:
    pip install rfdetr opencv-python tqdm supervision av trackers
    sudo apt update && sudo apt install -y untrunc


Example:
    python bipod-rtx-video-enhanced.py -i ~/Videos -o ~/Video_Events \
        -m ./rfdetr_trt_model/rfdetr-large_fp16.trt --sample-sec 2.0
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import av
import cv2
import supervision as sv
from rfdetr import RFDETRInference
from rfdetr.assets.coco_classes import COCO_CLASSES
from tqdm import tqdm
from trackers import ByteTrackTracker

import shutil
import subprocess
import tempfile
import time


# --- CONFIGURATION ---

MODEL_PATH = "./rfdetr_trt_model/rfdetr-large_fp16.trt"
DEFAULT_SOURCE = "~/Videos"
DEFAULT_OUTPUT = "~/Video_Events"
DEFAULT_CONF = 0.4
DEFAULT_SAMPLE_SEC = 0.5

MAX_TRACKS_PER_VIDEO = 500
MAX_SNAPSHOTS_PER_VIDEO = 200

PRIORITY = [
    "person",
    "dog", "cat", "bird", "horse", "sheep", "cow",
    "motorcycle", "bicycle", "car", "truck", "bus",
    "train", "boat",
]

PRIORITY_RANK = {name: idx for idx, name in enumerate(PRIORITY)}
ALLOWED_CLASSES = set(PRIORITY)

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".mjpg"
}


def pick_primary(detected):
    """Choose the highest-priority detected class."""
    if not detected:
        return "empty_or_unknown"

    return min(
        detected,
        key=lambda name: (
            PRIORITY_RANK.get(name, len(PRIORITY_RANK)),
            name,
        ),
    )


def is_within(path, parent):
    """True when path is parent itself or is below parent."""
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def parse_args():
    parser = argparse.ArgumentParser(prog="bipod-rtx-video-enhanced")

    parser.add_argument("--input", "-i", default=DEFAULT_SOURCE)
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT)
    parser.add_argument("--model", "-m", default=MODEL_PATH)
    parser.add_argument("--conf", "-c", type=float, default=DEFAULT_CONF)

    parser.add_argument(
        "--sample-sec",
        type=float,
        default=DEFAULT_SAMPLE_SEC,
        help="Approximate interval between sampled frames",
    )

    parser.add_argument(
        "--mode",
        choices=["resize", "tile", "auto"],
        default="resize",
        help="resize: full-frame (best for cars/large objects); tile: small distant objects; auto: tile large frames",
    )

    parser.add_argument(
        "--tile-threshold",
        type=int,
        default=1000,
        help="Tile frames whose longest edge is at least this size in auto mode",
    )

    parser.add_argument(
        "--tile-size",
        type=int,
        default=704,
        help="Tile dimensions",
    )

    parser.add_argument(
        "--tile-overlap",
        type=int,
        default=100,
        help="Tile overlap in pixels",
    )

    parser.add_argument(
        "--max-edge",
        type=int,
        default=1920,
        help="Downscale frames larger than this before processing",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print per-frame raw detection and tracker debug output",
    )

    return parser.parse_args()


def log_failure(log_path, video_path, reason):
    path = Path(log_path)
    is_new = not path.exists() or path.stat().st_size == 0

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if is_new:
            writer.writerow(["timestamp", "video_file", "reason"])

        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            str(video_path),
            reason,
        ])


def build_predictor_and_slicer(
    predictor, conf_thresh, tile_size, tile_overlap
):
    def rtdetr_predict_rgb(arr):
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        return predictor.predict(rgb, threshold=conf_thresh)

    slicer = sv.InferenceSlicer(
        callback=rtdetr_predict_rgb,
        slice_wh=(tile_size, tile_size),
        overlap_wh=(tile_overlap, tile_overlap),
        overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
    )

    return rtdetr_predict_rgb, slicer


def predict_frame(img, args, rtdetr_predict_rgb, slicer):
    """Apply resizing and optional tiling."""
    long_edge = max(img.shape[:2])

    if long_edge > args.max_edge:
        scale = args.max_edge / long_edge

        new_size = (
            max(1, int(img.shape[1] * scale)),
            max(1, int(img.shape[0] * scale)),
        )

        img = cv2.resize(
            img,
            new_size,
            interpolation=cv2.INTER_AREA,
        )

        long_edge = max(img.shape[:2])

    use_tiles = (
        args.mode == "tile"
        or (
            args.mode == "auto"
            and long_edge >= args.tile_threshold
        )
    )

    detections = slicer(img) if use_tiles else rtdetr_predict_rgb(img)

    return detections, img


def unique_video_prefix(video_rel):
    """Produce a unique, filesystem-safe prefix from a relative video path."""
    rel = Path(video_rel)

    readable = "_".join(rel.with_suffix("").parts)
    readable = "".join(
        char if char.isalnum() or char in "-_" else "_"
        for char in readable
    )

    digest = hashlib.sha1(
        str(rel).encode("utf-8")
    ).hexdigest()[:10]

    return f"{readable}_{digest}"

def recover_partial_mp4(partial_path, all_videos, temp_dir):
    """
    Attempt to rebuild the missing moov atom of a stale .partial.mp4
    using untrunc and a healthy reference video from the same camera.
    Returns the path to the repaired temporary MP4, or None if unavailable.
    """
    # Skip if modified in the last 30s (likely still being recorded)
    try:
        if time.time() - os.path.getmtime(partial_path) < 30:
            return None
    except OSError:
        return None

    if shutil.which("untrunc") is None:
        return None

    partial_name = os.path.basename(partial_path)
    # Extract camera prefix e.g. 'cam_40_' from 'cam_40_20261204_...'
    parts = partial_name.split("_")
    cam_prefix = "_".join(parts[:2]) + "_" if len(parts) >= 2 else ""

    # Prefer a healthy video from the exact same camera and directory
    parent_dir = os.path.dirname(partial_path)
    candidates = [
        v for v in all_videos
        if not v.endswith(".partial.mp4")
        and os.path.basename(v).startswith(cam_prefix)
    ]

    if not candidates:
        return None

    # Sort so videos in the same directory come first
    candidates.sort(key=lambda v: os.path.dirname(v) != parent_dir)
    reference_vid = candidates[0]

    # Copy partial file into temp_dir so untrunc writes its output there
    temp_partial = os.path.join(temp_dir, partial_name)
    shutil.copy2(partial_path, temp_partial)

    try:
        subprocess.run(
            ["untrunc", reference_vid, temp_partial],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=60,
        )
    except Exception:
        return None

    # untrunc outputs <filename>_fixed.mp4 next to the input file
    fixed_path = f"{temp_partial}_fixed.mp4"
    if os.path.isfile(fixed_path) and os.path.getsize(fixed_path) > 0:
        return fixed_path

    return None

def process_video(
    video_path,
    video_rel,
    args,
    snapshot_dir,
    rtdetr_predict_rgb,
    slicer,
):
    events = []
    video_prefix = unique_video_prefix(video_rel)

    snapshot_count = 0
    snapshot_limit_reached = False

    with av.open(video_path) as container:

        if not container.streams.video:
            raise ValueError("No video stream found")

        stream = container.streams.video[0]

        if stream.average_rate is None:
            raise ValueError("Could not determine average frame rate")

        native_fps = float(stream.average_rate)

        if native_fps <= 0:
            raise ValueError(f"Invalid video frame rate: {native_fps}")

        frames_to_skip = max(
            1,
            round(native_fps * args.sample_sec),
        )

        sampled_fps = native_fps / frames_to_skip

        tracker = ByteTrackTracker(
            frame_rate=sampled_fps,
            track_activation_threshold=args.conf,
            minimum_consecutive_frames=1,
            minimum_iou_threshold=0.3,
            lost_track_buffer=60,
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
                    args,
                    rtdetr_predict_rgb,
                    slicer,
                )

                if args.debug:
                    print("\n--- RAW RF-DETR OUTPUT ---")
                    print("Count:", len(detections))
                    if len(detections) > 0:
                        print("Boxes:", detections.xyxy[:5])
                        print("Confidence:", detections.confidence[:5])
                        print("Class IDs:", detections.class_id[:20])
                    print("--------------------------")

                detections = tracker.update(detections)

                if (
                    len(detections) == 0
                    or detections.tracker_id is None
                    or detections.class_id is None
                    or detections.confidence is None
                ):
                    frame_idx += 1
                    continue

                if args.debug:
                    print("\n--- TRACKER DEBUG ---")
                    print("Detection count:", len(detections))
                    print("Class IDs:", detections.class_id.tolist())
                    print("Tracker IDs:", detections.tracker_id.tolist())
                    print("Mapped classes:", [
                        COCO_CLASSES.get(int(cid), "UNKNOWN")
                        for cid in detections.class_id
                    ])
                    print("---------------------")

                for xyxy, conf, cls_id, track_id in zip(
                    detections.xyxy,
                    detections.confidence,
                    detections.class_id,
                    detections.tracker_id,
                ):
                    if track_id is None:
                        continue

                    track_id = int(track_id)
                    cls_idx = int(cls_id)

                    # RF-DETR COCO category IDs are sparse and 1-based.
                    class_name = COCO_CLASSES.get(cls_idx)

                    if class_name is None or class_name not in ALLOWED_CLASSES:
                        continue

                    conf_float = float(conf)

                    is_new_track = track_id not in active_tracks
                    is_new_peak = False
                    old_snapshot_file = ""

                    if is_new_track:

                        if len(active_tracks) >= MAX_TRACKS_PER_VIDEO:
                            continue

                        active_tracks[track_id] = {
                            "class_name": class_name,
                            "start_time": timestamp_sec,
                            "last_seen": timestamp_sec,
                            "peak_conf": conf_float,
                            "snapshot_file": "",}
                        

                        is_new_peak = True

                    else:

                        track = active_tracks[track_id]
                        track["last_seen"] = timestamp_sec

                        if conf_float > track["peak_conf"]:
                            track["peak_conf"] = conf_float
                            if track["class_name"] != class_name:
                                old_snapshot_file = track["snapshot_file"]
                                track["class_name"] = class_name
                            is_new_peak = True

                    if not is_new_peak:
                        continue

                    x1, y1, x2, y2 = map(int, xyxy)

                    # Clamp coordinates and apply 10% padding.
                    pad_x = max(0, int((x2 - x1) * 0.1))
                    pad_y = max(0, int((y2 - y1) * 0.1))

                    cx1 = max(0, x1 - pad_x)
                    cy1 = max(0, y1 - pad_y)
                    cx2 = min(proc_img.shape[1], x2 + pad_x)
                    cy2 = min(proc_img.shape[0], y2 + pad_y)

                    if cx2 <= cx1 or cy2 <= cy1:
                        continue

                    crop = proc_img[cy1:cy2, cx1:cx2]

                    if crop.size == 0:
                        continue

                    track = active_tracks[track_id]

                    # Existing snapshot gets updated in place.
                    # Only new tracks consume the snapshot quota.
                    has_snapshot = bool(track["snapshot_file"])

                    if not has_snapshot:

                        if snapshot_count >= MAX_SNAPSHOTS_PER_VIDEO:

                            if not snapshot_limit_reached:
                                print(
                                    f"[warn] {video_rel}: "
                                    f"snapshot limit "
                                    f"({MAX_SNAPSHOTS_PER_VIDEO}) reached"
                                )

                                snapshot_limit_reached = True

                            continue

                    snap_name = (
                        f"{video_prefix}_track{track_id}_"
                        f"{track['class_name']}.jpg"
                    )

                    snap_path = os.path.join(
                        snapshot_dir,
                        snap_name,
                    )

                    if cv2.imwrite(snap_path, crop):

                        if old_snapshot_file and old_snapshot_file != snap_name:
                            old_path = os.path.join(
                                snapshot_dir,
                                old_snapshot_file,
                            )
                            if os.path.exists(old_path):
                                try:
                                    os.remove(old_path)
                                except OSError:
                                    pass

                        track["snapshot_file"] = snap_name

                        if not has_snapshot:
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

    primary_class = pick_primary(set(class_counts))
    total_objects = sum(class_counts.values())

    for track_id, track in active_tracks.items():

        duration = max(
            0.0,
            track["last_seen"] - track["start_time"],
        )

        events.append({
            "video_file": video_rel,
            "video_primary_class": primary_class,
            "class_name": track["class_name"],
            "start_time_sec": round(track["start_time"], 2),
            "end_time_sec": round(track["last_seen"], 2),
            "duration_sec": round(duration, 2),
            "peak_confidence": round(track["peak_conf"], 2),
            "track_id": track_id,
            "snapshot_file": track["snapshot_file"],
        })

    summary = {
        "video_file": video_rel,
        "primary_class": primary_class,
        "total_unique_objects": total_objects,
        "class_counts": dict(class_counts),
    }

    return events, summary


def open_compatible_csv(output_dir, filename, fieldnames):
    """
    Append to a matching CSV schema.
    Preserve older incompatible CSVs and use a new filename.
    """
    path = os.path.join(output_dir, filename)

    if os.path.exists(path) and os.path.getsize(path) > 0:

        with open(path, "r", newline="", encoding="utf-8") as file:
            existing_header = next(csv.reader(file), [])

        if existing_header != fieldnames:

            stem, extension = os.path.splitext(filename)

            path = os.path.join(
                output_dir,
                f"{stem}_enhanced{extension}",
            )

            if os.path.exists(path) and os.path.getsize(path) > 0:

                with open(
                    path, "r", newline="", encoding="utf-8"
                ) as file:

                    enhanced_header = next(csv.reader(file), [])

                if enhanced_header != fieldnames:
                    raise ValueError(
                        f"{path} exists with an incompatible header. "
                        "Rename it or choose another output directory."
                    )

    file_exists = os.path.exists(path) and os.path.getsize(path) > 0

    file_handle = open(
        path,
        "a",
        newline="",
        encoding="utf-8",
    )

    writer = csv.DictWriter(
        file_handle,
        fieldnames=fieldnames,
    )

    if not file_exists:
        writer.writeheader()

    return file_handle, writer, path


def main():
    args = parse_args()

    # --- VALIDATION ---

    if args.sample_sec <= 0:
        print(
            "Error: --sample-sec must be greater than zero.",
            file=sys.stderr,
        )
        return 2

    if not 0 <= args.conf <= 1:
        print(
            "Error: --conf must be between 0 and 1.",
            file=sys.stderr,
        )
        return 2

    if args.max_edge <= 0:
        print("Error: --max-edge must be positive.", file=sys.stderr)
        return 2

    if args.tile_size <= 0:
        print("Error: --tile-size must be positive.", file=sys.stderr)
        return 2

    if args.tile_threshold <= 0:
        print(
            "Error: --tile-threshold must be positive.",
            file=sys.stderr,
        )
        return 2

    if (
        args.tile_overlap < 0
        or args.tile_overlap >= args.tile_size
    ):
        print(
            "Error: --tile-overlap must be >= 0 and "
            "smaller than --tile-size.",
            file=sys.stderr,
        )
        return 2

    source_dir = os.path.abspath(
        os.path.expanduser(args.input)
    )

    output_root = os.path.abspath(
        os.path.expanduser(args.output)
    )

    model_path = os.path.abspath(
        os.path.expanduser(args.model)
    )

    if is_within(output_root, source_dir):
        print(
            "Error: output directory cannot be inside "
            "the input directory.",
            file=sys.stderr,
        )
        return 2

    if not os.path.isdir(source_dir):
        print(
            f"Error: input directory does not exist: {source_dir}",
            file=sys.stderr,
        )
        return 2

    if not os.path.isfile(model_path):
        print(
            f"Error: TensorRT engine not found: {model_path}",
            file=sys.stderr,
        )
        return 1

    # --- LOAD MODEL ---

    print(f"--> Loading TensorRT engine: {model_path}")

    try:
        predictor = RFDETRInference(model_path)

    except Exception as exc:
        print(
            f"Error: could not load TensorRT engine: {exc}",
            file=sys.stderr,
        )
        return 1

    rtdetr_predict_rgb, slicer = build_predictor_and_slicer(
        predictor,
        args.conf,
        args.tile_size,
        args.tile_overlap,
    )

    # --- SCAN INPUT ---

    print(f"--> Scanning for videos in {source_dir}...")

    all_videos = []

    for root, dirs, files in os.walk(source_dir):

        dirs[:] = [
            directory
            for directory in dirs
            if not is_within(
                os.path.join(root, directory),
                output_root,
            )
        ]

        for filename in files:

            if Path(filename).suffix.lower() in VIDEO_EXTENSIONS:
                all_videos.append(
                    os.path.join(root, filename)
                )

    all_videos.sort()

    print(
        f"--> Found {len(all_videos)} videos. "
        f"Mode: {args.mode}, Sample: {args.sample_sec}s"
    )

    # --- OUTPUT ---

    os.makedirs(output_root, exist_ok=True)

    snapshot_dir = os.path.join(
        output_root,
        "snapshots",
    )

    os.makedirs(snapshot_dir, exist_ok=True)

    event_fields = [
        "video_file",
        "video_primary_class",
        "class_name",
        "start_time_sec",
        "end_time_sec",
        "duration_sec",
        "peak_confidence",
        "track_id",
        "snapshot_file",
    ]

    summary_fields = [
        "video_file",
        "primary_class",
        "total_unique_objects",
        "class_counts",
    ]

    csv_err = os.path.join(
        output_root,
        "failures.csv",
    )

    csv_file = None
    summary_file = None
    cumulative_counts = Counter()

    try:
        csv_file, writer, csv_out = open_compatible_csv(
            output_root,
            "events.csv",
            event_fields,
        )

        summary_file, summary_writer, csv_sum = open_compatible_csv(
            output_root,
            "video_summary.csv",
            summary_fields,
        )

        pbar = tqdm(
            all_videos,
            desc="Processing Videos",
            unit="vid",
        )
        for vid_path in pbar:

            video_rel = os.path.relpath(
                vid_path,
                source_dir,
            )

            target_vid_path = vid_path
            temp_recovery_dir = None

            try:
                if vid_path.endswith(".partial.mp4"):
                    temp_recovery_dir = tempfile.mkdtemp(prefix="bipod_recover_")
                    recovered = recover_partial_mp4(
                        vid_path,
                        all_videos,
                        temp_recovery_dir,
                    )
                    if recovered is None:
                        raise ValueError(
                            "Incomplete .partial.mp4 (actively recording or untrunc recovery failed)"
                        )
                    target_vid_path = recovered

                events, summary = process_video(
                    target_vid_path,
                    video_rel,
                    args,
                    snapshot_dir,
                    rtdetr_predict_rgb,
                    slicer,
                )

                for event in events:
                    writer.writerow(event)

                csv_file.flush()

                summary_writer.writerow({
                    "video_file": summary["video_file"],
                    "primary_class": summary["primary_class"],
                    "total_unique_objects": summary[
                        "total_unique_objects"
                    ],
                    "class_counts": json.dumps(
                        summary["class_counts"],
                        sort_keys=True,
                    ),
                })

                summary_file.flush()

                cumulative_counts.update(
                    summary["class_counts"]
                )

                running_total = sum(
                    cumulative_counts.values()
                )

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
                    f"\n[skip] {video_rel}: {exc}",
                    file=sys.stderr,
                )

                try:
                    log_failure(
                        csv_err,
                        video_rel,
                        str(exc),
                    )

                except Exception as log_exc:
                    print(
                        f"[error] Could not write failure log: "
                        f"{log_exc}",
                        file=sys.stderr,
                    )

            finally:
                if temp_recovery_dir and os.path.isdir(temp_recovery_dir):
                    shutil.rmtree(temp_recovery_dir, ignore_errors=True)


    finally:
        if csv_file is not None:
            csv_file.close()
        if summary_file is not None:
            summary_file.close()

    print(f"\nAll done! Events saved to: {csv_out}")
    print(f"Video summaries saved to: {csv_sum}")
    print(f"Snapshots saved to: {snapshot_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

