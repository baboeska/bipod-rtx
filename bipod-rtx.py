#!/usr/bin/env python3
"""
Batch-sort images into folders based on RF-DETR object detections.

Requires:
    pip install rfdetr inference-models[trt10] tqdm

Pass the TensorRT .trt engine to --model.
Example:
    python processor_rfdeter.py -i ~/Pictures -o ~/Pictures_Sorted \
        -m ~/rfdetr_trt_model/rfdetr-large_fp16.trt --conf 0.40 \
        --mode both --max-edge 4096
"""

import argparse
import csv
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import supervision as sv
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from rfdetr import RFDETRInference

# --- CONFIGURATION ---
MODEL_PATH = "./rfdetr_trt_model/rfdetr-large_fp16.trt"
DEFAULT_SOURCE = "~/Pictures"
DEFAULT_OUTPUT = "~/Pictures_Sorted"
DEFAULT_CONF = 0.40
DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_PIXELS = 100_000_000

# If multiple classes are detected, the first matching class here wins.
PRIORITY = [
    "person", "car", "bus", "truck",
    "motorcycle", "bicycle", "train", "boat",
]
PRIORITY_RANK = {name: idx for idx, name in enumerate(PRIORITY)}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        prog="dsbatch",
        description="Batch-sort images using RF-DETR with TensorRT.",
    )
    parser.add_argument(
        "--input", "-i", default=DEFAULT_SOURCE,
        help=f"source directory to scan (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--output", "-o", default=DEFAULT_OUTPUT,
        help=f"destination root for sorted folders (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--conf", "-c", type=float, default=DEFAULT_CONF,
        help=f"detection confidence threshold (default: {DEFAULT_CONF})",
    )
    parser.add_argument(
        "--model", "-m", default=MODEL_PATH,
        help=f"path to the RF-DETR model (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print routing decisions without copying files",
    )
    parser.add_argument(
        "--mode", choices=["resize", "tile", "both"], default="both",
        help="resize: single-pass; tile: tiled; "
             "both: downscale to --max-edge then tile (default)",
    )
    parser.add_argument(
        "--tile-size", type=int, default=704,
        help="tile dimensions in pixels (default: 704, matches RF-DETR Large)",
    )
    parser.add_argument(
        "--tile-overlap", type=int, default=100,
        help="tile overlap in pixels (default: 100)",
    )
    parser.add_argument(
        "--max-edge", type=int, default=4096,
        help="max long edge before tiling in 'tile' and 'both' modes (default: 4096)",
    )
    parser.add_argument(
        "--tile-threshold", type=int, default=1000,
        help="skip tiling below this long edge (default: 1000)",
    )
    return parser.parse_args()


def pick_primary(detected):
    """Choose the highest-priority detected class."""
    if not detected:
        return "empty_or_unknown"
    return min(
        detected,
        key=lambda name: (PRIORITY_RANK.get(name, len(PRIORITY_RANK)), name),
    )


def log_failure(log_path, stage, img_path, reason):
    p = Path(log_path)
    new = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        if new:
            w.writerow(["timestamp", "stage", "path", "reason"])
        w.writerow([
            datetime.now().isoformat(timespec="seconds"),
            stage,
            str(img_path),
            reason,
        ])


def is_within(path, parent):
    """True when path is parent itself or is below parent."""
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def make_destination(img_path, source_dir, target_folder):
    """Preserve subdirectories and disambiguate same-named files from different folders."""
    rel_path = os.path.relpath(img_path, source_dir)
    base_name = os.path.basename(img_path)
    relative_parent = os.path.dirname(rel_path)

    if relative_parent:
        dir_prefix = relative_parent.replace(os.sep, "__")
        stem, extension = os.path.splitext(base_name)
        new_filename = f"{stem}__{dir_prefix}{extension}"
    else:
        new_filename = base_name

    return os.path.join(target_folder, relative_parent, new_filename)


def resolve_unique_destination(dest_path):
    if not os.path.exists(dest_path):
        return dest_path
    stem, ext = os.path.splitext(dest_path)
    counter = 1
    while os.path.exists(f"{stem}_{counter}{ext}"):
        counter += 1
    return f"{stem}_{counter}{ext}"


Image.MAX_IMAGE_PIXELS = DEFAULT_MAX_PIXELS


def load_and_validate_image(path, max_bytes=DEFAULT_MAX_BYTES, max_pixels=DEFAULT_MAX_PIXELS):
    """Validate size/dimensions and decode once with OpenCV."""
    p = Path(path)
    try:
        if not p.is_file():
            return None, "not a regular file"
        size = p.stat().st_size
        if size == 0:
            return None, "empty file"
        if size > max_bytes:
            return None, f"file too large ({size / 1e6:.1f} MB)"

        with Image.open(p) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                return None, f"bad dimensions {w}x{h}"
            if w * h > max_pixels:
                return None, f"decompression bomb ({w}x{h})"

        img = cv2.imread(str(p))
        if img is None or img.size == 0:
            return None, "cv2.imread returned empty image"

        h, w = img.shape[:2]
        if w <= 0 or h <= 0 or w * h > max_pixels:
            return None, f"invalid decoded dimensions ({w}x{h})"

        return img, "ok"
    except Image.DecompressionBombError as e:
        return None, f"decompression bomb: {e}"
    except UnidentifiedImageError:
        return None, "not a recognisable image"
    except (OSError, ValueError, SyntaxError) as e:
        return None, f"unreadable: {e}"


def clamp_long_edge(img, max_edge):
    h, w = img.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return img, long_edge

    scale = max_edge / long_edge
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    resized = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
    return resized, max(resized.shape[:2])


def build_predictor_and_slicer(predictor, conf_thresh, tile_size, tile_overlap):
    def predict_rgb(arr):
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        return predictor.predict(
            rgb,
            threshold=conf_thresh,
            include_source_image=False,
        )

    slicer = sv.InferenceSlicer(
        callback=predict_rgb,
        slice_wh=(tile_size, tile_size),
        overlap_wh=(tile_overlap, tile_overlap),
        overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
    )
    return predict_rgb, slicer


def detect_from_image(img, conf_thresh, args, predict_rgb, slicer):
    prepared_img = img
    if args.mode in {"tile", "both"}:
        prepared_img, long_edge = clamp_long_edge(img, args.max_edge)
    else:
        long_edge = max(img.shape[:2])

    use_tiles = args.mode in {"tile", "both"} and long_edge >= args.tile_threshold
    result = slicer(prepared_img) if use_tiles else predict_rgb(prepared_img)

    detected = set()
    if result is not None and result.data is not None and "class_name" in result.data:
        for name, conf in zip(result.data["class_name"], result.confidence):
            if float(conf) >= conf_thresh:
                detected.add(str(name))
    return detected


def main():
    args = parse_args()
    if args.tile_size <= 0 or args.max_edge <= 0 or args.tile_threshold < 0:
        print("Error: tile-size and max-edge must be positive; tile-threshold must be >= 0.", file=sys.stderr)
        return 2
    if not 0 <= args.tile_overlap < args.tile_size:
        print("Error: tile-overlap must be >= 0 and smaller than tile-size.", file=sys.stderr)
        return 2

    source_dir = os.path.abspath(os.path.expandvars(os.path.expanduser(args.input)))
    output_root = os.path.abspath(os.path.expandvars(os.path.expanduser(args.output)))
    model_path = os.path.abspath(os.path.expandvars(os.path.expanduser(args.model)))

    if is_within(output_root, source_dir):
        print("Error: output directory cannot contain the input directory or be the same directory.", file=sys.stderr)
        return 2
    if not 0.0 <= args.conf <= 1.0:
        print("Error: --conf must be between 0.0 and 1.0.", file=sys.stderr)
        return 2
    if not os.path.isdir(source_dir):
        print(f"Error: source directory does not exist: {source_dir}", file=sys.stderr)
        return 1
    if not os.path.isfile(model_path):
        print(f"Error: TensorRT engine not found: {model_path}", file=sys.stderr)
        return 1

    print(f"--> Loading TensorRT engine: {model_path}")
    try:
        predictor = RFDETRInference(model_path)
    except Exception as exc:
        print(f"Error: could not load TensorRT engine: {exc}", file=sys.stderr)
        return 1

    predict_rgb, slicer = build_predictor_and_slicer(
        predictor=predictor,
        conf_thresh=args.conf,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
    )

    print(f"--> Scanning images in {source_dir}...")
    all_image_paths = []
    for root, dirs, files in os.walk(source_dir):
        dirs[:] = [
            directory for directory in dirs
            if not is_within(os.path.join(root, directory), output_root)
        ]
        for filename in files:
            if Path(filename).suffix.lower() in IMAGE_EXTENSIONS:
                all_image_paths.append(os.path.join(root, filename))

    all_image_paths.sort()
    print(f"--> Found {len(all_image_paths)} images to analyze and sort.")

    if not all_image_paths:
        return 0

    class_counts = Counter()
    last_update = time.time()
    if not args.dry_run:
        os.makedirs(output_root, exist_ok=True)
        os.makedirs(os.path.join(output_root, "empty_or_unknown"), exist_ok=True)
    log_path = os.path.join(output_root, "failures.csv")

    pbar = tqdm(all_image_paths, desc="Processing Images", unit="img")
    for img_path in pbar:
        filename = os.path.basename(img_path)

        img, why = load_and_validate_image(img_path)
        if img is None:
            print(f"\n[skip] {img_path}: {why}", file=sys.stderr)
            log_failure(log_path, "validate", img_path, why)
            continue

        try:
            detected_objects = detect_from_image(
                img=img,
                conf_thresh=args.conf,
                args=args,
                predict_rgb=predict_rgb,
                slicer=slicer,
            )
        except Exception as exc:
            print(f"\n[skip] {filename}: inference failed: {exc}", file=sys.stderr)
            log_failure(log_path, "inference", img_path, str(exc))
            continue

        if detected_objects:
            primary_class = pick_primary(detected_objects)
            target_folder = os.path.join(output_root, primary_class)
            class_counts[primary_class] += 1
        else:
            target_folder = os.path.join(output_root, "empty_or_unknown")
            class_counts["empty_or_unknown"] += 1

        dest_path = make_destination(img_path, source_dir, target_folder)

        if not args.dry_run:
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            dest_path = resolve_unique_destination(dest_path)
            try:
                shutil.copy2(img_path, dest_path)
            except Exception as exc:
                print(f"[copy-fail] {filename}: {exc}", file=sys.stderr)
                log_failure(log_path, "copy", img_path, str(exc))

        if time.time() - last_update > 0.5:
            top_classes = ", ".join(
                f"{name}:{count}" for name, count in class_counts.most_common(3)
            )
            pbar.set_postfix_str(top_classes)
            last_update = time.time()

    print("\n-- Class summary --")
    for name, count in class_counts.most_common():
        print(f"  {name:20s} {count}")

    print(f"\nAll done! Your files are in: {output_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
