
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

# If multiple classes are detected, the first matching class wins.
PRIORITY = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
    "train",
    "boat",
    # Livestock and animals
    "cow", "sheep", "horse", "bird", "dog", "cat",
]

PRIORITY_RANK = {name: idx for idx, name in enumerate(PRIORITY)}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp",
}


# --- CLI ---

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
        help="show routing decisions without copying or writing files",
    )

    parser.add_argument(
        "--mode",
        choices=["resize", "tile", "both"],
        default="both",
        help="resize: downscale and single-pass; "
             "tile: original resolution and tiled; "
             "both: downscale then tile (default)",
    )

    parser.add_argument(
        "--tile-size", type=int, default=704,
        help="tile dimensions in pixels (default: 704)",
    )

    parser.add_argument(
        "--tile-overlap", type=int, default=100,
        help="tile overlap in pixels (default: 100)",
    )

    parser.add_argument(
        "--max-edge", type=int, default=4096,
        help="maximum long edge for resize and both modes (default: 4096)",
    )

    parser.add_argument(
        "--tile-threshold", type=int, default=1000,
        help="skip tiling below this long edge (default: 1000)",
    )

    return parser.parse_args()


# --- CLASSIFICATION ---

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


# --- PATH HANDLING ---

def is_within(path, parent):
    """True when path is parent itself or is below parent."""
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def make_destination(img_path, source_dir, target_folder):
    """Preserve the source directory structure."""
    rel_path = os.path.relpath(img_path, source_dir)
    return os.path.join(target_folder, rel_path)


def resolve_unique_destination(dest_path):
    """Return a non-existing destination path."""
    if not os.path.exists(dest_path):
        return dest_path

    stem, ext = os.path.splitext(dest_path)
    counter = 1

    while os.path.exists(f"{stem}_{counter}{ext}"):
        counter += 1

    return f"{stem}_{counter}{ext}"


# --- FAILURE LOGGING ---

def log_failure(log_path, stage, img_path, reason):
    """Append a failure record to CSV."""
    p = Path(log_path)
    new = not p.exists() or p.stat().st_size == 0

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


def safe_log_failure(log_path, stage, img_path, reason):
    """Logging errors must not interrupt the processing batch."""
    try:
        log_failure(log_path, stage, img_path, reason)

    except Exception as exc:
        print(
            f"[log-error] Could not log {img_path}: {exc}",
            file=sys.stderr,
        )


# --- IMAGE VALIDATION ---

Image.MAX_IMAGE_PIXELS = DEFAULT_MAX_PIXELS


def load_and_validate_image(
    path,
    max_bytes=DEFAULT_MAX_BYTES,
    max_pixels=DEFAULT_MAX_PIXELS,
):
    """Validate size and dimensions, then decode with OpenCV."""

    p = Path(path)

    try:
        if not p.is_file():
            return None, "not a regular file"

        size = p.stat().st_size

        if size == 0:
            return None, "empty file"

        if size > max_bytes:
            return None, f"file too large ({size / 1e6:.1f} MB)"

        # Inspect image metadata before full decoding.
        with Image.open(p) as im:

            w, h = im.size

            if w <= 0 or h <= 0:
                return None, f"bad dimensions {w}x{h}"

            if w * h > max_pixels:
                return None, f"decompression bomb ({w}x{h})"

        # Decode using OpenCV.
        img = cv2.imread(str(p))

        if img is None or img.size == 0:
            return None, "cv2.imread returned empty image"

        h, w = img.shape[:2]

        if w <= 0 or h <= 0 or w * h > max_pixels:
            return None, f"invalid decoded dimensions ({w}x{h})"

        return img, "ok"

    except Image.DecompressionBombError as exc:
        return None, f"decompression bomb: {exc}"

    except UnidentifiedImageError:
        return None, "not a recognisable image"

    except (OSError, ValueError, SyntaxError) as exc:
        return None, f"unreadable: {exc}"


# --- IMAGE PREPARATION ---

def clamp_long_edge(img, max_edge):
    """Downscale an image when its longest edge exceeds max_edge."""
    h, w = img.shape[:2]
    long_edge = max(h, w)

    if long_edge <= max_edge:
        return img, long_edge

    scale = max_edge / long_edge

    new_size = (
        max(1, int(w * scale)),
        max(1, int(h * scale)),
    )

    resized = cv2.resize(
        img,
        new_size,
        interpolation=cv2.INTER_AREA,
    )

    return resized, max(resized.shape[:2])


# --- INFERENCE ---

def build_predictor_and_slicer(
    predictor,
    conf_thresh,
    tile_size,
    tile_overlap,
):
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


def detect_from_image(
    img,
    args,
    predict_rgb,
    slicer,
):
    """
    Prepare and analyse an image.

    resize:
        Downscale to max-edge and perform single inference.

    tile:
        Original resolution; tile when the threshold is reached.

    both:
        Downscale to max-edge, then tile when the threshold is reached.
    """

    prepared_img = img

    # resize and both modes perform preliminary downscaling.
    if args.mode in {"resize", "both"}:
        prepared_img, long_edge = clamp_long_edge(
            img,
            args.max_edge,
        )

    else:
        # tile mode retains original image resolution.
        long_edge = max(img.shape[:2])

    use_tiles = (
        args.mode in {"tile", "both"}
        and long_edge >= args.tile_threshold
    )

    if use_tiles:
        result = slicer(prepared_img)
    else:
        result = predict_rgb(prepared_img)

    detected = set()

    if (
        result is not None
        and result.data is not None
        and "class_name" in result.data
    ):

        for name, conf in zip(
            result.data["class_name"],
            result.confidence,
        ):

            if float(conf) >= args.conf:
                detected.add(str(name))

    return detected


# --- MAIN ---

def main():
    args = parse_args()

    # --- VALIDATION ---

    if args.tile_size <= 0:
        print(
            "Error: --tile-size must be positive.",
            file=sys.stderr,
        )
        return 2

    if args.max_edge <= 0:
        print(
            "Error: --max-edge must be positive.",
            file=sys.stderr,
        )
        return 2

    if args.tile_threshold < 0:
        print(
            "Error: --tile-threshold must be >= 0.",
            file=sys.stderr,
        )
        return 2

    if not 0 <= args.tile_overlap < args.tile_size:
        print(
            "Error: --tile-overlap must be >= 0 "
            "and smaller than --tile-size.",
            file=sys.stderr,
        )
        return 2

    if not 0.0 <= args.conf <= 1.0:
        print(
            "Error: --conf must be between 0.0 and 1.0.",
            file=sys.stderr,
        )
        return 2

    source_dir = os.path.abspath(
        os.path.expandvars(
            os.path.expanduser(args.input)
        )
    )

    output_root = os.path.abspath(
        os.path.expandvars(
            os.path.expanduser(args.output)
        )
    )

    model_path = os.path.abspath(
        os.path.expandvars(
            os.path.expanduser(args.model)
        )
    )

    if is_within(output_root, source_dir):
        print(
            "Error: output directory cannot contain "
            "the input directory or be the same directory.",
            file=sys.stderr,
        )
        return 2

    if not os.path.isdir(source_dir):
        print(
            f"Error: source directory does not exist: {source_dir}",
            file=sys.stderr,
        )
        return 1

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

    predict_rgb, slicer = build_predictor_and_slicer(
        predictor=predictor,
        conf_thresh=args.conf,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
    )

    # --- SCAN INPUT ---

    print(f"--> Scanning images in {source_dir}...")

    all_image_paths = []

    for root, dirs, files in os.walk(source_dir):

        # Prevent scanning output directories nested in the source.
        dirs[:] = [
            directory
            for directory in dirs
            if not is_within(
                os.path.join(root, directory),
                output_root,
            )
        ]

        for filename in files:

            if Path(filename).suffix.lower() in IMAGE_EXTENSIONS:
                all_image_paths.append(
                    os.path.join(root, filename)
                )

    all_image_paths.sort()

    print(
        f"--> Found {len(all_image_paths)} "
        f"images to analyze and sort."
    )

    if not all_image_paths:
        return 0

    # --- OUTPUT ---

    class_counts = Counter()
    last_update = time.time()

    if not args.dry_run:
        os.makedirs(output_root, exist_ok=True)

    log_path = os.path.join(
        output_root,
        "failures.csv",
    )

    # --- PROCESS ---

    pbar = tqdm(
        all_image_paths,
        desc="Processing Images",
        unit="img",
    )

    for img_path in pbar:

        # Validate image.
        img, why = load_and_validate_image(img_path)

        if img is None:

            print(
                f"\n[skip] {img_path}: {why}",
                file=sys.stderr,
            )

            if not args.dry_run:
                safe_log_failure(
                    log_path,
                    "validate",
                    img_path,
                    why,
                )

            continue

        # Detect objects.
        try:

            detected_objects = detect_from_image(
                img=img,
                args=args,
                predict_rgb=predict_rgb,
                slicer=slicer,
            )

        except Exception as exc:

            print(
                f"\n[skip] {img_path}: "
                f"inference failed: {exc}",
                file=sys.stderr,
            )

            if not args.dry_run:
                safe_log_failure(
                    log_path,
                    "inference",
                    img_path,
                    str(exc),
                )

            continue

        # Determine destination class.
        if detected_objects:

            primary_class = pick_primary(detected_objects)

        else:

            primary_class = "empty_or_unknown"

        target_folder = os.path.join(
            output_root,
            primary_class,
        )

        class_counts[primary_class] += 1

        dest_path = make_destination(
            img_path,
            source_dir,
            target_folder,
        )

        # --- DRY RUN ---

        if args.dry_run:

            print(
                f"[dry-run] {img_path} -> {dest_path}"
            )

            continue

        # --- COPY ---

        try:

            os.makedirs(
                os.path.dirname(dest_path),
                exist_ok=True,
            )

            # Avoid repeatedly creating numbered copies.
            if os.path.exists(dest_path):

                print(
                    f"[exists] Skipping existing destination: "
                    f"{dest_path}"
                )

                continue

            # Resolve collisions safely if necessary.
            dest_path = resolve_unique_destination(
                dest_path
            )

            shutil.copy2(
                img_path,
                dest_path,
            )

        except Exception as exc:

            print(
                f"\n[copy-fail] {img_path}: {exc}",
                file=sys.stderr,
            )

            safe_log_failure(
                log_path,
                "copy",
                img_path,
                str(exc),
            )

            continue

        # --- PROGRESS ---

        if time.time() - last_update > 0.5:

            top_classes = ", ".join(
                f"{name}:{count}"
                for name, count in class_counts.most_common(3)
            )

            pbar.set_postfix_str(top_classes)

            last_update = time.time()

    # --- SUMMARY ---

    print("\n-- Class summary --")

    for name, count in class_counts.most_common():
        print(f"  {name:20s} {count}")

    if args.dry_run:
        print("\nDry run complete. No files were copied.")
    else:
        print(f"\nAll done! Your files are in: {output_root}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
