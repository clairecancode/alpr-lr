"""Prepare private UFPR-SR-Plates images for alpr_lr.py.

Run "python ufpr_prepare.py scan --help" and "python ufpr_prepare.py trials --help".
No images or annotations should be committed to a public repository.
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path, PurePosixPath
from statistics import median
from io import BytesIO

import numpy as np
from PIL import Image

MEASURES = ["image_id", "track_id", "plate_layout", "true_plate", "resolution",
            "width", "height", "brightness", "contrast", "blur_proxy", "ocr_read", "ocr_status"]
TRIALS = ["image_id", "true_plate", "ocr_read", "different_candidate", "lighting", "blur", "split"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def normalize(value):
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def measure(image):
    gray = image.convert("L")
    values = np.asarray(gray, dtype=np.float64)
    # Standardized size makes derivative scores less directly dependent on pixel count.
    # This is a sharpness proxy, not a direct physical measurement of optical blur.
    scaled = np.asarray(gray.resize((128, 64), Image.Resampling.BICUBIC), dtype=np.float64)
    lap = (scaled[:-2, 1:-1] + scaled[2:, 1:-1] + scaled[1:-1, :-2]
           + scaled[1:-1, 2:] - 4 * scaled[1:-1, 1:-1])
    return float(values.mean()), float(values.std()), float(lap.var())


def pilot_ocr(image):
    # General-purpose OCR pilot, not a production ALPR engine.
    gray = image.convert("L")
    w, h = gray.size
    gray = gray.resize((w * 4, h * 4), Image.Resampling.BICUBIC)
    buffer = BytesIO()
    gray.save(buffer, format="PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "7", "-c",
         "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"],
        input=buffer.getvalue(), capture_output=True, check=True, timeout=30,
    )
    return normalize(result.stdout.decode("utf-8"))


def scan(args):
    rows, seen = [], set()
    for annotation in sorted(args.root.rglob("*.json")):
        if not re.fullmatch(r"(hr|lr)-\d+", annotation.stem.lower()):
            continue
        meta = json.loads(annotation.read_text(encoding="utf-8-sig"))
        original = PurePosixPath(meta["imagePath"].replace("\\", "/"))
        image_id = str(original.with_suffix(""))
        if image_id in seen:
            raise ValueError(f"Duplicate image ID: {image_id}")
        seen.add(image_id)
        matches = [annotation.with_suffix(ext) for ext in (".png", ".webp", ".jpg", ".jpeg")
                   if annotation.with_suffix(ext).is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected one image next to {annotation}, found {len(matches)}")
        truth = normalize(meta["plate"])
        if not truth:
            raise ValueError(f"Empty plate annotation: {annotation}")
        with Image.open(matches[0]) as image:
            if image.size != (meta["imageWidth"], meta["imageHeight"]):
                raise ValueError(f"Image dimensions disagree with annotation: {matches[0]}")
            brightness, contrast, blur = measure(image)
            read = pilot_ocr(image) if args.tesseract else ""
            rows.append(dict(image_id=image_id, track_id=str(original.parent),
                             plate_layout=meta["plate_layout"], true_plate=truth,
                             resolution=annotation.stem.split("-")[0].lower(),
                             width=image.width, height=image.height,
                             brightness=brightness, contrast=contrast, blur_proxy=blur,
                             ocr_read=read, ocr_status="processed" if args.tesseract else "not_run"))
    if not rows:
        raise ValueError("No matching hr/lr JSON-image pairs found")
    write_csv(args.output, MEASURES, rows)
    print(json.dumps({"images": len(rows), "tracks": len({r["track_id"] for r in rows}),
                      "unique_plates": len({r["true_plate"] for r in rows}),
                      "pilot_tesseract_run": args.tesseract}))


def build_trials(args):
    rows = read_csv(args.measurements)
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image_id in measurements")
    manifest = {}
    for row in read_csv(args.splits):
        track, split = row["track_id"], row["split"].lower()
        if split not in {"train", "validation", "test"} or track in manifest:
            raise ValueError("Split manifest must assign each track exactly once to train, validation or test")
        manifest[track] = split
    # An empty OCR string means confirmed no-read, not unprocessed.
    # Requiring an explicit OCR result for every image prevents accidental training on
    # a measurements-only scan. Use --ocr-results measurements.csv for a Tesseract scan.
    reads = {}
    for row in read_csv(args.ocr_results):
        if row.get("ocr_status") not in (None, "processed"):
            raise ValueError("OCR result was not processed; supply actual OCR outputs")
        if row["image_id"] in reads:
            raise ValueError("Duplicate image_id in OCR results")
        reads[row["image_id"]] = normalize(row["ocr_read"])
    if set(reads) != {r["image_id"] for r in rows}:
        raise ValueError("OCR results must contain exactly one record for every measured image")
    truth_splits, track_truth, pools = {}, {}, defaultdict(set)
    for row in rows:
        track, truth = row["track_id"], row["true_plate"]
        if track not in manifest:
            raise ValueError(f"Missing track in split manifest: {track}")
        split = manifest[track]
        if truth_splits.setdefault(truth, split) != split:
            raise ValueError("The same plate occurs across splits")
        if track_truth.setdefault(track, truth) != truth:
            raise ValueError("Inconsistent ground truth within track")
        pools[(split, row["plate_layout"])].add(truth)
    train = [r for r in rows if manifest[r["track_id"]] == "train"]
    evaluation = [r for r in rows if manifest[r["track_id"]] == args.evaluation]
    if len({r["true_plate"] for r in train}) < 2 or len({r["true_plate"] for r in evaluation}) < 2:
        raise ValueError("Need at least two distinct plate identities in both train and evaluation")
    # Thresholds learned strictly from training images. For publication, choose and
    # freeze a quality definition on training/validation data before final testing.
    b_cut = median(float(r["brightness"]) for r in train)
    s_cut = median(float(r["blur_proxy"]) for r in train)
    ordered_pools = {key: sorted(values) for key, values in pools.items()}
    indices = {key: {p: i for i, p in enumerate(values)} for key, values in ordered_pools.items()}
    output = []
    for row in train + evaluation:
        split = manifest[row["track_id"]]
        truth = row["true_plate"]
        key = (split, row["plate_layout"])
        candidates = ordered_pools[key]
        if len(candidates) < 2:
            raise ValueError(f"Need at least two distinct plates in each split/layout: {key}")
        # Reproducible random-like alternative from same layout and split; independent
        # of OCR result. Select from other observed plate texts with equal probability
        # up to negligible hash-modulo bias. One alternative per track.
        digest = hashlib.sha256(f"{args.seed}:{row['track_id']}".encode()).digest()
        i = int.from_bytes(digest, "big") % (len(candidates) - 1)
        if i >= indices[key][truth]:
            i += 1
        output.append(dict(image_id=row["image_id"], true_plate=truth,
                           ocr_read=reads[row["image_id"]], different_candidate=candidates[i],
                           lighting="bright" if float(row["brightness"]) >= b_cut else "dim",
                           blur="sharp" if float(row["blur_proxy"]) >= s_cut else "blurry",
                           split="train" if split == "train" else "test"))
    write_csv(args.output, TRIALS, output)
    print(json.dumps({"training_images": len(train), "evaluation_images": len(evaluation),
                      "evaluation_partition": args.evaluation, "brightness_cutoff": b_cut,
                      "sharpness_proxy_cutoff": s_cut, "seed": args.seed}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("scan", help="Read paired annotations and images; measure image quality")
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tesseract", action="store_true", help="Optional experimental OCR, not validated ALPR")
    p.set_defaults(run=scan)
    p = sub.add_parser("trials", help="Convert measured images and explicit OCR results to LR training CSV")
    p.add_argument("measurements", type=Path)
    p.add_argument("splits", type=Path, help="CSV of track_id,split (train/validation/test)")
    p.add_argument("ocr_results", type=Path, help="CSV of image_id,ocr_read; empty read = confirmed OCR failure")
    p.add_argument("output", type=Path)
    p.add_argument("--evaluation", choices=("validation", "test"), default="validation")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(run=build_trials)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
