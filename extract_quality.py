"""Calculate quality features from original-resolution license plate crops."""
import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image


def measure(path):
    """Use grayscale uint8 intensity and a discrete four-neighbor Laplacian."""
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=float)
    if min(gray.shape) < 3:
        raise ValueError(f"Crop too small: {path}")
    center = gray[1:-1, 1:-1]
    laplacian = (gray[:-2, 1:-1] + gray[2:, 1:-1] +
                 gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * center)
    return [float(laplacian.var()), float(gray.mean()), gray.shape[1], float(gray.std())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with image_id,crop_path,true_plate,ocr_read,split")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fields = ["image_id", "true_plate", "ocr_read", "split"]
    with args.manifest.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(fields + ["crop_path"]) <= set(reader.fieldnames or []):
            parser.error("Missing required manifest columns.")
        rows = [[row[key] for key in fields] +
                measure(args.manifest.parent / row["crop_path"]) for row in reader]
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields + ["sharpness", "brightness", "resolution", "contrast"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
