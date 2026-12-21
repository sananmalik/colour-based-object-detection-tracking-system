"""
annotate.py
-----------
Improvement 12 - label your own photos for the real-image evaluation.

For each photo you draw a box around every coloured object and type its
colour. The labels are saved as JSON next to the sample images:

    sample_images/labels/<photo name>.json
    {"image": "desk.jpg", "objects": [{"name": "mug", "colour": "red", "bbox": [x, y, w, h]}, ...]}

Boxes are stored in the photo's ORIGINAL pixel coordinates. The evaluation
(evaluation.run_real_labelled, run by run_part3_demo.py) then compares every
method against these labels with precision, recall and F1.

Usage (needs a screen, like the HSV tuner):
    python annotate.py sample_images/desk.jpg          # label one photo
    python annotate.py sample_images/*.jpg             # label several, one after another

In the window: drag a box, press SPACE or ENTER to keep it, drag the next one,
and press ESC when all objects are boxed. Then type each object's colour (and
an optional name) in the terminal. Copy the photo into sample_images/ first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from utils import SAMPLE_DIR

LABEL_DIR = SAMPLE_DIR / "labels"
COLOURS = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "brown", "white", "gray", "black"]


def label_path(image_path: str | Path) -> Path:
    """JSON file that holds the labels of this photo."""
    return LABEL_DIR / f"{Path(image_path).stem}.json"


def annotate(image_path: str | Path, max_window: int = 900) -> Path | None:
    """Open the photo, let the user draw boxes, ask for colours, save JSON."""
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Could not read {image_path}")
        return None
    scale = min(1.0, max_window / max(img.shape[:2]))
    view = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
    title = f"{Path(image_path).name}: drag a box, SPACE to keep, ESC when done"
    boxes = cv2.selectROIs(title, view, showCrosshair=False)
    cv2.destroyAllWindows()
    objects = []
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        colour = ""
        while colour not in COLOURS:
            colour = input(f"Object {i} colour ({', '.join(COLOURS)}): ").strip().lower()
        name = input(f"Object {i} name (optional): ").strip() or f"object {i}"
        objects.append({"name": name, "colour": colour,
                        "bbox": [int(round(v / scale)) for v in (x, y, w, h)]})
    if not objects:
        print("No boxes drawn - nothing saved.")
        return None
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    out = label_path(image_path)
    out.write_text(json.dumps({"image": Path(image_path).name, "objects": objects}, indent=2))
    print(f"Saved {len(objects)} objects to {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Draw boxes and colours on photos for the evaluation")
    ap.add_argument("images", nargs="+", help="photo(s) to label")
    args = ap.parse_args()
    if not all(Path(p).exists() for p in args.images):
        sys.exit("Some files do not exist.")
    for p in args.images:
        annotate(p)
