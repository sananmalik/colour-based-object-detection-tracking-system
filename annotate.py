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
    python annotate.py "my_photos/*.jpg"               # label several, one after another
    python annotate.py sample_images/desk.jpg --redo   # label a photo again

Photos that already have labels are skipped (unless --redo). A photo from
another folder is first copied into sample_images/, where the evaluation looks.

In the window: drag a box, press SPACE or ENTER to keep it, drag the next one,
and press ESC when all objects are boxed. Then type each object's colour (and
an optional name) in the terminal.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import shutil
import sys
from pathlib import Path

import cv2

from config import SAMPLE_DIR
from utils import setup_logging

LABEL_DIR = SAMPLE_DIR / "labels"

log = logging.getLogger(__name__)
COLOURS = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "brown", "white", "gray", "black"]


def label_path(image_path: str | Path) -> Path:
    """JSON file that holds the labels of this photo."""
    return LABEL_DIR / f"{Path(image_path).stem}.json"


def annotate(image_path: str | Path, max_window: int = 900) -> Path | None:
    """Open the photo, let the user draw boxes, ask for colours, save JSON."""
    img = cv2.imread(str(image_path))
    if img is None:
        log.error(f"Could not read {image_path}")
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
        log.warning("No boxes drawn - nothing saved.")
        return None
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    out = label_path(image_path)
    out.write_text(json.dumps({"image": Path(image_path).name, "objects": objects}, indent=2))
    log.info(f"Saved {len(objects)} objects to {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Draw boxes and colours on photos for the evaluation")
    ap.add_argument("images", nargs="+", help="photo(s) to label; patterns like my_photos/*.jpg are allowed")
    ap.add_argument("--redo", action="store_true", help="label photos again even if they already have labels")
    args = ap.parse_args()
    setup_logging()
    paths = []
    for pattern in args.images:  # the Windows shell does not expand *.jpg, so we do it here
        paths += sorted(glob.glob(pattern)) or [pattern]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        log.error("These files do not exist: %s", ", ".join(missing))
        sys.exit(1)
    for p in paths:
        p = Path(p)
        if p.resolve().parent != SAMPLE_DIR.resolve():  # the evaluation reads photos from sample_images/
            target = SAMPLE_DIR / p.name
            if not target.exists():
                shutil.copy(p, target)
                log.info(f"Copied {p.name} to sample_images/")
            p = target
        if label_path(p).exists() and not args.redo:
            log.info(f"{p.name}: already labelled, skipped (use --redo to label it again)")
            continue
        annotate(p)
