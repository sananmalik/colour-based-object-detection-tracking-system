"""
train_custom_yolo.py
--------------------
Improvement 4 - fine-tune YOLOv8n on our own task.

The COCO-trained YOLOv8n knows 80 everyday classes (person, car, ...) but has
never seen flat coloured circles, squares and triangles, so it scores badly on
our synthetic test scenes. That comparison is unfair to YOLO. Here we build a
small labelled dataset of the SAME kind of scenes (different random seeds from
the test set) and fine-tune YOLOv8n on it with transfer learning:

    1. generate N training + M validation scenes with evaluation.make_scene()
       (random lighting conditions and cluttered backgrounds are mixed in)
    2. write them in YOLO format: images/*.jpg + labels/*.txt
       (one line per object: class x_centre y_centre width height, all 0-1)
    3. start from the pre-trained yolov8n.pt weights and train for a few
       epochs on CPU (only the image size, epochs and batch are changed)
    4. copy the best weights to models/yolov8n_shapes.pt

Classes = the four shapes. The colour is still found by K-Means, exactly as
for the COCO model, so the two YOLO variants differ only in the detector.

Seeds: training uses 20000+, validation 30000+. The evaluation uses 100-1000,
so no test scene is ever seen during training.

Usage
    python train_custom_yolo.py                 # 400 train / 80 val, 25 epochs (~15-30 min on CPU)

Result in this project: validation mAP50 = 1.00 (80 images, 458 objects).
    python train_custom_yolo.py --epochs 5      # quicker, slightly less accurate
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

import evaluation as ev
from config import DEFAULT_MODEL, MODEL_DIR, PROJECT_ROOT
from utils import setup_logging

DATA_DIR = PROJECT_ROOT / "datasets" / "shapes"

log = logging.getLogger(__name__)
CUSTOM_WEIGHTS = MODEL_DIR / "yolov8n_shapes.pt"
CLASSES = list(ev.SHAPES)  # ["circle", "square", "rectangle", "triangle"]


def make_training_scene(seed: int) -> tuple[np.ndarray, list[dict]]:
    """One scene with a random condition applied (25 % have a cluttered background)."""
    rng = np.random.default_rng(seed)
    clutter = rng.random() < 0.25
    img, gt = ev.make_scene(seed, clutter=clutter)
    if not clutter:
        cond = list(ev.CONDITIONS)[int(rng.integers(len(ev.CONDITIONS)))]
        img = ev.CONDITIONS[cond](img, rng)
    return img, gt


def write_split(split: str, seeds: range) -> None:
    """Write images and YOLO-format label files for one split."""
    img_dir, lbl_dir = DATA_DIR / "images" / split, DATA_DIR / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        img, gt = make_training_scene(seed)
        h, w = img.shape[:2]
        cv2.imwrite(str(img_dir / f"{seed}.jpg"), img)
        lines = []
        for g in gt:
            x, y, bw, bh = g["bbox"]
            lines.append(f"{CLASSES.index(g['shape'])} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                         f"{bw / w:.6f} {bh / h:.6f}")
        (lbl_dir / f"{seed}.txt").write_text("\n".join(lines) + "\n")


def build_dataset(n_train: int = 400, n_val: int = 80) -> Path:
    """Create the dataset folder and its data.yaml; returns the yaml path."""
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    write_split("train", range(20000, 20000 + n_train))
    write_split("val", range(30000, 30000 + n_val))
    yaml = DATA_DIR / "data.yaml"
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    yaml.write_text(f"path: {DATA_DIR.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    return yaml


def train(epochs: int = 25, imgsz: int = 416, n_train: int = 400, n_val: int = 80) -> Path:
    """Fine-tune yolov8n.pt and copy the best weights to models/yolov8n_shapes.pt."""
    from ultralytics import YOLO

    yaml = build_dataset(n_train, n_val)
    log.info(f"Dataset written to {DATA_DIR} ({n_train} train, {n_val} val images)")
    model = YOLO(DEFAULT_MODEL)  # transfer learning: start from COCO weights
    model.train(data=str(yaml), epochs=epochs, imgsz=imgsz, batch=16, device="cpu", workers=2,
                project=str(PROJECT_ROOT / "runs"), name="shapes", exist_ok=True, plots=False,
                patience=10, seed=0, verbose=False)
    best = PROJECT_ROOT / "runs" / "shapes" / "weights" / "best.pt"
    MODEL_DIR.mkdir(exist_ok=True)
    shutil.copy(best, CUSTOM_WEIGHTS)
    from ultralytics.utils.torch_utils import strip_optimizer
    strip_optimizer(str(CUSTOM_WEIGHTS))  # drop training state: 31 MB -> 6.5 MB
    log.info(f"Saved fine-tuned weights to {CUSTOM_WEIGHTS}")
    return CUSTOM_WEIGHTS


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fine-tune YOLOv8n on synthetic coloured-shape scenes")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--train", type=int, default=400, help="number of training images")
    ap.add_argument("--val", type=int, default=80, help="number of validation images")
    args = ap.parse_args()
    setup_logging()
    train(args.epochs, args.imgsz, args.train, args.val)
