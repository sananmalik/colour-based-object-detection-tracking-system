"""
run_part2_demo.py
-----------------
Generates every PART 2 figure in outputs/part2/:
  08 classical pipeline step by step     09 morphology operations
  10 classical detection results         11 tracking with motion trails (+ .mp4)
  12 YOLO + dominant colour (K-Means)     12b K-Means colour palette per box
  13 colour filter ("only blue")          (+ K-Means NumPy vs OpenCV timing in the console)

Usage
    python run_part2_demo.py              # everything
    python run_part2_demo.py --no-yolo    # classical part only (no PyTorch needed)
"""

from __future__ import annotations

import argparse
import logging
import shutil

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import classical_detection as cd  # noqa: E402
from colour_processing import add_salt_pepper_noise  # noqa: E402
from config import OUTPUT_DIR, SAMPLE_DIR  # noqa: E402
from utils import (bgr_to_rgb, get_default_image, load_image, make_test_image, make_test_video,  # noqa: E402
                   setup_logging, time_function)

OUT = OUTPUT_DIR / "part2"

log = logging.getLogger(__name__)


def _save(fig: plt.Figure, name: str) -> None:
    """Save a figure into outputs/part2/ and close it."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info(f"saved outputs/part2/{name}")


def _show(ax: plt.Axes, img: np.ndarray, title: str) -> None:
    """Show a BGR or grayscale image on one subplot."""
    ax.imshow(bgr_to_rgb(img) if img.ndim == 3 else img, cmap=None if img.ndim == 3 else "gray")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


# ---------------------------------------------------------------------------
# Classical
# ---------------------------------------------------------------------------
def fig_pipeline() -> None:
    """Figure: each step of the classical HSV pipeline."""
    img = add_salt_pepper_noise(make_test_image(), 0.02)  # noise -> morphology has work to do
    hsv = cd.preprocess(img, blur_ksize=1)               # no blur so the noise is visible
    raw = cd.colour_mask(hsv, "red")
    opened = cd.morph(raw, "opening", 5)
    closed = cd.morph(opened, "closing", 5, 2)
    objs = cd.find_objects(closed, 500)
    contour_img = img.copy()
    for o in objs:
        cv2.drawContours(contour_img, [o["contour"]], -1, (0, 255, 0), 2)
        cv2.circle(contour_img, o["centroid"], 5, (0, 0, 0), -1)
    dets, _ = cd.detect_colours(img)
    steps = [(img, "1. Input (with salt & pepper noise)"), (hsv[:, :, 0], "2. Hue channel"),
             (raw, "3. inRange mask for RED (2 hue ranges)"), (opened, "4. Opening -> specks removed"),
             (closed, "5. Closing -> holes filled"),
             (contour_img, f"6. Contours + centroids ({len(objs)} red objects)"),
             (cd.draw_detections(img, dets), "7. All colours: labels + counts")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    for ax, (im, t) in zip(axes.ravel(), steps):
        _show(ax, im, t)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Classical colour-detection pipeline", fontsize=13)
    fig.tight_layout()
    _save(fig, "08_classical_pipeline.png")


def fig_morphology() -> None:
    """Figure: effect of opening and closing on a noisy mask."""
    hsv = cd.preprocess(add_salt_pepper_noise(make_test_image(), 0.03), 1)
    raw = cd.colour_mask(hsv, "blue")
    # Punch some holes in the mask to show what closing does
    rng = np.random.default_rng(3)
    holes = rng.random(raw.shape) < 0.03
    raw[holes] = 0
    ops = [("Raw mask (noise + holes)", raw)] + [
        (f"{op.capitalize()} (5x5)", cd.morph(raw, op, 5)) for op in
        ["erosion", "dilation", "opening", "closing", "gradient"]]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (t, m) in zip(axes.ravel(), ops):
        _show(ax, m, f"{t}\nwhite pixels: {int((m > 0).sum())}")
    fig.suptitle("Morphological operations on the BLUE mask", fontsize=13)
    fig.tight_layout()
    _save(fig, "09_morphology.png")


def fig_classical_results() -> None:
    """Figure: classical detection results on the sample images."""
    synth = make_test_image()
    fruits = get_default_image()
    d1, m1 = cd.detect_colours(synth)
    d2, m2 = cd.detect_colours(fruits, min_area=1500)
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    _show(axes[0, 0], cd.draw_detections(synth, d1), f"Synthetic: {len(d1)} objects")
    for ax, c in zip(axes[0, 1:], ["red", "green", "blue"]):
        _show(ax, m1[c], f"{c} mask")
    _show(axes[1, 0], cd.draw_detections(fruits, d2), f"Real photo: {len(d2)} regions")
    for ax, c in zip(axes[1, 1:], ["orange", "yellow", "green"]):
        _show(ax, m2[c], f"{c} mask")
    fig.suptitle("Classical HSV detection: colour labels, shapes and counts", fontsize=13)
    fig.tight_layout()
    _save(fig, "10_classical_detection.png")
    log.info(f"synthetic counts: {cd.count_by_colour(d1)}")


def fig_tracking() -> None:
    """Figure: centroid tracking trails on the test video."""
    video = make_test_video()
    cap = cv2.VideoCapture(str(video))
    tracker = cd.CentroidTracker(trail_length=60)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "tracking_result.mp4"
    writer, snapshots = None, []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out, _ = cd.process_frame(frame, tracker)
        if writer is None:
            h, w = out.shape[:2]
            fps_out = cap.get(cv2.CAP_PROP_FPS) or 25  # keep the source speed
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
        writer.write(out)
        if i in (30, 90, 149):
            snapshots.append((out, f"Frame {i}"))
        i += 1
    cap.release()
    writer.release()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (im, t) in zip(axes, snapshots):
        _show(ax, im, t)
    fig.suptitle(f"Centroid tracking with motion trails ({tracker.next_id} IDs over {i} frames)", fontsize=13)
    fig.tight_layout()
    _save(fig, "11_tracking.png")
    log.info(f"tracking video: outputs/part2/{out_path.name}")


# ---------------------------------------------------------------------------
# YOLO
# ---------------------------------------------------------------------------
def copy_yolo_samples() -> None:
    """Copy Ultralytics' bundled test images (bus.jpg, zidane.jpg) to sample_images/."""
    from ultralytics.utils import ASSETS
    for name in ("bus.jpg", "zidane.jpg"):
        dst = SAMPLE_DIR / name
        if not dst.exists() and (ASSETS / name).exists():
            shutil.copy(ASSETS / name, dst)


def fig_yolo() -> None:
    """Figure: YOLOv8 detections with dominant colours."""
    import yolo_detection as yd
    copy_yolo_samples()
    det = yd.YOLODetector(conf=0.35)
    images = [load_image(SAMPLE_DIR / "bus.jpg", 800), get_default_image(), make_test_image()]
    titles = ["bus.jpg", "fruits.jpg", "synthetic shapes"]
    all_dets = []
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, img, t in zip(axes, images, titles):
        dets, ms = time_function(det.detect, img, repeats=2)
        all_dets.append((img, dets))
        _show(ax, yd.draw_yolo(img, dets), f"{t}: {len(dets)} objects, {ms:.0f} ms/frame on CPU")
        log.info(f"{t}: " + ", ".join(d["label"] for d in dets))
    fig.suptitle("YOLOv8n (COCO) + dominant colour by K-Means", fontsize=13)
    fig.tight_layout()
    _save(fig, "12_yolo_colour.png")

    # palettes: K-Means clusters for each detection of the first image
    img, dets = all_dets[0]
    n = len(dets)
    if n:
        fig, axes = plt.subplots(n, 2, figsize=(8, 1.6 * n), gridspec_kw={"width_ratios": [1, 3]})
        axes = np.atleast_2d(axes)
        for row, d in enumerate(dets):
            x1, y1, x2, y2 = d["bbox"]
            _show(axes[row, 0], img[y1:y2, x1:x2], d["label"])
            left = 0
            for p in d["palette"]:
                axes[row, 1].barh(0, p["share"], left=left, color=np.array(p["bgr"][::-1]) / 255,
                                  edgecolor="black")
                axes[row, 1].text(left + p["share"] / 2, 0, f"{p['name']}\n{p['share']:.0%}",
                                  ha="center", va="center", fontsize=8,
                                  color="white" if sum(p["bgr"]) < 380 else "black")
                left += p["share"]
            axes[row, 1].set_xlim(0, 1)
            axes[row, 1].axis("off")
        fig.suptitle("K-Means (k=3) colour clusters inside each box", fontsize=12)
        fig.tight_layout()
        _save(fig, "12b_kmeans_palettes.png")

    # Colour filter
    img, dets = all_dets[0]
    blue_only = yd.filter_detections(dets, colours=["blue"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    _show(axes[0], yd.draw_yolo(img, dets), f"All detections ({len(dets)})")
    _show(axes[1], yd.draw_yolo(img, blue_only), f"Filter: only BLUE objects ({len(blue_only)})")
    fig.tight_layout()
    _save(fig, "13_colour_filter.png")

    # K-Means NumPy vs OpenCV
    px = cv2.resize(img, (40, 40)).reshape(-1, 3).astype(np.float32)
    _, t_np = time_function(yd.kmeans_numpy, px, 3, repeats=20)
    _, t_cv = time_function(yd.kmeans_opencv, px, 3, repeats=20)
    log.info(f"K-Means on 1600 px: NumPy {t_np:.2f} ms, OpenCV {t_cv:.2f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-yolo", action="store_true", help="skip the YOLO figures")
    args = ap.parse_args()
    setup_logging()
    log.info("Classical detection:")
    fig_pipeline()
    fig_morphology()
    fig_classical_results()
    fig_tracking()
    if not args.no_yolo:
        log.info("YOLO detection:")
        fig_yolo()
    log.info(f"Done. Figures in {OUT}")
