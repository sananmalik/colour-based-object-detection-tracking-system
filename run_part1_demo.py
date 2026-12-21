"""
run_part1_demo.py
-----------------
Runs every PART 1 operation on one image and saves labelled figures to
outputs/part1/. Use these figures directly in the report and slides.

Usage
    python run_part1_demo.py                       # uses sample_images/fruits.jpg
    python run_part1_demo.py --image my_photo.jpg  # your own image
    python run_part1_demo.py --webcam              # grab one webcam frame
    python run_part1_demo.py --show                # also open the figures
"""

from __future__ import annotations

import argparse
import logging

import matplotlib
import numpy as np

import colour_processing as cp
from config import OUTPUT_DIR
from utils import bgr_to_rgb, get_default_image, grab_webcam_frame, load_image, setup_logging

log = logging.getLogger(__name__)

OUT = OUTPUT_DIR / "part1"


def _save(fig: plt.Figure, name: str) -> None:
    """Save a figure into outputs/part1/."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    log.info(f"saved {path.relative_to(OUTPUT_DIR.parent)}")


def _imshow(ax: plt.Axes, img: np.ndarray, title: str, cmap: str | None = None) -> None:
    """Show a BGR or grayscale image on one subplot."""
    ax.imshow(bgr_to_rgb(img) if img.ndim == 3 else img, cmap=cmap or ("gray" if img.ndim == 2 else None))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


# ---------------------------------------------------------------------------
def fig_colour_spaces(img: np.ndarray) -> None:
    """Figure 1: every colour space, each channel shown separately."""
    spaces = cp.convert_colour_spaces(img)
    fig, axes = plt.subplots(5, 4, figsize=(13, 15))
    for row, (name, data) in enumerate(spaces.items()):
        # first column: the "whole" image of this space
        if name == "RGB":
            axes[row, 0].imshow(data["image"])
        elif name == "HSV":
            axes[row, 0].imshow(bgr_to_rgb(cp.hue_channel_visual(img)))
        elif name == "Gray":
            axes[row, 0].imshow(data["image"], cmap="gray")
        else:  # LAB / YCrCb arrays shown as if RGB -> "false colour" view
            axes[row, 0].imshow(data["image"])
        sub = " (pure hue view)" if name == "HSV" else (" (raw values as RGB)" if name in ("LAB", "YCrCb") else "")
        axes[row, 0].set_title(name + sub, fontsize=10, fontweight="bold")
        axes[row, 0].axis("off")
        for col, (ch_name, ch) in enumerate(data["channels"].items(), start=1):
            axes[row, col].imshow(ch, cmap="gray")
            axes[row, col].set_title(f"{name}: {ch_name}", fontsize=9)
            axes[row, col].axis("off")
        for col in range(len(data["channels"]) + 1, 4):
            axes[row, col].axis("off")
    fig.suptitle("Colour spaces and their individual channels", fontsize=14)
    fig.tight_layout()
    _save(fig, "01_colour_spaces.png")


def fig_histograms(img: np.ndarray) -> None:
    """Figure 2: per-channel histograms in RGB, HSV and LAB."""
    spaces = cp.convert_colour_spaces(img)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    cfg = [("RGB", ["red", "green", "blue"]), ("HSV", ["purple", "orange", "black"]),
           ("LAB", ["black", "magenta", "goldenrod"])]
    for ax, (name, colours) in zip(axes, cfg):
        hists = cp.compute_histograms(spaces[name]["image"])
        for h, col, ch in zip(hists, colours, spaces[name]["channels"]):
            ax.plot(h, color=col, label=ch, lw=1.2)
        ax.set_title(f"{name} histograms")
        ax.set_xlabel("Pixel value")
        ax.set_ylabel("Pixel count")
        ax.set_xlim(0, 255)
        ax.legend()
    fig.tight_layout()
    _save(fig, "02_histograms.png")


def fig_equalization(img: np.ndarray) -> tuple[float, float]:
    """Figure 3: equalizing RGB separately vs only the V channel of HSV."""
    dark = cp.adjust_brightness(img, 0.45)          # low-contrast, dark input
    eq_rgb = cp.equalize_rgb_separately(dark)
    eq_v = cp.equalize_hsv_v(dark)
    shift_rgb = cp.mean_hue_shift(dark, eq_rgb)
    shift_v = cp.mean_hue_shift(dark, eq_v)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    imgs = [(dark, "Input (dark, low contrast)"),
            (eq_rgb, f"Equalize R,G,B separately\nmean hue shift = {shift_rgb:.1f} deg  (colours distorted)"),
            (eq_v, f"Equalize V of HSV only\nmean hue shift = {shift_v:.1f} deg  (colours kept)")]
    for col, (im, title) in enumerate(imgs):
        _imshow(axes[0, col], im, title)
        hsv = cp.convert_colour_spaces(im)["HSV"]["image"]
        for h, c, lab in zip(cp.compute_histograms(im), ["blue", "green", "red"], ["B", "G", "R"]):
            axes[1, col].plot(h, color=c, lw=1, label=lab)
        axes[1, col].plot(cp.compute_histograms(hsv[:, :, 2])[0], color="black", lw=1.5, ls="--", label="V")
        axes[1, col].set_xlim(0, 255)
        axes[1, col].set_title("Histograms", fontsize=9)
        axes[1, col].legend(fontsize=8)
    fig.suptitle("Why equalizing RGB channels separately distorts colours", fontsize=13)
    fig.tight_layout()
    _save(fig, "03_equalization.png")
    return shift_rgb, shift_v


def fig_enhancement(img: np.ndarray) -> None:
    """Figure 4: gamma, contrast stretching, CLAHE on L, Gray-World WB."""
    dark = cp.adjust_brightness(img, 0.5)
    cast = cp.add_colour_cast(img)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    row1 = [(dark, "Dark input"), (cp.gamma_correction(dark, 2.2), "Gamma correction (gamma = 2.2)"),
            (cp.contrast_stretching(dark, 2, 98), "Contrast stretching (2-98 %)"),
            (cp.clahe_on_lab(dark, 3.0, 8), "CLAHE on L channel (clip = 3)")]
    row2 = [(img, "Original"), (cast, "Simulated warm colour cast"),
            (cp.gray_world_white_balance(cast), "Gray-World white balance"),
            (cp.gamma_correction(img, 0.6), "Gamma = 0.6 (darker)")]
    for ax, (im, t) in zip(axes[0], row1):
        _imshow(ax, im, t)
    for ax, (im, t) in zip(axes[1], row2):
        _imshow(ax, im, t)
    fig.suptitle("Colour enhancement", fontsize=13)
    fig.tight_layout()
    _save(fig, "04_enhancement.png")


def fig_filters(img: np.ndarray) -> None:
    """Figure 5: Gaussian / median / bilateral on two noise types (with PSNR)."""
    noisy_g = cp.add_gaussian_noise(img, 20)
    noisy_sp = cp.add_salt_pepper_noise(img, 0.04)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for row, (noisy, label) in enumerate([(noisy_g, "Gaussian noise"), (noisy_sp, "Salt & pepper noise")]):
        results = [(noisy, f"{label}"),
                   (cp.gaussian_filter(noisy, 5), "Gaussian 5x5"),
                   (cp.median_filter(noisy, 5), "Median 5x5"),
                   (cp.bilateral_filter(noisy, 9, 75, 75), "Bilateral d=9")]
        for ax, (im, t) in zip(axes[row], results):
            _imshow(ax, im, f"{t}\nPSNR = {cp.psnr(img, im):.2f} dB")
    fig.suptitle("Filtering: before / after (higher PSNR = closer to clean original)", fontsize=13)
    fig.tight_layout()
    _save(fig, "05_filters.png")


def fig_pseudocolour(img: np.ndarray) -> None:
    """Figure 6: grayscale -> heat maps."""
    gray = cp.convert_colour_spaces(img)["Gray"]["image"]
    maps = ["JET", "HOT", "INFERNO", "TURBO", "VIRIDIS", "OCEAN"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    _imshow(axes[0, 0], gray, "Grayscale input")
    _imshow(axes[1, 0], cp.pseudo_colour_scratch(gray), "Hand-made 'heat' LUT (NumPy)")
    for ax, m in zip(list(axes[0, 1:]) + list(axes[1, 1:]), maps):
        _imshow(ax, cp.pseudo_colour(gray, m), f"COLORMAP_{m}")
    fig.suptitle("Pseudo-colouring", fontsize=13)
    fig.tight_layout()
    _save(fig, "06_pseudocolour.png")


def fig_scratch_vs_opencv(img: np.ndarray) -> list[dict]:
    """Figure 7 + console table: NumPy-from-scratch vs OpenCV."""
    rows = cp.compare_scratch_vs_opencv(img, repeats=10)
    lines = ["{:<24}{:>13}{:>13}{:>10}{:>12}{:>14}".format(
        "Operation", "NumPy (ms)", "OpenCV (ms)", "Speedup", "Mean diff", "% within +-1")]
    for r in rows:
        lines.append("{:<24}{:>13.2f}{:>13.2f}{:>9.1f}x{:>12.3f}{:>13.2f}%".format(
            r["operation"], r["time_scratch_ms"], r["time_opencv_ms"], r["speedup"],
            r["mean_abs_diff"], r["pct_pixels_within_1"]))
    log.info("NumPy (from scratch) vs OpenCV:\n" + "\n".join(lines))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    names = [r["operation"] for r in rows]
    x = np.arange(len(rows))
    axes[0].bar(x - 0.2, [r["time_scratch_ms"] for r in rows], 0.4, label="NumPy (from scratch)", color="#d95f02")
    axes[0].bar(x + 0.2, [r["time_opencv_ms"] for r in rows], 0.4, label="OpenCV", color="#1b9e77")
    axes[0].set_xticks(x, names, fontsize=8)
    axes[0].set_ylabel("Time per call (ms)")
    axes[0].set_title("Speed comparison (lower is better)")
    axes[0].legend()
    eq = rows[2]
    _imshow(axes[1], eq["scratch_output"], "Hist. equalization - our NumPy code")
    _imshow(axes[2], eq["opencv_output"], f"cv2.equalizeHist  (mean diff {eq['mean_abs_diff']:.3f})")
    fig.tight_layout()
    _save(fig, "07_scratch_vs_opencv.png")
    return rows


# ---------------------------------------------------------------------------
def main() -> None:
    """Run every Part 1 demonstration and save the figures."""
    setup_logging()
    global plt
    parser = argparse.ArgumentParser(description="Part 1 - colour image processing demo")
    parser.add_argument("--image", help="path to an input image")
    parser.add_argument("--webcam", action="store_true", help="capture one frame from the webcam")
    parser.add_argument("--show", action="store_true", help="display figures in windows")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")  # no windows needed -> works on any machine
    import matplotlib.pyplot as plt  # noqa: E402  (imported after choosing backend)

    if args.webcam:
        img = grab_webcam_frame()
        if img is None:
            log.error("No webcam found. Run without --webcam to use the sample image.")
            raise SystemExit(1)
    elif args.image:
        try:
            img = load_image(args.image)
        except FileNotFoundError as e:
            log.error("%s", e)
            raise SystemExit(1)
    else:
        img = get_default_image()
    log.info(f"Input image: {img.shape[1]}x{img.shape[0]} pixels")

    fig_colour_spaces(img)
    fig_histograms(img)
    s_rgb, s_v = fig_equalization(img)
    log.info(f"hue shift: RGB-separate = {s_rgb:.2f} deg, HSV-V only = {s_v:.2f} deg")
    fig_enhancement(img)
    fig_filters(img)
    fig_pseudocolour(img)
    fig_scratch_vs_opencv(img)
    log.info(f"All figures written to {OUT}")
    if args.show:
        plt.show()


plt = None  # set in main() after the backend is chosen

if __name__ == "__main__":
    main()
