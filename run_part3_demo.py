"""
run_part3_demo.py
-----------------
Runs all PART 3 experiments from evaluation.py and writes to outputs/part3/:
  CSV files       accuracy.csv, real_robustness.csv, fps.csv, brightness_sweep.csv
  results_table.md   all tables in markdown (paste into the report)
  Figures         15 condition examples      16 HSV vs RGB under brightness change
                  17 F1 by condition          18 FPS chart
                  19 detection count chart    20 robustness on real photos

Usage
    python run_part3_demo.py           # full run (~1-3 min on a laptop CPU)
    python run_part3_demo.py --quick   # fewer images/frames
    python run_part3_demo.py --no-yolo # classical methods only
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import evaluation as ev  # noqa: E402
from utils import bgr_to_rgb  # noqa: E402

OUT = ev.OUT

# ---- Chart style: one fixed colour per method on every chart ---------------
METHOD_COLOURS = {
    "RGB threshold": "#257de0",       # slot 1 blue
    "HSV threshold": "#f47230",       # slot 2 orange
    "HSV + enhancement": "#00b894",   # slot 3 aqua
    "YOLOv8n + K-Means": "#f2a600",   # slot 4 yellow
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "font.size": 9,
})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved outputs/part3/{name}")


def grouped_bars(ax, df, x_col, y_col, methods, ylabel, ylim=None):
    """Grouped bar chart with a thin white gap between neighbouring bars."""
    cats = list(dict.fromkeys(df[x_col]))
    x = np.arange(len(cats))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        vals = [df[(df[x_col] == c) & (df["method"] == m)][y_col].mean() for c in cats]
        xs = x + (i - (len(methods) - 1) / 2) * width
        ax.bar(xs, vals, width, label=m, color=METHOD_COLOURS[m], edgecolor="white", linewidth=1.5)
        for xi, v in zip(xs, vals):  # a zero bar is invisible, so print an explicit 0 / n/a
            if np.isnan(v) or v < 0.005:
                ax.text(xi, 0, "n/a" if np.isnan(v) else "0", ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(x, [c.replace(" ", "\n", 1) for c in cats])
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, 1.13))
    return x, width


# ---------------------------------------------------------------------------
def fig_conditions():
    ex = ev.make_condition_examples()
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.2))
    for ax, (cond, _, drawn) in zip(axes.ravel(), ex):
        ax.imshow(bgr_to_rgb(drawn))
        ax.set_title(cond, fontsize=11)
        ax.axis("off")
    axes.ravel()[-1].axis("off")
    fig.suptitle("Test conditions (with HSV detections drawn)", fontsize=13)
    fig.tight_layout()
    _save(fig, "15_condition_examples.png")


def fig_brightness(sweep, colour):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    b = sweep["brightness"]

    def end_label(ax, y, text, col):
        ax.annotate(text, (b.iloc[-1], y.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
        ax.plot(b, y, color=col, lw=2)

    ax = axes[0]
    end_label(ax, sweep["R"], "R", "#ec4647")
    if np.allclose(sweep["G"], sweep["B"], atol=1):   # a pure red object has G == B
        end_label(ax, sweep["G"], "G = B", "#6a4ce2")
    else:
        end_label(ax, sweep["G"], "G", "#008a17")
        end_label(ax, sweep["B"], "B", "#257de0")
    ax.set_title(f"RGB values of a {colour} object: ALL change")
    ax.set_ylabel("Mean channel value (0-255)")

    ax = axes[1]
    for ch, col in [("H", "#257de0"), ("S", "#f47230"), ("V", "#00b894")]:
        y = sweep[ch] * (2 if ch == "H" else 1)
        end_label(ax, y, "H (deg)" if ch == "H" else ch, col)
    ax.set_title("HSV values: only V changes, H stays fixed")
    ax.set_ylabel("Mean channel value")

    ax = axes[2]
    for m, colname in [("RGB threshold", "rgb_detected_%"), ("HSV threshold", "hsv_detected_%")]:
        ax.plot(b, sweep[colname], color=METHOD_COLOURS[m], lw=2, marker="o", ms=4, label=m)
    ax.set_title("% of object pixels inside the threshold")
    ax.set_ylabel("Object pixels detected (%)")
    ax.set_ylim(-5, 105)
    ax.legend(loc="lower right")
    for ax in axes:
        ax.set_xlabel("Brightness factor (1.0 = original)")
        ax.axvline(1.0, color="#999999", lw=1, ls=":")
    fig.tight_layout()
    _save(fig, "16_hsv_vs_rgb_brightness.png")


def fig_f1(acc, methods):
    fig, ax = plt.subplots(figsize=(14, 4.8))
    grouped_bars(ax, acc, "condition", "f1", methods, "F1 score (IoU >= 0.5 and correct colour)", (0, 1.05))
    ax.set_title("Detection accuracy by condition (synthetic scenes with ground truth)", pad=32)
    fig.tight_layout()
    _save(fig, "17_f1_by_condition.png")


def fig_fps(fps):
    fps = fps.sort_values("fps")
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(fps) + 1.2))
    cols = [METHOD_COLOURS["YOLOv8n + K-Means"] if m.startswith("YOLO") else METHOD_COLOURS["HSV threshold"]
            for m in fps["method"]]
    ax.barh(fps["method"], fps["fps"], color=cols, edgecolor="white", linewidth=1.5, height=0.6)
    for i, (f, ms) in enumerate(zip(fps["fps"], fps["ms_per_frame"])):
        ax.text(f, i, f"  {f:.0f} FPS  ({ms:.1f} ms)", va="center", color=TEXT, fontsize=9)
    ax.set_xlabel("Frames per second on CPU, 640x480 (higher is better)")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.axvline(25, color="#999999", lw=1, ls=":")
    ax.text(25, len(fps) - 0.45, " 25 FPS = real-time video", color=TEXT2, fontsize=8)
    ax.set_xlim(0, fps["fps"].max() * 1.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=METHOD_COLOURS["HSV threshold"], label="Classical (HSV)"),
                       Patch(color=METHOD_COLOURS["YOLOv8n + K-Means"], label="YOLOv8n")],
              loc="lower right")
    ax.set_title("Speed comparison")
    fig.tight_layout()
    _save(fig, "18_fps_chart.png")


def fig_counts(acc, methods):
    fig, ax = plt.subplots(figsize=(14, 4.8))
    x, w = grouped_bars(ax, acc, "condition", "detections_per_image", methods, "Detections per image")
    gt = acc.groupby("condition", sort=False)["gt_per_image"].first().values
    half = 0.8 / 2
    for i, g in enumerate(gt):
        ax.plot([x[i] - half, x[i] + half], [g, g], color=TEXT, lw=2)
    ax.annotate("true number of objects", (x[0] + half, gt[0]), xytext=(4, 6), textcoords="offset points",
                color=TEXT, fontsize=8)
    ax.set_title("Detection count vs ground truth (above the black line = false positives)", pad=32)
    fig.tight_layout()
    _save(fig, "19_detection_count.png")


def fig_real(real):
    methods = [m for m in METHOD_COLOURS if m in set(real["method"])]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.6))
    grouped_bars(axes[0], real, "condition", "kept_%", methods, "Objects still detected (%)", (0, 105))
    axes[0].set_title("Real photos: objects kept vs. the normal-light result", pad=32)
    grouped_bars(axes[1], real, "condition", "same_colour_%", methods, "Same colour label (%)", (0, 105))
    axes[1].set_title("Real photos: colour label unchanged", pad=32)
    fig.tight_layout()
    _save(fig, "20_real_photo_robustness.png")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer test images / frames")
    ap.add_argument("--no-yolo", action="store_true", help="skip YOLO (no PyTorch needed)")
    args = ap.parse_args()
    n_img, n_frames = (10, 30) if args.quick else (40, 100)
    methods = {k: v for k, v in ev.METHODS.items() if not (args.no_yolo and "YOLO" in k)}
    OUT.mkdir(parents=True, exist_ok=True)

    print("1) Accuracy on synthetic scenes ...")
    acc = ev.run_accuracy(n_images=n_img, methods=methods)
    acc.to_csv(OUT / "accuracy.csv", index=False)

    print("2) Brightness sweep (HSV vs RGB) ...")
    sweep, colour = ev.run_brightness_sweep()
    sweep.to_csv(OUT / "brightness_sweep.csv", index=False)

    print("3) Speed ...")
    fps = ev.run_fps(n_frames, include_yolo=not args.no_yolo)
    fps.to_csv(OUT / "fps.csv", index=False)

    real = None
    if not args.no_yolo:
        print("4) Robustness on real photos ...")
        real = ev.run_real_robustness()
        real.to_csv(OUT / "real_robustness.csv", index=False)

    print("Figures:")
    fig_conditions()
    fig_brightness(sweep, colour)
    fig_f1(acc, list(methods))
    fig_fps(fps)
    fig_counts(acc, list(methods))
    if real is not None:
        fig_real(real)

    # ---- markdown tables ------------------------------------------------------
    f1 = acc.pivot(index="condition", columns="method", values="f1").reindex(acc["condition"].unique())
    f1 = f1[list(methods)].reset_index()
    detail = acc[["condition", "method", "precision", "recall", "f1", "fp", "fn", "shape_accuracy"]]
    md = ["# Part 3 results (generated by run_part3_demo.py)\n",
          f"Synthetic test set: {n_img} scenes per condition, "
          f"{acc['gt_per_image'].iloc[0] * n_img:.0f} objects in the normal set.\n",
          "## Table 1: F1 score by condition\n", ev.df_to_markdown(f1),
          "\n## Table 2: Speed (CPU, 640x480)\n", ev.df_to_markdown(fps, "{:.1f}"),
          "\n## Table 3: Full accuracy details\n", ev.df_to_markdown(detail)]
    if real is not None:
        md += ["\n## Table 4: Robustness on real photos (bus.jpg, zidane.jpg, fruits.jpg)\n",
               ev.df_to_markdown(real[["condition", "method", "reference_objects", "kept_%", "same_colour_%"]],
                                 "{:.0f}")]
    (OUT / "results_table.md").write_text("\n".join(md) + "\n")
    print("  saved outputs/part3/results_table.md\n")
    print(f1.round(2).to_string(index=False))
    print()
    print(fps.round(1).to_string(index=False))
    if real is not None:
        print()
        print(real[["condition", "method", "kept_%", "same_colour_%"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
