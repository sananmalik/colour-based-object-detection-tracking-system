"""
run_part3_demo.py
-----------------
Runs all PART 3 experiments from evaluation.py and writes to outputs/part3/:
  CSV files       accuracy.csv (mean of 3 runs), accuracy_runs.csv, confusion.csv,
                  ablation.csv, naming.csv, tracking.csv, real_labelled.csv,
                  real_robustness.csv, fps.csv, brightness_sweep.csv
  results_table.md   all tables in markdown (paste into the report)
  Figures         15 condition examples      16 HSV vs RGB under brightness change
                  17 F1 by condition (+- std) 18 FPS chart
                  19 detection count chart    20 robustness on real photos
                  21 colour confusion matrices
                  22 ablation study           23 tracking (MOTA, ID switches)
                  24 colour naming HSV vs LAB
                  25 noise: filter before detection   26 time per pipeline stage
                  27 colour confusion on the hand-labelled real photos
  More CSV files  noise_filters.csv, line_counting.csv, stage_timing.csv, real_confusion.csv

Usage
    python run_part3_demo.py           # full run (~10-15 min on a laptop CPU)
    python run_part3_demo.py --quick   # fewer images/frames
    python run_part3_demo.py --no-yolo # classical methods only
"""

from __future__ import annotations

import argparse
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import evaluation as ev  # noqa: E402
from utils import bgr_to_rgb, setup_logging  # noqa: E402

OUT = ev.OUT

log = logging.getLogger(__name__)

# ---- Chart style: one fixed colour per method on every chart ---------------
METHOD_COLOURS = {                     # listed in palette order, so neighbouring bars stay distinguishable
    "RGB threshold": "#257de0",        # slot 1 blue
    "HSV threshold": "#f47230",        # slot 2 orange
    "HSV + enhancement": "#00b894",    # slot 3 aqua
    "HSV improved": "#f2a600",         # slot 4 yellow
    "YOLO11n + K-Means": "#ee7fac",    # slot 5 magenta
    "YOLO11n fine-tuned": "#008a17",   # slot 6 green
}
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#257de0", "#0b3c78"])
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "font.size": 9,
})


def _save(fig: plt.Figure, name: str) -> None:
    """Save a figure into outputs/part3/ and close it."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"saved outputs/part3/{name}")


def grouped_bars(ax: plt.Axes, df: pd.DataFrame, x_col: str, y_col: str, methods: list[str], ylabel: str,
                 ylim: tuple | None = None, err_col: str | None = None,
                 colours: dict | None = None, legend_cols: int = 6) -> tuple[np.ndarray, float]:
    """Grouped bar chart with a thin white gap between neighbouring bars (optional error bars)."""
    colours = colours or METHOD_COLOURS
    cats = list(dict.fromkeys(df[x_col]))
    x = np.arange(len(cats))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        sel = [(df[x_col] == c) & (df["method"] == m) for c in cats]
        vals = [df[s_][y_col].mean() for s_ in sel]
        errs = [df[s_][err_col].mean() for s_ in sel] if err_col else None
        xs = x + (i - (len(methods) - 1) / 2) * width
        ax.bar(xs, vals, width, label=m, color=colours[m], edgecolor="white", linewidth=1.5,
               yerr=errs, error_kw=dict(ecolor="#444444", elinewidth=1, capsize=2))
        for xi, v in zip(xs, vals):  # a zero bar is invisible, so print an explicit 0 / n/a
            if np.isnan(v) or v < 0.005:
                ax.text(xi, 0, "n/a" if np.isnan(v) else "0", ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(x, [c.replace(" ", "\n", 1) for c in cats])
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(ncol=min(len(methods), legend_cols), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return x, width


# ---------------------------------------------------------------------------
def fig_conditions() -> None:
    """Figure 15: example scenes under each lighting condition."""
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


def fig_brightness(sweep: pd.DataFrame, colour: pd.DataFrame) -> None:
    """Figure 16: RGB vs HSV values as brightness drops."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    b = sweep["brightness"]

    def end_label(ax: plt.Axes, y: pd.Series, text: str, col: str) -> None:
        """Draw one line and write its name at the right end."""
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
    article = "an" if colour[0] in "aeiou" else "a"
    ax.set_title(f"RGB values of {article} {colour} object: ALL change")
    ax.set_ylabel("Mean channel value (0-255)")

    ax = axes[1]
    for ch, col in [("H", "#257de0"), ("S", "#f47230"), ("V", "#00b894")]:
        y = sweep[ch] * (2 if ch == "H" else 1)
        end_label(ax, y, "H (deg)" if ch == "H" else ch, col)
    ax.set_title("HSV values: H stays fixed until a channel clips at 255")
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


def fig_f1(acc: pd.DataFrame, methods: list[str]) -> None:
    """Figure 17: F1 by condition with error bars."""
    fig, ax = plt.subplots(figsize=(15, 4.8))
    grouped_bars(ax, acc, "condition", "f1", methods, "F1 score (IoU >= 0.5 and correct colour)", (0, 1.08),
                 err_col="f1_std" if "f1_std" in acc else None)
    ax.set_title("Detection accuracy by condition (mean of 3 independent test sets; error bar = 1 std)", pad=32)
    fig.tight_layout()
    _save(fig, "17_f1_by_condition.png")


def fig_fps(fps: pd.DataFrame) -> None:
    """Figure 18: speed of each method on the CPU."""
    fps = fps.sort_values("fps")
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(fps) + 1.2))
    cols = [METHOD_COLOURS["YOLO11n + K-Means"] if m.startswith("YOLO") else METHOD_COLOURS["HSV threshold"]
            for m in fps["method"]]
    ax.barh(fps["method"], fps["fps"], color=cols, edgecolor="white", linewidth=1.5, height=0.6)
    for i, (f, ms, sd) in enumerate(zip(fps["fps"], fps["ms_per_frame"], fps.get("ms_std", fps["fps"] * 0))):
        ax.text(f, i, f"  {f:.0f} FPS  ({ms:.1f} +- {sd:.1f} ms)", va="center", color=TEXT, fontsize=9)
    ax.set_xlabel("Frames per second on CPU, 640x480 (higher is better)")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.axvline(25, color="#999999", lw=1, ls=":")
    ax.text(25, len(fps) - 0.45, " 25 FPS = real-time video", color=TEXT2, fontsize=8)
    ax.set_xlim(0, fps["fps"].max() * 1.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=METHOD_COLOURS["HSV threshold"], label="Classical (HSV)"),
                       Patch(color=METHOD_COLOURS["YOLO11n + K-Means"], label="YOLO11n")],
              loc="lower right")
    ax.set_title("Speed comparison")
    fig.tight_layout()
    _save(fig, "18_fps_chart.png")


def fig_counts(acc: pd.DataFrame, methods: list[str]) -> None:
    """Figure 19: detections per image vs ground truth."""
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


REAL_COLOURS = {"HSV threshold": "#257de0", "HSV + enhancement": "#f47230", "HSV adaptive": "#00b894",
                "YOLO11n + K-Means": "#f2a600", "YOLO11n + K-Means (LAB naming)": "#ee7fac"}


def fig_real(real: pd.DataFrame) -> None:
    """Figure 20: real-photo robustness."""
    methods = [m for m in REAL_COLOURS if m in set(real["method"])]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.6))
    grouped_bars(axes[0], real, "condition", "kept_%", methods, "Objects still detected (%)", (0, 105),
                 colours=REAL_COLOURS, legend_cols=3)
    axes[0].set_title("Real photos: objects kept vs. the normal-light result", pad=42)
    grouped_bars(axes[1], real, "condition", "same_colour_%", methods, "Same colour label (%)", (0, 105),
                 colours=REAL_COLOURS, legend_cols=3)
    axes[1].set_title("Real photos: colour label unchanged", pad=42)
    fig.tight_layout()
    _save(fig, "20_real_photo_robustness.png")


def _heatmap(ax: plt.Axes, table: pd.DataFrame, fmt: str = "{:.2f}", vmax: float = 1.0) -> None:
    """Annotated heatmap with a single-hue sequential scale (light = low, dark = high)."""
    vals = table.values.astype(float)
    ax.imshow(vals, cmap=SEQ_CMAP, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [str(c).replace(" ", "\n", 1) for c in table.columns])
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(False)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 * vmax else TEXT)


def fig_confusion(confusion: pd.DataFrame, methods: list[str]) -> None:
    """Figure 21: colour confusion matrices."""
    shown = [m for m in methods if m in set(confusion["method"])]
    fig, axes = plt.subplots(1, len(shown), figsize=(4.6 * len(shown), 4.2))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, shown):
        _heatmap(ax, ev.confusion_matrix(confusion, m))
        ax.tick_params(axis="x", labelsize=7.5)  # ten colour names must fit next to each other
        ax.set_title(m)
        ax.set_xlabel("Predicted colour")
        ax.set_ylabel("True colour")
    fig.suptitle("Colour confusion (objects found with IoU >= 0.5; each row sums to 1)", fontsize=12)
    fig.tight_layout()
    _save(fig, "21_colour_confusion.png")


def fig_ablation(abl: pd.DataFrame) -> None:
    """Figure 22: ablation study heatmap."""
    table = abl.pivot(index="variant", columns="condition", values="f1")
    table = table.reindex(index=list(ev.ABLATION), columns=ev.ALL_CONDITIONS)
    fig, ax = plt.subplots(figsize=(13, 5))
    _heatmap(ax, table)
    ax.set_title("Ablation study: F1 of the HSV pipeline with one step changed at a time")
    fig.tight_layout()
    _save(fig, "22_ablation.png")


def fig_tracking(trk: pd.DataFrame) -> None:
    """Figure 23: tracking accuracy (MOTA and ID switches)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.5 * len(trk) + 1.6), sharey=True)
    y = np.arange(len(trk))[::-1]
    cols = ["#f2a600" if m.startswith("YOLO") else "#f47230" for m in trk["method"]]
    axes[0].barh(y, trk["MOTA"], color=cols, height=0.6, edgecolor="white")
    for yi, v in zip(y, trk["MOTA"]):
        axes[0].text(v, yi, f" {v:.2f}", va="center", fontsize=9, color=TEXT)
    axes[0].set_xlim(0, 1.1)
    axes[0].set_xlabel("MOTA (higher is better)")
    axes[0].set_yticks(y, trk["method"])
    axes[1].barh(y, trk["ID switches"], color=cols, height=0.6, edgecolor="white")
    for yi, v in zip(y, trk["ID switches"]):
        axes[1].text(v, yi, f" {v}", va="center", fontsize=9, color=TEXT)
    axes[1].set_xlabel("Identity switches (lower is better)")
    axes[1].set_xlim(0, trk["ID switches"].max() * 1.2 + 1)
    for ax in axes:
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Tracking on synthetic videos with an occluding bar (ground-truth identities)", fontsize=12)
    fig.tight_layout()
    _save(fig, "23_tracking.png")


def fig_naming(naming: pd.DataFrame) -> None:
    """Figure 24: HSV vs CIELAB colour naming accuracy."""
    long = naming.melt(id_vars="condition", value_vars=["HSV rules", "CIELAB distance"], var_name="method",
                       value_name="accuracy")
    colours = {"HSV rules": "#257de0", "CIELAB distance": "#f47230"}
    fig, ax = plt.subplots(figsize=(13, 4.4))
    grouped_bars(ax, long, "condition", "accuracy", list(colours), "Correct colour name (%)", (0, 108),
                 colours=colours)
    ax.set_title("Colour naming given the correct box: HSV hue rules vs CIELAB distance", pad=32)
    fig.tight_layout()
    _save(fig, "24_colour_naming.png")


def fig_upgrade(up_f1: pd.DataFrame) -> None:
    """Figure 28: YOLOv8n against YOLO11n (COCO and fine-tuned), F1 by condition."""
    colours = {"YOLOv8n (COCO)": "#f5b8d0", "YOLO11n (COCO)": "#d6408a",
               "YOLOv8n fine-tuned": "#8fd19e", "YOLO11n fine-tuned": "#008a17"}
    names = [m for m in colours if m in set(up_f1["method"])]
    fig, ax = plt.subplots(figsize=(13, 4.4))
    grouped_bars(ax, up_f1, "condition", "f1", names, "F1 score", (0, 1.12), colours=colours)
    ax.set_title("Model upgrade: YOLOv8n vs YOLO11n on the same scenes (same K-Means colour step)", pad=32)
    fig.tight_layout()
    _save(fig, "28_yolo_upgrade.png")


FILTER_COLOURS = {"No filter": "#666666", "Gaussian 5x5": "#257de0", "Median 5x5": "#f47230",
                  "Bilateral (d = 9)": "#00b894"}


def fig_noise(noise: pd.DataFrame) -> None:
    """Figure 25: F1 against noise level for each filter applied before detection."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, (kind, part) in zip(axes, noise.groupby("noise", sort=False)):
        for f, col in FILTER_COLOURS.items():
            rows = part[part["filter"] == f]
            ax.plot(rows["level"], rows["f1"], "o-", color=col, label=f, linewidth=2)
        ax.set_title(kind)
        ax.set_xlabel("sigma" if kind.startswith("Gaussian") else "fraction of pixels")
        ax.set_ylim(-0.02, 1.05)
    axes[0].set_ylabel("F1 (HSV detector, its own blur switched off)")
    axes[1].legend(loc="lower left")
    fig.suptitle("Noise robustness: which filter to apply before colour detection", fontsize=12)
    fig.tight_layout()
    _save(fig, "25_noise_filters.png")


def fig_stage_timing(stages: pd.DataFrame) -> None:
    """Figure 26: time of every stage of each pipeline (ms per 640x480 image)."""
    pipes = list(stages["pipeline"].unique())
    fig, axes = plt.subplots(1, len(pipes), figsize=(5 * len(pipes), 3.2))
    for ax, p in zip(np.atleast_1d(axes), pipes):
        part = stages[stages["pipeline"] == p]
        y = np.arange(len(part))[::-1]
        ax.barh(y, part["ms"], color="#257de0", height=0.6)
        for yi, v in zip(y, part["ms"]):
            ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(y, part["stage"])
        ax.set_xlim(0, part["ms"].max() * 1.3 + 0.1)
        ax.set_xlabel("ms per image")
        ax.set_title(f"{p} (total {part['ms'].sum():.1f} ms)")
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "26_stage_timing.png")


def fig_real_confusion(conf: pd.DataFrame, methods: list[str]) -> None:
    """Figure 27: colour confusion (counts) on the hand-labelled real photos; 'missed' = not found."""
    shown = [m for m in methods if m in set(conf["method"])]
    if not shown:
        return
    fig, axes = plt.subplots(1, len(shown), figsize=(4.6 * len(shown), 4))
    for ax, m in zip(np.atleast_1d(axes), shown):
        table = conf[conf["method"] == m].pivot_table(index="true", columns="predicted", values="count",
                                                      aggfunc="sum", fill_value=0)
        cols = sorted(c for c in table.columns if c != "missed") + (["missed"] if "missed" in table.columns else [])
        table = table[cols]
        _heatmap(ax, table, "{:.0f}", vmax=max(table.values.max(), 1))
        ax.set_title(m)
        ax.set_xlabel("Predicted colour")
        ax.set_ylabel("True colour")
    fig.suptitle("Hand-labelled real photos: true vs predicted colour (counts)", fontsize=12)
    fig.tight_layout()
    _save(fig, "27_real_confusion.png")


# ---------------------------------------------------------------------------
def main() -> None:
    """Run every Part 3 experiment and save the CSVs, tables and figures."""
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer test images / frames")
    ap.add_argument("--no-yolo", action="store_true", help="skip YOLO (no PyTorch needed)")
    args = ap.parse_args()
    n_img, n_frames, n_seq = (10, 30, 2) if args.quick else (40, 100, 5)
    methods = ev.default_methods(include_yolo=not args.no_yolo)
    OUT.mkdir(parents=True, exist_ok=True)

    log.info("1) Accuracy on synthetic scenes (3 independent runs) ...")
    acc, runs, confusion = ev.run_accuracy_repeated(n_images=n_img, methods=methods)
    acc.to_csv(OUT / "accuracy.csv", index=False)
    runs.to_csv(OUT / "accuracy_runs.csv", index=False)
    confusion.to_csv(OUT / "confusion.csv", index=False)

    log.info("2) Ablation study ...")
    abl = ev.run_ablation(n_images=n_img)
    abl.to_csv(OUT / "ablation.csv", index=False)

    log.info("3) Brightness sweep (HSV vs RGB) ...")
    sweep, colour = ev.run_brightness_sweep()
    sweep.to_csv(OUT / "brightness_sweep.csv", index=False)

    log.info("4) Colour naming (HSV vs LAB) ...")
    naming = ev.run_naming(n_images=n_img)
    naming.to_csv(OUT / "naming.csv", index=False)

    log.info("5) Tracking ...")
    trk = ev.run_tracking(n_sequences=n_seq, include_yolo=not args.no_yolo)
    trk.to_csv(OUT / "tracking.csv", index=False)

    log.info("6) Speed ...")
    fps = ev.run_fps(n_frames, include_yolo=not args.no_yolo)
    fps.to_csv(OUT / "fps.csv", index=False)

    log.info("7) Hand-labelled real photos ...")
    lab, real_conf = ev.run_real_labelled(include_yolo=not args.no_yolo, return_confusion=True)
    lab.to_csv(OUT / "real_labelled.csv", index=False)
    real_conf.to_csv(OUT / "real_confusion.csv", index=False)

    log.info("9) Noise: filter before detection ...")
    noise = ev.run_noise_filters(n_images=10 if args.quick else 20)
    noise.to_csv(OUT / "noise_filters.csv", index=False)

    log.info("10) Line-crossing counter ...")
    count = ev.run_line_counting(n_sequences=n_seq, include_yolo=not args.no_yolo)
    count.to_csv(OUT / "line_counting.csv", index=False)

    log.info("11) Time per pipeline stage ...")
    stages = ev.run_stage_timing(n_images=10 if args.quick else 20, include_yolo=not args.no_yolo)
    stages.to_csv(OUT / "stage_timing.csv", index=False)

    up_f1 = up_sum = None
    if not args.no_yolo:
        log.info("12) Model upgrade: YOLOv8n vs YOLO11n ...")
        up_f1, up_sum = ev.run_model_upgrade(n_images=n_img, n_frames=n_frames)
        up_f1.to_csv(OUT / "yolo_upgrade_f1.csv", index=False)
        up_sum.to_csv(OUT / "yolo_upgrade_summary.csv", index=False)

    real = None
    if not args.no_yolo:
        log.info("8) Robustness on real photos ...")
        real = ev.run_real_robustness()
        real.to_csv(OUT / "real_robustness.csv", index=False)

    log.info("Figures:")
    fig_conditions()
    fig_brightness(sweep, colour)
    fig_f1(acc, list(methods))
    fig_fps(fps)
    fig_counts(acc, list(methods))
    if real is not None:
        fig_real(real)
    fig_confusion(confusion, [m for m in ("HSV threshold", "HSV improved", "YOLO11n fine-tuned") if m in methods])
    fig_ablation(abl)
    fig_tracking(trk)
    fig_naming(naming)
    fig_noise(noise)
    fig_stage_timing(stages)
    fig_real_confusion(real_conf, ["HSV threshold", "HSV adaptive", "YOLO11n + K-Means"])
    if up_f1 is not None:
        fig_upgrade(up_f1)

    # ---- markdown tables ------------------------------------------------------
    order = list(acc["condition"].unique())
    f1 = acc.pivot(index="condition", columns="method", values="f1").reindex(order)[list(methods)]
    sd = acc.pivot(index="condition", columns="method", values="f1_std").reindex(order)[list(methods)]
    f1_pm = f1.copy().astype(object)
    for c in f1.columns:
        f1_pm[c] = [f"{m:.2f} +- {s_:.2f}" for m, s_ in zip(f1[c], sd[c])]
    f1_pm = f1_pm.reset_index()
    detail = acc[["condition", "method", "precision", "recall", "f1", "f1_std", "shape_accuracy"]]
    abl_t = abl.pivot(index="variant", columns="condition", values="f1").reindex(
        index=list(ev.ABLATION), columns=ev.ALL_CONDITIONS).reset_index()
    md = ["# Part 3 results (generated by run_part3_demo.py)\n",
          f"Synthetic test sets: 3 independent runs x {n_img} scenes per condition "
          f"(about {acc['gt_per_image'].iloc[0] * n_img:.0f} objects per run in the normal set). "
          "Values are mean +- standard deviation over the 3 runs.\n",
          "## Table 1: F1 score by condition\n", ev.df_to_markdown(f1_pm),
          "\n## Table 2: Speed (CPU, 640x480, mean of 5 timings)\n", ev.df_to_markdown(fps, "{:.1f}"),
          "\n## Table 3: Full accuracy details\n", ev.df_to_markdown(detail),
          "\n## Table 4: Ablation study (F1, one run)\n", ev.df_to_markdown(abl_t),
          "\n## Table 5: Colour naming accuracy given the true box (%)\n", ev.df_to_markdown(naming, "{:.0f}"),
          "\n## Table 6: Tracking on synthetic videos with occlusion\n", ev.df_to_markdown(trk, "{:.2f}"),
          "\n## Table 7: Hand-labelled real photos (IoU >= 0.5 and correct colour)\n",
          ev.df_to_markdown(lab, "{:.2f}")]
    if real is not None:
        md += ["\n## Table 8: Robustness on real photos (bus.jpg, zidane.jpg, fruits.jpg)\n",
               ev.df_to_markdown(real[["condition", "method", "reference_objects", "kept_%", "same_colour_%"]],
                                 "{:.0f}")]
    noise_t = noise.pivot_table(index=["noise", "level"], columns="filter", values="f1", sort=False)
    noise_t = noise_t[list(ev.PRE_FILTERS)].reset_index()
    psnr_t = noise.pivot_table(index=["noise", "level"], columns="filter", values="psnr_db", sort=False)
    psnr_t = psnr_t[list(ev.PRE_FILTERS)].reset_index()
    md += ["\n## Table 9: Noise robustness - F1 with each filter applied before detection\n",
           ev.df_to_markdown(noise_t),
           "\n## Table 10: PSNR of the filtered image against the clean image (dB)\n",
           ev.df_to_markdown(psnr_t, "{:.1f}"),
           "\n## Table 11: Line-crossing counter on the tracking videos\n",
           ev.df_to_markdown(count, "{:.0f}"),
           "\n## Table 12: Time per pipeline stage (ms per 640x480 image)\n",
           ev.df_to_markdown(stages, "{:.2f}")]
    if up_f1 is not None:
        up_t = up_f1.pivot(index="condition", columns="method", values="f1").reindex(ev.ALL_CONDITIONS)
        up_t = up_t[[m for m in up_f1["method"].unique()]].reset_index()
        md += ["\n## Table 13: Model upgrade - YOLOv8n vs YOLO11n, F1 by condition (one run)\n",
               ev.df_to_markdown(up_t),
               "\n## Table 14: Model upgrade - size, speed, mean F1 and objects found on the real photos\n",
               ev.df_to_markdown(up_sum, "{:.2f}")]
    (OUT / "results_table.md").write_text("\n".join(md) + "\n")
    log.info("saved outputs/part3/results_table.md")
    for df in (f1_pm, fps.round(1), trk.round(3), naming.round(0), lab.round(2), abl_t.round(2)):
        log.info("\n%s", df.to_string(index=False))


if __name__ == "__main__":
    main()
