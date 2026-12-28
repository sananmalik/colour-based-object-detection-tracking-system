"""
evaluation.py
-------------
PART 3 - Comparison and evaluation of the classical and YOLO approaches.

Experiments
  1. ACCURACY under different conditions (synthetic scenes with ground truth)
     Methods: RGB thresholding (baseline), HSV thresholding (ours),
              HSV + enhancement (Gray-World + CLAHE from Part 1), YOLO11n + K-Means
     Conditions: normal, low light, bright light, shadow, warm colour cast,
                 noise, cluttered background
     Metrics: precision, recall, F1 (IoU >= 0.5 AND correct colour), shape accuracy
  2. ROBUSTNESS on REAL photos (no hand-made ground truth): each method's own
     detections on the normal image are the reference; we measure how many it
     still finds (and with the same colour) when lighting changes.
  3. SPEED (FPS) of every method on 640x480 frames, CPU only.
  4. HSV vs RGB STABILITY: how R,G,B and H,S,V of an object change with brightness.

Improvements (later additions)
  5. CONFUSION MATRIX of colour names (which colour is mistaken for which)
  6. REPEATED RUNS: accuracy over 3 independent sets of scenes -> mean +- std
  7. ABLATION: switch pipeline steps off/on one at a time and measure F1
  8. COLOUR NAMING: HSV rules vs CIELAB distance, given the correct box
  9. TRACKING: synthetic videos with known identities and an occluding bar;
     MOTA, ID switches, misses and false positives for every tracker
 10. LABELLED REAL PHOTOS: hand-drawn boxes + colours (sample_images/labels)
 11. FAIR YOLO TEST: YOLO11n fine-tuned on the same kind of scenes

Run the experiments with:  python run_part3_demo.py   (writes CSVs, tables, charts
                                                     to outputs/part3/)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable


import cv2
import numpy as np
import pandas as pd

import classical_detection as cd
import colour_processing as cp
from config import OUTPUT_DIR, SAMPLE_DIR, YOLO_CONF
from utils import bgr_to_colour_name, load_image, make_test_video

if TYPE_CHECKING:  # only for type hints; YOLO is imported when it is used
    from yolo_detection import YOLODetector

log = logging.getLogger(__name__)

Detector = Callable[[np.ndarray], list[dict]]  # image -> detections

OUT = OUTPUT_DIR / "part3"

# Nominal object colours (BGR) used to render the synthetic scenes
SCENE_COLOURS = {
    "red": (40, 40, 220), "orange": (20, 130, 250), "yellow": (30, 220, 240),
    "green": (60, 180, 60), "blue": (200, 90, 30), "purple": (160, 50, 130),
}
SHAPES = ["circle", "square", "rectangle", "triangle"]


# ===========================================================================
# 1. Synthetic scenes with ground truth
# ===========================================================================
def _clutter_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Busy background: texture + many random coloured strokes and small blobs."""
    bg = rng.integers(90, 200, (h // 8, w // 8, 3), dtype=np.uint8)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    for _ in range(60):
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        p1 = tuple(int(v) for v in (rng.integers(0, w), rng.integers(0, h)))
        p2 = tuple(int(v) for v in (rng.integers(0, w), rng.integers(0, h)))
        cv2.line(bg, p1, p2, col, int(rng.integers(1, 5)))
    for _ in range(25):
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.ellipse(bg, c, (int(rng.integers(4, 22)), int(rng.integers(4, 14))),
                    float(rng.integers(0, 180)), 0, 360, col, -1)
    return bg


def jitter_colour(bgr: tuple, rng: np.random.Generator) -> tuple:
    """Random variation of a colour, so the test does not only use the exact tuned colours:
    hue +-4 (OpenCV units), saturation x 0.75-1.0, brightness x 0.8-1.0."""
    h, s, v = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    h = (h + int(rng.integers(-4, 5))) % 180
    s = int(s * rng.uniform(0.75, 1.0))
    v = int(v * rng.uniform(0.8, 1.0))
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def make_scene(seed: int, width: int = 640, height: int = 480, n_objects: int | None = None,
               clutter: bool = False) -> tuple[np.ndarray, list[dict]]:
    """Random scene of coloured shapes. Returns (image, ground_truth_list).

    Each ground-truth item: {"bbox": (x, y, w, h), "colour": str, "shape": str}.
    Every object gets its own random colour variation (jitter_colour) and vertical shading.
    """
    rng = np.random.default_rng(seed)
    if clutter:
        img = _clutter_background(height, width, rng)
    else:
        base = int(rng.integers(200, 245))
        img = np.full((height, width, 3), base, np.uint8)
        grad = np.linspace(-25, 10, width).astype(np.int16)[None, :, None]
        img = np.clip(img.astype(np.int16) + grad, 0, 255).astype(np.uint8)

    n = n_objects or int(rng.integers(4, 8))
    gt, placed = [], []
    tries = 0
    while len(gt) < n and tries < 500:
        tries += 1
        size = int(rng.integers(35, 70))
        cx, cy = int(rng.integers(size + 5, width - size - 5)), int(rng.integers(size + 5, height - size - 5))
        if any(np.hypot(cx - px, cy - py) < 1.45 * (size + ps) + 10 for px, py, ps in placed):  # sqrt2 corners
            continue
        colour = list(SCENE_COLOURS)[int(rng.integers(len(SCENE_COLOURS)))]
        shape = SHAPES[int(rng.integers(len(SHAPES)))]
        mask = np.zeros((height, width), np.uint8)
        if shape == "circle":
            cv2.circle(mask, (cx, cy), size, 255, -1)
        elif shape == "square":
            cv2.rectangle(mask, (cx - size, cy - size), (cx + size, cy + size), 255, -1)
        elif shape == "rectangle":
            cv2.rectangle(mask, (cx - size, cy - size // 2), (cx + size, cy + size // 2), 255, -1)
        else:
            pts = np.array([[cx, cy - size], [cx - size, cy + size], [cx + size, cy + size]], np.int32)
            cv2.fillPoly(mask, [pts], 255)
        # shading: brightness varies +-12 % from top to bottom of the object
        shade = np.linspace(1.12, 0.88, height)[:, None, None]
        obj = np.clip(np.full_like(img, jitter_colour(SCENE_COLOURS[colour], rng), dtype=np.float32) * shade,
                      0, 255).astype(np.uint8)
        img[mask > 0] = obj[mask > 0]
        gt.append({"bbox": cv2.boundingRect(mask), "colour": colour, "shape": shape})
        placed.append((cx, cy, size))
    return img, gt


# ===========================================================================
# 2. Test conditions (each takes an image and a random generator)
# ===========================================================================
def _shadow(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Darken a random half-plane region to 45 % (like a cast shadow)."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    x1, x2 = int(rng.integers(0, w)), int(rng.integers(0, w))
    cv2.fillPoly(mask, [np.array([[x1, 0], [w, 0], [w, h], [x2, h]], np.int32)], 255)
    mask = cv2.GaussianBlur(mask, (41, 41), 0).astype(np.float32) / 255.0
    factor = 1.0 - 0.55 * mask[:, :, None]
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


CONDITIONS = {
    "normal": lambda img, rng: img,
    "low light": lambda img, rng: cp.add_gaussian_noise(cp.adjust_brightness(img, 0.3), 5,
                                                        seed=int(rng.integers(1e6))),
    "bright light": lambda img, rng: np.clip(img.astype(np.float32) * 1.5 + 50, 0, 255).astype(np.uint8),
    "shadow": _shadow,
    "colour cast": lambda img, rng: cp.add_colour_cast(img, 0.75, 0.95, 1.3),
    "noise": lambda img, rng: cp.add_gaussian_noise(img, 25, seed=int(rng.integers(1e6))),
}
# "cluttered background" is a different scene (make_scene(clutter=True)), not a filter.


# ===========================================================================
# 3. Methods (all return a list of {"bbox": (x,y,w,h), "colour", "shape"?})
# ===========================================================================
RGB_TOLERANCE = 60


def range_centre_bgr(colour: str) -> tuple:
    """Middle of the HSV range of a colour, converted to BGR.

    The RGB baseline uses these instead of the exact colours drawn in the test
    scenes, so it gets the same prior knowledge as the HSV detector (only the ranges).
    """
    (h_lo, s_lo, v_lo), (h_hi, _, _) = cd.COLOUR_RANGES[colour][0]
    h = 0 if colour == "red" else (h_lo + h_hi) // 2  # red wraps around 0
    hsv = np.uint8([[[h, (s_lo + 255) // 2, (v_lo + 255) // 2]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def detect_rgb(img: np.ndarray) -> list[dict]:
    """BASELINE: threshold directly in RGB/BGR space - nominal colour +- tolerance."""
    dets = []
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    for colour in SCENE_COLOURS:
        bgr = range_centre_bgr(colour)
        lo = np.clip(np.array(bgr) - RGB_TOLERANCE, 0, 255).astype(np.uint8)
        hi = np.clip(np.array(bgr) + RGB_TOLERANCE, 0, 255).astype(np.uint8)
        mask = cd.clean_mask(cv2.inRange(blurred, lo, hi), 5)
        for o in cd.find_objects(mask, 500):
            o["colour"] = colour
            dets.append(o)
    return dets


def detect_hsv(img: np.ndarray) -> list[dict]:
    """OUR CLASSICAL METHOD: HSV thresholding + morphology + contours."""
    return cd.detect_colours(img, colours=list(SCENE_COLOURS))[0]


def enhance_for_detection(img: np.ndarray) -> np.ndarray:
    """Part-1 enhancement before detection: Gray-World WB, then CLAHE on L."""
    return cp.clahe_on_lab(cp.gray_world_white_balance(img), clip_limit=3.0, tile_grid=8)


def detect_hsv_enhanced(img: np.ndarray) -> list[dict]:
    """HSV detection on the enhanced image (links Part 1 to Part 2)."""
    return detect_hsv(enhance_for_detection(img))


def detect_hsv_improved(img: np.ndarray) -> list[dict]:
    """HSV with the two accuracy improvements: adaptive S/V thresholds + clutter filter."""
    return cd.detect_colours(img, colours=list(SCENE_COLOURS), adaptive=True, clutter_filter=True)[0]


_YOLO = {}


def get_yolo(imgsz: int = 640, model_path: str | None = None, naming: str = "hsv") -> YOLODetector:
    """Load a YOLO model once and reuse it (loading takes ~1 s)."""
    from yolo_detection import DEFAULT_MODEL, YOLODetector
    key = (imgsz, str(model_path or DEFAULT_MODEL), naming)
    if key not in _YOLO:
        _YOLO[key] = YOLODetector(model_path or DEFAULT_MODEL, conf=YOLO_CONF, imgsz=imgsz, naming=naming)
    return _YOLO[key]


def _yolo_boxes(dets: list[dict]) -> list[dict]:
    """YOLO (x1, y1, x2, y2) detections -> evaluation format with (x, y, w, h) boxes."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        out.append({"bbox": (x1, y1, x2 - x1, y2 - y1), "colour": d["colour"], "shape": d["class_name"],
                    "class_name": d["class_name"], "conf": d["conf"]})
    return out


def detect_yolo(img: np.ndarray) -> list[dict]:
    """YOLO11n (COCO) + K-Means colour, converted to (x, y, w, h) boxes."""
    return _yolo_boxes(get_yolo().detect(img))


def custom_yolo_available() -> bool:
    """True if ultralytics is installed and the fine-tuned weights exist."""
    from yolo_detection import CUSTOM_MODEL
    return Path(CUSTOM_MODEL).exists()


def detect_yolo_finetuned(img: np.ndarray) -> list[dict]:
    """FAIR YOLO TEST: YOLO11n fine-tuned on coloured shapes (train_custom_yolo.py) + K-Means colour.
    Its classes are the shapes, so shape accuracy can be measured as for the classical method."""
    from yolo_detection import CUSTOM_MODEL
    return _yolo_boxes(get_yolo(416, CUSTOM_MODEL).detect(img))


METHODS = {
    "RGB threshold": detect_rgb,
    "HSV threshold": detect_hsv,
    "HSV + enhancement": detect_hsv_enhanced,
    "HSV improved": detect_hsv_improved,
    "YOLO11n + K-Means": detect_yolo,
    "YOLO11n fine-tuned": detect_yolo_finetuned,
}
CLASSICAL_METHODS = ["RGB threshold", "HSV threshold", "HSV + enhancement", "HSV improved"]


def default_methods(include_yolo: bool = True) -> dict:
    """All methods that can run here (the fine-tuned YOLO only if its weights exist)."""
    names = list(CLASSICAL_METHODS)
    if include_yolo:
        names.append("YOLO11n + K-Means")
        if custom_yolo_available():
            names.append("YOLO11n fine-tuned")
    return {n: METHODS[n] for n in names}


# ===========================================================================
# 4. Matching and metrics
# ===========================================================================
def iou(a: tuple, b: tuple) -> float:
    """Intersection over Union of two (x, y, w, h) boxes."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(dets: list[dict], gts: list[dict], iou_thr: float = 0.5, check_colour: bool = True,
          key: str = "colour") -> tuple[int, int, int, list[tuple[int, int]]]:
    """Greedy one-to-one matching. A detection is a TRUE POSITIVE if it overlaps
    an unused ground-truth box with IoU >= iou_thr and (optionally) has the same
    colour/class. Returns (tp, fp, fn, matched_pairs)."""
    pairs = []
    for i, d in enumerate(dets):
        for j, g in enumerate(gts):
            if check_colour and d.get(key) != g.get(key):
                continue
            v = iou(d["bbox"], g["bbox"])
            if v >= iou_thr:
                pairs.append((v, i, j))
    used_d, used_g, matched = set(), set(), []
    for v, i, j in sorted(pairs, reverse=True):
        if i in used_d or j in used_g:
            continue
        used_d.add(i)
        used_g.add(j)
        matched.append((i, j))
    tp = len(matched)
    return tp, len(dets) - tp, len(gts) - tp, matched


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = harmonic mean."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# ===========================================================================
# Experiment 1: accuracy on synthetic scenes
# ===========================================================================
def _scene(cond: str, seed: int) -> tuple[np.ndarray, list[dict]]:
    """Test scene for a condition: (image, ground truth)."""
    if cond == "cluttered background":
        return make_scene(seed, clutter=True)
    img, gt = make_scene(seed)
    return CONDITIONS[cond](img, np.random.default_rng(seed)), gt


ALL_CONDITIONS = list(CONDITIONS) + ["cluttered background"]


def run_accuracy(n_images: int = 30, methods: dict | None = None, seed: int = 100,
                 return_confusion: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Returns a DataFrame with one row per (condition, method).

    With return_confusion=True also returns a second DataFrame of
    (method, true colour, predicted colour, count) built from CLASS-AGNOSTIC
    matches (IoU >= 0.5, colour ignored), for the colour confusion matrix.
    """
    methods = methods or default_methods()
    rows, confusion = [], {}
    for cond in ALL_CONDITIONS:
        totals = {m: dict(tp=0, fp=0, fn=0, shape_ok=0, dets=0) for m in methods}
        n_gt = 0
        for k in range(n_images):
            img, gt = _scene(cond, seed + k)
            n_gt += len(gt)
            for name, fn in methods.items():
                dets = fn(img)
                tp, fp, fn_, matched = match(dets, gt)
                t = totals[name]
                t["tp"] += tp
                t["fp"] += fp
                t["fn"] += fn_
                t["dets"] += len(dets)
                t["shape_ok"] += sum(dets[i].get("shape") == gt[j]["shape"] for i, j in matched)
                if return_confusion:
                    for i, j in match(dets, gt, check_colour=False)[3]:
                        key = (name, gt[j]["colour"], dets[i]["colour"])
                        confusion[key] = confusion.get(key, 0) + 1
        for name, t in totals.items():
            p, r, f = prf(t["tp"], t["fp"], t["fn"])
            has_shape = name != "YOLO11n + K-Means"  # COCO classes are not shapes
            rows.append({"condition": cond, "method": name, "precision": p, "recall": r, "f1": f,
                         "tp": t["tp"], "fp": t["fp"], "fn": t["fn"],
                         "detections_per_image": t["dets"] / n_images, "gt_per_image": n_gt / n_images,
                         "shape_accuracy": (t["shape_ok"] / t["tp"]) if t["tp"] and has_shape else np.nan})
    df = pd.DataFrame(rows)
    if return_confusion:
        conf = pd.DataFrame([{"method": m, "true": tc, "predicted": pc, "count": c}
                             for (m, tc, pc), c in confusion.items()])
        return df, conf
    return df


def run_accuracy_repeated(n_images: int = 40, methods: dict | None = None,
                          seeds: tuple = (100, 1100, 2100)) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """IMPROVEMENT 14: the accuracy experiment on several independent sets of scenes.

    Returns (summary, per_run, confusion): summary has mean and std of precision,
    recall and F1 per (condition, method) across the runs; confusion is summed
    over all runs.
    """
    runs, confs = [], []
    for r, seed in enumerate(seeds):
        df, conf = run_accuracy(n_images, methods, seed, return_confusion=True)
        df["run"] = r
        runs.append(df)
        confs.append(conf)
    per_run = pd.concat(runs, ignore_index=True)
    g = per_run.groupby(["condition", "method"], sort=False)
    summary = g[["precision", "recall", "f1", "shape_accuracy", "detections_per_image",
                 "gt_per_image"]].mean()
    for col in ("precision", "recall", "f1"):
        summary[f"{col}_std"] = g[col].std(ddof=1)
    confusion = pd.concat(confs).groupby(["method", "true", "predicted"], as_index=False)["count"].sum()
    return summary.reset_index(), per_run, confusion


def confusion_matrix(confusion: pd.DataFrame, method: str) -> pd.DataFrame:
    """Pivot the confusion counts of one method into a true x predicted table (rows sum to 1)."""
    sub = confusion[confusion["method"] == method]
    m = sub.pivot_table(index="true", columns="predicted", values="count", aggfunc="sum", fill_value=0)
    order = [c for c in SCENE_COLOURS if c in m.index]
    cols = order + sorted(c for c in m.columns if c not in order)
    m = m.reindex(index=order, columns=cols, fill_value=0)
    return m.div(m.sum(axis=1).replace(0, 1), axis=0)


# ===========================================================================
# IMPROVEMENT 15: ablation study of the classical pipeline
# ===========================================================================
ABLATION = {
    "Full HSV pipeline (baseline)": dict(),
    "No Gaussian blur": dict(blur_ksize=0),
    "No morphology": dict(morph_ksize=1),
    "Small area filter (50 px)": dict(min_area=50),
    "+ enhancement (Gray-World + CLAHE)": dict(enhance=True),
    "+ adaptive S/V thresholds": dict(adaptive=True),
    "+ clutter filter": dict(clutter_filter=True),
    "+ adaptive + clutter filter": dict(adaptive=True, clutter_filter=True),
    "+ all three": dict(enhance=True, adaptive=True, clutter_filter=True),
}


def _ablation_detector(opts: dict) -> Detector:
    """Classical detector with the options of one ablation row ("enhance" adds the enhancement step)."""
    opts = dict(opts)
    enhance = opts.pop("enhance", False)

    def fn(img: np.ndarray) -> list[dict]:
        """Detect with these options."""
        src = enhance_for_detection(img) if enhance else img
        return cd.detect_colours(src, colours=list(SCENE_COLOURS), **opts)[0]
    return fn


def run_ablation(n_images: int = 40, seed: int = 100) -> pd.DataFrame:
    """F1 per condition for each variant in ABLATION (one row per variant and condition)."""
    methods = {name: _ablation_detector(o) for name, o in ABLATION.items()}
    df = run_accuracy(n_images, methods, seed)
    return df[["condition", "method", "precision", "recall", "f1"]].rename(columns={"method": "variant"})


# ===========================================================================
# IMPROVEMENT 5 (evaluation): colour naming, HSV rules vs CIELAB distance
# ===========================================================================
def run_naming(n_images: int = 40, seed: int = 100) -> pd.DataFrame:
    """Given the TRUE box of every object, name its K-Means dominant colour with
    both methods and count how often the name equals the true colour."""
    from yolo_detection import dominant_colour
    rows = []
    for cond in ALL_CONDITIONS:
        ok, n = {"hsv": 0, "lab": 0}, 0
        for k in range(n_images):
            img, gt = _scene(cond, seed + k)
            for g in gt:
                x, y, w, h = g["bbox"]
                bgr = dominant_colour(img, (x, y, x + w, y + h))["bgr"]
                n += 1
                for m in ok:
                    ok[m] += bgr_to_colour_name(bgr, m) == g["colour"]
        rows.append({"condition": cond, "HSV rules": 100 * ok["hsv"] / n, "CIELAB distance": 100 * ok["lab"] / n,
                     "objects": n})
    return pd.DataFrame(rows)


# ===========================================================================
# Experiment 2: robustness on real photos (self-consistency)
# ===========================================================================
REAL_IMAGES = ["bus.jpg", "zidane.jpg", "fruits.jpg"]


def _real_images() -> dict[str, np.ndarray]:
    """{file name: image} for the real photos in REAL_IMAGES that are available."""
    imgs = {}
    try:  # copy Ultralytics' bundled test images if needed
        import shutil
        from ultralytics.utils import ASSETS
        for n in ("bus.jpg", "zidane.jpg"):
            if not (SAMPLE_DIR / n).exists() and (ASSETS / n).exists():
                shutil.copy(ASSETS / n, SAMPLE_DIR / n)
    except ImportError:
        pass
    for n in REAL_IMAGES:
        p = SAMPLE_DIR / n
        if p.exists():
            imgs[n] = load_image(p, 640)
    return imgs


def _classical_real(img: np.ndarray) -> list[dict]:
    """HSV threshold on a real photo (larger minimum area for photos)."""
    return cd.detect_colours(img, min_area=1500)[0]


def _classical_real_enh(img: np.ndarray) -> list[dict]:
    """HSV threshold after the enhancement step."""
    return cd.detect_colours(enhance_for_detection(img), min_area=1500)[0]


def _classical_real_adaptive(img: np.ndarray) -> list[dict]:
    """HSV threshold with adaptive S and V minimums."""
    return cd.detect_colours(img, min_area=1500, adaptive=True)[0]


def _yolo_lab(img: np.ndarray) -> list[dict]:
    """YOLO11n with CIELAB colour naming, in the evaluation box format."""
    return _yolo_boxes(get_yolo(naming="lab").detect(img))


def run_real_robustness(seed: int = 7) -> pd.DataFrame:
    """For each method, detections on the NORMAL photo are the reference.
    'kept' = % of reference objects still found (IoU >= 0.5) under a condition;
    'same colour' = % of those that also keep the same colour name."""
    methods = {"HSV threshold": _classical_real, "HSV + enhancement": _classical_real_enh,
               "HSV adaptive": _classical_real_adaptive, "YOLO11n + K-Means": detect_yolo,
               "YOLO11n + K-Means (LAB naming)": _yolo_lab}
    rows = []
    for img_name, img in _real_images().items():
        refs = {m: f(img) for m, f in methods.items()}
        for cond, cfn in CONDITIONS.items():
            if cond == "normal":
                continue
            test = cfn(img, np.random.default_rng(seed))
            for m, f in methods.items():
                dets, ref = f(test), refs[m]
                _, _, _, matched = match(dets, ref, check_colour=False)
                same = sum(dets[i]["colour"] == ref[j]["colour"] for i, j in matched)
                rows.append({"image": img_name, "condition": cond, "method": m, "reference_objects": len(ref),
                             "kept": len(matched), "same_colour": same})
    df = pd.DataFrame(rows)
    agg = df.groupby(["condition", "method"], sort=False)[["reference_objects", "kept", "same_colour"]].sum()
    agg["kept_%"] = 100 * agg["kept"] / agg["reference_objects"].clip(lower=1)
    agg["same_colour_%"] = (100 * agg["same_colour"] / agg["kept"]).where(agg["kept"] > 0)  # NaN = n/a
    return agg.reset_index()


# ===========================================================================
# IMPROVEMENTS 3 and 12: hand-labelled real photos
# ===========================================================================
LABEL_DIR = SAMPLE_DIR / "labels"


def load_labelled_photos(max_side: int = 640) -> list[tuple[str, np.ndarray, list[dict]]]:
    """[(name, image, ground_truth)] for every sample_images/labels/*.json whose photo exists.
    Boxes are rescaled to the resized image."""
    out = []
    for js in sorted(LABEL_DIR.glob("*.json")):
        try:  # a broken label file is skipped with a warning instead of stopping the whole evaluation
            meta = json.loads(js.read_text())
            path = SAMPLE_DIR / meta["image"]
            if not path.exists():
                log.warning("%s: photo %s not found, skipped", js.name, meta["image"])
                continue
            full = cv2.imread(str(path))
            if full is None:
                log.warning("%s: photo %s could not be read, skipped", js.name, meta["image"])
                continue
            img = load_image(path, max_side)
            s = img.shape[1] / full.shape[1]
            gt = [{"bbox": tuple(int(round(v * s)) for v in o["bbox"]), "colour": o["colour"],
                   "name": o.get("name", "")} for o in meta["objects"]]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            log.warning("%s: invalid label file (%s), skipped", js.name, e)
            continue
        out.append((meta["image"], img, gt))
    return out


def run_real_labelled(include_yolo: bool = True, iou_thr: float = 0.5,
                      return_confusion: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Precision / recall / F1 on hand-labelled photos (IoU >= iou_thr AND correct colour).

    Also reports recall with the colour ignored ('found'), which separates
    'did not find the object' from 'found it but named the colour wrongly',
    and the mean IoU of the objects found (how tight the boxes are).
    With return_confusion=True also returns (method, true, predicted, count)
    rows; an object that was not found at all has predicted = "missed".
    """
    methods = {"HSV threshold": _classical_real, "HSV + enhancement": _classical_real_enh,
               "HSV adaptive": _classical_real_adaptive}
    if include_yolo:
        methods.update({"YOLO11n + K-Means": detect_yolo, "YOLO11n + K-Means (LAB naming)": _yolo_lab})
    photos = load_labelled_photos()
    rows, confusion = [], {}
    for name, fn in methods.items():
        tp = fp = fn_ = found = n_gt = 0
        ious = []
        for _, img, gt in photos:
            dets = fn(img)
            a, b, c, _ = match(dets, gt, iou_thr)
            tp, fp, fn_ = tp + a, fp + b, fn_ + c
            found_n, _, _, pairs = match(dets, gt, iou_thr, check_colour=False)
            found += found_n
            n_gt += len(gt)
            hit = set()
            for i, j in pairs:
                ious.append(iou(dets[i]["bbox"], gt[j]["bbox"]))
                key = (name, gt[j]["colour"], dets[i].get("colour", "?"))
                confusion[key] = confusion.get(key, 0) + 1
                hit.add(j)
            for j, g in enumerate(gt):
                if j not in hit:
                    key = (name, g["colour"], "missed")
                    confusion[key] = confusion.get(key, 0) + 1
        p, r, f = prf(tp, fp, fn_)
        rows.append({"method": name, "photos": len(photos), "objects": n_gt, "precision": p, "recall": r, "f1": f,
                     "found_ignoring_colour": found / n_gt if n_gt else np.nan,
                     "mean_iou": float(np.mean(ious)) if ious else np.nan})
    df = pd.DataFrame(rows)
    if return_confusion:
        conf = pd.DataFrame([{"method": m, "true": t, "predicted": p_, "count": n}
                             for (m, t, p_), n in confusion.items()],
                            columns=["method", "true", "predicted", "count"])
        return df, conf
    return df


# ===========================================================================
# IMPROVEMENT 8: tracking evaluation with ground-truth identities
# ===========================================================================
TRACK_COLOURS = ["red", "green", "blue", "yellow"]  # few colours -> same-colour objects meet often


def make_tracking_sequence(seed: int, n_frames: int = 120, width: int = 640, height: int = 480,
                           n_objects: int = 6, occluder: bool = True,
                           centres: list | None = None) -> tuple[list[np.ndarray], list[list[dict]]]:
    """Synthetic video with known identities.

    Balls move in straight lines and bounce off the borders. A grey vertical
    bar 90 px wide (an occluder, drawn ON TOP of the balls) hides them for several frames,
    so a tracker must keep an object's identity while it is invisible.
    Returns (frames, ground_truth) where ground_truth[t] is a list of
    {"id", "bbox" (x, y, w, h) of the VISIBLE part, "colour"} for objects that
    are at least 50 % visible in frame t.
    If `centres` (a list) is given, the true centre of every object in every
    frame, hidden or not, is appended to it: centres[t] = [{"id", "centroid", "colour"}].
    """
    rng = np.random.default_rng(seed)
    bg = rng.integers(170, 235, (height // 16, width // 16, 3), dtype=np.uint8)
    bg = cv2.GaussianBlur(cv2.resize(bg, (width, height), interpolation=cv2.INTER_NEAREST), (31, 31), 0)
    bar = np.zeros((height, width), bool)
    if occluder:
        bx = int(rng.integers(width // 3, 2 * width // 3 - 90))
        bar[:, bx:bx + 90] = True
    objs = []
    for i in range(n_objects):
        r = int(rng.integers(26, 38))  # same size range as the scenes YOLO was fine-tuned on
        speed, ang = rng.uniform(5, 9), rng.uniform(0, 2 * np.pi)
        objs.append({"id": i, "colour": TRACK_COLOURS[int(rng.integers(len(TRACK_COLOURS)))], "r": r,
                     "x": float(rng.uniform(r + 5, width - r - 5)), "y": float(rng.uniform(r + 5, height - r - 5)),
                     "vx": speed * np.cos(ang), "vy": speed * np.sin(ang)})
    frames, gts = [], []
    for _ in range(n_frames):
        frame = bg.copy()
        gt = []
        for o in objs:
            o["x"] += o["vx"]
            o["y"] += o["vy"]
            if not o["r"] <= o["x"] <= width - o["r"]:
                o["vx"] *= -1
                o["x"] = float(np.clip(o["x"], o["r"], width - o["r"]))
            if not o["r"] <= o["y"] <= height - o["r"]:
                o["vy"] *= -1
                o["y"] = float(np.clip(o["y"], o["r"], height - o["r"]))
            cv2.circle(frame, (int(o["x"]), int(o["y"])), o["r"], SCENE_COLOURS[o["colour"]], -1)
        frame[bar] = (128, 128, 128)
        for o in objs:
            m = np.zeros((height, width), np.uint8)
            cv2.circle(m, (int(o["x"]), int(o["y"])), o["r"], 255, -1)
            full = m > 0
            vis = full & ~bar
            if vis.sum() >= 0.5 * full.sum():
                gt.append({"id": o["id"], "bbox": cv2.boundingRect(vis.astype(np.uint8)), "colour": o["colour"]})
        # objects drawn later cover earlier ones; ground truth ignores that rare case
        if centres is not None:
            centres.append([{"track_id": o["id"], "centroid": (o["x"], o["y"]), "colour": o["colour"]} for o in objs])
        frames.append(frame)
        gts.append(gt)
    return frames, gts


def _xywh(d: dict) -> tuple:
    """Box of a detection as (x, y, w, h), whatever format it was stored in."""
    b = d["bbox"]
    if d.get("box_format") == "xyxy":
        return (b[0], b[1], b[2] - b[0], b[3] - b[1])
    return tuple(b)


def mot_metrics(outputs: list[list[dict]], gts: list[list[dict]], iou_thr: float = 0.4) -> dict:
    """CLEAR-MOT style metrics.

    outputs[t]: list of {"bbox", "track_id"} produced by a tracker in frame t.
    For each frame, outputs are matched one-to-one to visible ground-truth
    objects (IoU >= iou_thr). Then:
      FN    = ground-truth objects with no output       (missed)
      FP    = outputs with no ground-truth object        (false alarms)
      IDSW  = a ground-truth object matched to a DIFFERENT track id than the
              last time it was matched                   (identity switch)
      MOTA  = 1 - (FN + FP + IDSW) / number of ground-truth objects
    """
    fn = fp = idsw = n_gt = 0
    last = {}
    for outs, gt in zip(outputs, gts):
        dets = [{"bbox": _xywh(o)} for o in outs]
        _, f_p, f_n, matched = match(dets, gt, iou_thr, check_colour=False)
        fn, fp, n_gt = fn + f_n, fp + f_p, n_gt + len(gt)
        for i, j in matched:
            gid, tid = gt[j]["id"], outs[i].get("track_id")
            if gid in last and last[gid] != tid:
                idsw += 1
            last[gid] = tid
    return {"MOTA": 1 - (fn + fp + idsw) / max(n_gt, 1), "ID switches": idsw, "missed": fn,
            "false positives": fp, "ground-truth objects": n_gt}


def _classical_track_dets(frame: np.ndarray) -> list[dict]:
    """Classical detections used as tracker input (smaller minimum area for the balls)."""
    return cd.detect_colours(frame, colours=TRACK_COLOURS, min_area=200)[0]


def tracking_methods(include_yolo: bool = True) -> dict:
    """{name: factory} - each factory returns a fresh step(frame) -> outputs function."""
    from tracking import KalmanTracker
    from yolo_detection import FrameSkipper

    def with_tracker(make: Callable) -> Callable:
        """Factory that builds a new tracker and returns step(frame)."""
        def factory() -> Callable:
            """New tracker, returned as step(frame) -> tracked objects."""
            tr = make()
            return lambda f: tr.update(_classical_track_dets(f))
        return factory

    methods = {
        "Centroid tracker (original)": with_tracker(lambda: cd.CentroidTracker(max_distance=80, max_missing=15)),
        "Kalman tracker": with_tracker(lambda: KalmanTracker(max_distance=80, max_missing=15)),
        "Kalman, detect every 2nd frame": lambda: FrameSkipper(_classical_track_dets, 2, box_format="xywh"),
        "Kalman, detect every 3rd frame": lambda: FrameSkipper(_classical_track_dets, 3, box_format="xywh"),
    }
    if include_yolo and custom_yolo_available():
        from yolo_detection import CUSTOM_MODEL, YOLODetector

        def bytetrack() -> Callable:
            """Fresh YOLO + ByteTrack step function."""
            det = YOLODetector(CUSTOM_MODEL, conf=YOLO_CONF, imgsz=416)  # fresh model = fresh ByteTrack state
            return lambda f: det.track(f)

        def yolo_kalman() -> Callable:
            """Fresh YOLO + our Kalman tracker step function."""
            det = get_yolo(416, CUSTOM_MODEL)
            tr = KalmanTracker(max_distance=80, max_missing=15, box_format="xyxy")
            return lambda f: tr.update(det.detect(f))

        methods["YOLO11n fine-tuned + ByteTrack"] = bytetrack
        methods["YOLO11n fine-tuned + Kalman"] = yolo_kalman
        methods["YOLO11n fine-tuned + Kalman, every 2nd"] = lambda: FrameSkipper(
            get_yolo(416, CUSTOM_MODEL).detect, 2, box_format="xyxy")
    return methods


def run_tracking(n_sequences: int = 5, n_frames: int = 120, seed: int = 500,
                 include_yolo: bool = True) -> pd.DataFrame:
    """MOTA, ID switches, misses, false positives and FPS for every tracker,
    summed over n_sequences synthetic videos."""
    seqs = [make_tracking_sequence(seed + k, n_frames) for k in range(n_sequences)]
    rows = []
    for name, factory in tracking_methods(include_yolo).items():
        totals = dict(fn=0, fp=0, idsw=0, n=0)
        elapsed, n_done = 0.0, 0
        for frames, gts in seqs:
            step = factory()
            outs = []
            t0 = time.perf_counter()
            for f in frames:
                outs.append([dict(o) for o in step(f)])
            elapsed += time.perf_counter() - t0
            n_done += len(frames)
            m = mot_metrics(outs, gts)
            totals["fn"] += m["missed"]
            totals["fp"] += m["false positives"]
            totals["idsw"] += m["ID switches"]
            totals["n"] += m["ground-truth objects"]
        rows.append({"method": name, "MOTA": 1 - (totals["fn"] + totals["fp"] + totals["idsw"]) / totals["n"],
                     "ID switches": totals["idsw"], "missed": totals["fn"], "false positives": totals["fp"],
                     "ground-truth objects": totals["n"], "fps": n_done / elapsed})
    return pd.DataFrame(rows)


# ===========================================================================
# Noise robustness: which filter to apply BEFORE detection?
# ===========================================================================
NOISE_LEVELS = {"Gaussian noise": [10, 25, 40, 60], "Salt-and-pepper noise": [0.05, 0.20, 0.40, 0.60]}
PRE_FILTERS = {
    "No filter": lambda img: img,
    "Gaussian 5x5": lambda img: cp.gaussian_filter(img, 5),
    "Median 5x5": lambda img: cp.median_filter(img, 5),
    "Bilateral (d = 9)": lambda img: cp.bilateral_filter(img, 9, 75, 75),
}


def run_noise_filters(n_images: int = 20, seed: int = 100) -> pd.DataFrame:
    """F1 of the HSV detector on noisy scenes with each pre-filter.

    The detector's own 5x5 blur is switched OFF (blur_ksize=1), so the
    pre-filter is the only smoothing and the filters can be compared fairly.
    Also reports PSNR (filtered vs clean image) and the filter time in ms.
    """
    scenes = [make_scene(seed + i) for i in range(n_images)]
    rows = []
    for noise, levels in NOISE_LEVELS.items():
        for level in levels:
            noisy = [(cp.add_gaussian_noise(img, level, seed=i) if noise == "Gaussian noise"
                      else cp.add_salt_pepper_noise(img, level, seed=i), img, gt)
                     for i, (img, gt) in enumerate(scenes)]
            for fname, filt in PRE_FILTERS.items():
                tp = fp = fn = 0
                psnrs, ms = [], 0.0
                for img_noisy, clean, gt in noisy:
                    t0 = time.perf_counter()
                    filtered = filt(img_noisy)
                    ms += (time.perf_counter() - t0) * 1000
                    psnrs.append(cp.psnr(clean, filtered))
                    dets = cd.detect_colours(filtered, colours=list(SCENE_COLOURS), blur_ksize=1)[0]
                    a, b, c, _ = match(dets, gt)
                    tp, fp, fn = tp + a, fp + b, fn + c
                p, r, f = prf(tp, fp, fn)
                rows.append({"noise": noise, "level": level, "filter": fname, "precision": p, "recall": r,
                             "f1": f, "psnr_db": float(np.mean(psnrs)), "filter_ms": ms / len(noisy)})
    return pd.DataFrame(rows)


# ===========================================================================
# Time per pipeline stage
# ===========================================================================
def run_stage_timing(n_images: int = 20, include_yolo: bool = True, seed: int = 100) -> pd.DataFrame:
    """Mean time (ms) of every stage of each pipeline on 640x480 scenes.

    Classical stages come from detect_colours(timings=...); YOLO stages come
    from Ultralytics' own measurement (res.speed) plus our K-Means time.
    """
    scenes = [make_scene(seed + i)[0] for i in range(n_images)]
    pipelines = {"Classical (6 colours)": lambda img, t: cd.detect_colours(img, colours=list(SCENE_COLOURS),
                                                                           timings=t),
                 "Classical improved": lambda img, t: cd.detect_colours(img, colours=list(SCENE_COLOURS),
                                                                        adaptive=True, clutter_filter=True,
                                                                        timings=t)}
    if include_yolo:
        det = get_yolo(640)
        det.detect(scenes[0])  # warm-up: the first call is always slower
        pipelines["YOLO11n 640 + K-Means"] = lambda img, t: det.detect(img, timings=t)
    rows = []
    for name, run in pipelines.items():
        sums = {}
        for img in scenes:
            t = {}
            run(img, t)
            for stage, ms in t.items():
                sums[stage] = sums.get(stage, 0.0) + ms
        rows += [{"pipeline": name, "stage": s, "ms": v / len(scenes)} for s, v in sums.items()]
    return pd.DataFrame(rows)


# ===========================================================================
# Line-crossing counter (counting.py)
# ===========================================================================
def run_line_counting(n_sequences: int = 5, n_frames: int = 120, seed: int = 500, positions: tuple = (0.25, 0.5),
                      include_yolo: bool = True) -> pd.DataFrame:
    """How well each tracker counts balls crossing a vertical line.

    True count: the same LineCounter applied to the TRUE centres of the balls
    (known from the generator, also while hidden behind the bar).
    Counted: the LineCounter applied to the tracker's output.
    Errors come from identity switches (one ball counted twice) and from
    balls that are lost while they cross (not counted). The line at 50 % is
    often close to the grey bar, so balls may cross it while hidden.
    """
    from counting import LineCounter, line_points
    seqs = []
    for k in range(n_sequences):
        centres = []
        frames, _ = make_tracking_sequence(seed + k, n_frames, centres=centres)
        seqs.append((frames, centres))
    rows = []
    for name, factory in tracking_methods(include_yolo).items():
        for pos in positions:
            true_n = counted = abs_err = 0
            for frames, centres in seqs:
                a, b = line_points(frames[0].shape, "vertical", pos)
                truth, pred = LineCounter(a, b), LineCounter(a, b)
                step = factory()
                for t, f in enumerate(frames):
                    truth.update(centres[t], t)
                    pred.update([dict(o) for o in step(f)], t)
                n_true, n_pred = sum(truth.totals.values()), sum(pred.totals.values())
                true_n, counted, abs_err = true_n + n_true, counted + n_pred, abs_err + abs(n_pred - n_true)
            rows.append({"method": name, "line position": f"{int(pos * 100)} %", "true crossings": true_n,
                         "counted": counted, "absolute error": abs_err,
                         "error %": 100 * abs_err / max(true_n, 1)})
    return pd.DataFrame(rows)


# ===========================================================================
# Experiment 3: speed
# ===========================================================================
def run_fps(n_frames: int = 60, include_yolo: bool = True, repeats: int = 5) -> pd.DataFrame:
    """Average processing time and FPS per method on 640x480 frames (CPU).

    IMPROVEMENT 14: every test is timed `repeats` times; the table gives the
    mean and the standard deviation of the time per frame.
    """
    video = make_test_video()
    cap = cv2.VideoCapture(str(video))
    frames = []
    while len(frames) < n_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    def loop(fn: Callable) -> Callable[[], None]:
        """Function that runs fn on every frame (timed by time_function)."""
        def run() -> None:
            """Process every frame once."""
            for f in frames:
                fn(f)
        return run

    from tracking import KalmanTracker
    tracker, ktracker = cd.CentroidTracker(), KalmanTracker()
    six = list(SCENE_COLOURS)
    tests = {
        "Classical: 1 colour": loop(lambda f: cd.detect_colours(f, colours=["red"])),
        "Classical: 6 colours": loop(lambda f: cd.detect_colours(f, colours=six)),
        "Classical: 6 colours + tracking + drawing": loop(lambda f: cd.process_frame(f, tracker, colours=six)),
        "Classical: + Kalman tracking + drawing": loop(lambda f: cd.process_frame(f, ktracker, colours=six)),
        "Classical: + enhancement": loop(lambda f: cd.detect_colours(enhance_for_detection(f), colours=six)),
        "Classical: improved (adaptive + clutter filter)": loop(
            lambda f: cd.detect_colours(f, colours=six, adaptive=True, clutter_filter=True)),
    }
    if include_yolo:
        from yolo_detection import DEFAULT_MODEL, FrameSkipper, export_onnx
        y640, y320 = get_yolo(640), get_yolo(320)
        tests.update({
            "YOLO11n 640 (no colour)": loop(lambda f: y640.detect(f, with_colour=False)),
            "YOLO11n 640 + K-Means": loop(lambda f: y640.detect(f)),
            "YOLO11n 320 + K-Means": loop(lambda f: y320.detect(f)),
        })
        try:  # IMPROVEMENT 9: same model through ONNX Runtime
            onnx640 = get_yolo(640, export_onnx(DEFAULT_MODEL, 640))
            tests["YOLO11n 640 ONNX + K-Means"] = loop(lambda f: onnx640.detect(f))
        except Exception as e:  # onnx / onnxruntime not installed
            log.warning("ONNX test skipped: %s", e)
        skip = FrameSkipper(y640.detect, 2)  # IMPROVEMENT 10
        tests["YOLO11n 640 + K-Means, every 2nd frame"] = loop(skip)
    rows = []
    for name, fn in tests.items():
        fn()  # warm-up (first ONNX / YOLO call is slower)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0 / len(frames))
        ms = float(np.mean(times))
        rows.append({"method": name, "ms_per_frame": ms, "ms_std": float(np.std(times, ddof=1)) if repeats > 1
                     else 0.0, "fps": 1000.0 / ms})
    return pd.DataFrame(rows)


# ===========================================================================
# Experiment 4: HSV vs RGB stability under brightness change
# ===========================================================================
def run_brightness_sweep(factors: list[float] | None = None) -> tuple[pd.DataFrame, str]:
    """Scale brightness of a scene and track one red object's channel means
    and how many of its pixels the RGB and HSV thresholds still accept."""
    factors = factors if factors is not None else np.round(np.arange(0.2, 2.01, 0.1), 2)
    img, gt = make_scene(3, n_objects=5)
    target = next(g for g in gt if g["colour"] == "red") if any(g["colour"] == "red" for g in gt) else gt[0]
    x, y, w, h = target["bbox"]
    # object pixels = inside its box AND close to its nominal colour
    bgr = np.array(SCENE_COLOURS[target["colour"]], np.int16)
    in_box = np.zeros(img.shape[:2], bool)
    in_box[y:y + h, x:x + w] = True
    obj_mask = in_box & (np.abs(img.astype(np.int16) - bgr).max(axis=2) < 50)
    rows = []
    for f in factors:
        im = cp.adjust_brightness(img, f)
        px = im[obj_mask]
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[obj_mask]
        lo, hi = np.clip(bgr - RGB_TOLERANCE, 0, 255), np.clip(bgr + RGB_TOLERANCE, 0, 255)
        rgb_ok = np.all((px >= lo) & (px <= hi), axis=1).mean()
        hsv_ok = (cd.colour_mask(cv2.cvtColor(im, cv2.COLOR_BGR2HSV), target["colour"])[obj_mask] > 0).mean()
        h = hsv[:, 0].astype(np.float32)
        h = np.where(h > 90, h - 180, h)  # unwrap red hue around 0 so the mean is meaningful
        rows.append({"brightness": f, "R": px[:, 2].mean(), "G": px[:, 1].mean(), "B": px[:, 0].mean(),
                     "H": h.mean(), "S": hsv[:, 1].mean(), "V": hsv[:, 2].mean(),
                     "rgb_detected_%": 100 * rgb_ok, "hsv_detected_%": 100 * hsv_ok})
    return pd.DataFrame(rows), target["colour"]


# ===========================================================================
# Report helpers
# ===========================================================================
# ===========================================================================
# UPGRADE CHECK: YOLOv8n (earlier model) against YOLO11n (current model)
# ---------------------------------------------------------------------------
# Same scenes, same settings, same K-Means colour step; only the network
# changes. Both the COCO models and the models fine-tuned on our shapes
# (same data, epochs and image size) are compared.
# ===========================================================================
def run_model_upgrade(n_images: int = 40, seed: int = 100, n_frames: int = 60,
                      repeats: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (f1, summary).

    f1      : one row per (condition, model) with precision, recall and F1
    summary : one row per model with parameters, ms per frame, FPS, mean F1 over
              the conditions and the number of objects found on the real photos
    """
    from config import CUSTOM_MODEL, DEFAULT_MODEL, OLD_CUSTOM_MODEL, OLD_MODEL
    models = {"YOLOv8n (COCO)": (OLD_MODEL, 640), "YOLO11n (COCO)": (DEFAULT_MODEL, 640),
              "YOLOv8n fine-tuned": (str(OLD_CUSTOM_MODEL), 416), "YOLO11n fine-tuned": (str(CUSTOM_MODEL), 416)}
    models = {k: v for k, v in models.items() if "fine-tuned" not in k or Path(v[0]).exists()}

    def method(path: str, size: int) -> Callable[[np.ndarray], list[dict]]:
        return lambda img: _yolo_boxes(get_yolo(size, path).detect(img))

    methods = {name: method(path, size) for name, (path, size) in models.items()}
    f1 = run_accuracy(n_images, methods, seed)[["condition", "method", "precision", "recall", "f1"]]

    frames = [make_scene(seed + i)[0] for i in range(10)]
    reals = list(_real_images().values())
    rows = []
    for name, (path, size) in models.items():
        det = get_yolo(size, path)
        for f in frames[:3]:  # warm-up
            det.detect(f)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for k in range(n_frames):
                det.detect(frames[k % len(frames)])
            times.append((time.perf_counter() - t0) / n_frames * 1000)
        params = sum(p.numel() for p in det.model.model.parameters()) / 1e6
        ms = float(np.mean(times))
        rows.append({"model": name, "parameters_M": params, "input_px": size, "ms_per_frame": ms,
                     "fps": 1000 / ms, "mean_f1": float(f1[f1["method"] == name]["f1"].mean()),
                     "real_photo_objects": sum(len(det.detect(im)) for im in reals) if "COCO" in name else np.nan})
    return f1, pd.DataFrame(rows)


def df_to_markdown(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    """Minimal DataFrame -> markdown table (no extra dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v)
                 else ("-" if isinstance(v, float) else str(v)) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_condition_examples(seed: int = 105) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """One scene under every condition, with HSV detections drawn (for a figure)."""
    out = []
    base, _ = make_scene(seed)
    for cond, fn in CONDITIONS.items():
        im = fn(base, np.random.default_rng(seed))
        out.append((cond, im, cd.draw_detections(im, detect_hsv(im), show_counts=False)))
    im, _ = make_scene(seed, clutter=True)
    out.append(("cluttered background", im, cd.draw_detections(im, detect_hsv(im), show_counts=False)))
    return out
