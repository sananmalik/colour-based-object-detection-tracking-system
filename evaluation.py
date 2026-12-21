"""
evaluation.py
-------------
PART 3 - Comparison and evaluation of the classical and YOLO approaches.

Experiments
  1. ACCURACY under different conditions (synthetic scenes with ground truth)
     Methods: RGB thresholding (baseline), HSV thresholding (ours),
              HSV + enhancement (Gray-World + CLAHE from Part 1), YOLOv8n + K-Means
     Conditions: normal, low light, bright light, shadow, warm colour cast,
                 noise, cluttered background
     Metrics: precision, recall, F1 (IoU >= 0.5 AND correct colour), shape accuracy
  2. ROBUSTNESS on REAL photos (no hand-made ground truth): each method's own
     detections on the normal image are the reference; we measure how many it
     still finds (and with the same colour) when lighting changes.
  3. SPEED (FPS) of every method on 640x480 frames, CPU only.
  4. HSV vs RGB STABILITY: how R,G,B and H,S,V of an object change with brightness.

Run the experiments with:  python run_part3_demo.py   (writes CSVs, tables, charts
                                                     to outputs/part3/)
"""


import cv2
import numpy as np
import pandas as pd

import classical_detection as cd
import colour_processing as cp
from utils import OUTPUT_DIR, SAMPLE_DIR, load_image, make_test_video, time_function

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
def _clutter_background(h, w, rng):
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


def make_scene(seed, width=640, height=480, n_objects=None, clutter=False):
    """Random scene of coloured shapes. Returns (image, ground_truth_list).

    Each ground-truth item: {"bbox": (x, y, w, h), "colour": str, "shape": str}.
    Objects get slight shading and hue jitter so they are not perfectly flat.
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
        # shading: brightness varies +-15 % from top to bottom of the object
        shade = np.linspace(1.12, 0.88, height)[:, None, None]
        obj = np.clip(np.full_like(img, SCENE_COLOURS[colour], dtype=np.float32) * shade, 0, 255).astype(np.uint8)
        img[mask > 0] = obj[mask > 0]
        gt.append({"bbox": cv2.boundingRect(mask), "colour": colour, "shape": shape})
        placed.append((cx, cy, size))
    return img, gt


# ===========================================================================
# 2. Test conditions (each takes an image and a random generator)
# ===========================================================================
def _shadow(img, rng):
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


def detect_rgb(img):
    """BASELINE: threshold directly in RGB/BGR space - nominal colour +- tolerance."""
    dets = []
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    for colour, bgr in SCENE_COLOURS.items():
        lo = np.clip(np.array(bgr) - RGB_TOLERANCE, 0, 255).astype(np.uint8)
        hi = np.clip(np.array(bgr) + RGB_TOLERANCE, 0, 255).astype(np.uint8)
        mask = cd.clean_mask(cv2.inRange(blurred, lo, hi), 5)
        for o in cd.find_objects(mask, 500):
            o["colour"] = colour
            dets.append(o)
    return dets


def detect_hsv(img):
    """OUR CLASSICAL METHOD: HSV thresholding + morphology + contours."""
    return cd.detect_colours(img, colours=list(SCENE_COLOURS))[0]


def enhance_for_detection(img):
    """Part-1 enhancement before detection: Gray-World WB, then CLAHE on L."""
    return cp.clahe_on_lab(cp.gray_world_white_balance(img), clip_limit=3.0, tile_grid=8)


def detect_hsv_enhanced(img):
    """HSV detection on the enhanced image (links Part 1 to Part 2)."""
    return detect_hsv(enhance_for_detection(img))


_YOLO = {}


def get_yolo(imgsz=640):
    """Load YOLO once and reuse it (loading takes ~1 s)."""
    if imgsz not in _YOLO:
        from yolo_detection import YOLODetector
        _YOLO[imgsz] = YOLODetector(conf=0.35, imgsz=imgsz)
    return _YOLO[imgsz]


def detect_yolo(img):
    """YOLOv8n + K-Means colour, converted to (x, y, w, h) boxes."""
    out = []
    for d in get_yolo().detect(img):
        x1, y1, x2, y2 = d["bbox"]
        out.append({"bbox": (x1, y1, x2 - x1, y2 - y1), "colour": d["colour"],
                    "class_name": d["class_name"], "conf": d["conf"]})
    return out


METHODS = {
    "RGB threshold": detect_rgb,
    "HSV threshold": detect_hsv,
    "HSV + enhancement": detect_hsv_enhanced,
    "YOLOv8n + K-Means": detect_yolo,
}


# ===========================================================================
# 4. Matching and metrics
# ===========================================================================
def iou(a, b):
    """Intersection over Union of two (x, y, w, h) boxes."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(dets, gts, iou_thr=0.5, check_colour=True, key="colour"):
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


def prf(tp, fp, fn):
    """Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = harmonic mean."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# ===========================================================================
# Experiment 1: accuracy on synthetic scenes
# ===========================================================================
def run_accuracy(n_images=30, methods=None, seed=100):
    """Returns a DataFrame with one row per (condition, method)."""
    methods = methods or METHODS
    conditions = list(CONDITIONS) + ["cluttered background"]
    rows = []
    for cond in conditions:
        totals = {m: dict(tp=0, fp=0, fn=0, shape_ok=0, dets=0) for m in methods}
        n_gt = 0
        for k in range(n_images):
            rng = np.random.default_rng(seed + k)
            if cond == "cluttered background":
                img, gt = make_scene(seed + k, clutter=True)
            else:
                img, gt = make_scene(seed + k)
                img = CONDITIONS[cond](img, rng)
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
        for name, t in totals.items():
            p, r, f = prf(t["tp"], t["fp"], t["fn"])
            rows.append({"condition": cond, "method": name, "precision": p, "recall": r, "f1": f,
                         "tp": t["tp"], "fp": t["fp"], "fn": t["fn"],
                         "detections_per_image": t["dets"] / n_images, "gt_per_image": n_gt / n_images,
                         "shape_accuracy": (t["shape_ok"] / t["tp"]) if t["tp"] and name != "YOLOv8n + K-Means"
                         else np.nan})
    return pd.DataFrame(rows)


# ===========================================================================
# Experiment 2: robustness on real photos (self-consistency)
# ===========================================================================
REAL_IMAGES = ["bus.jpg", "zidane.jpg", "fruits.jpg"]


def _real_images():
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


def _classical_real(img):
    return cd.detect_colours(img, min_area=1500)[0]


def _classical_real_enh(img):
    return cd.detect_colours(enhance_for_detection(img), min_area=1500)[0]


def run_real_robustness(seed=7):
    """For each method, detections on the NORMAL photo are the reference.
    'kept' = % of reference objects still found (IoU >= 0.5) under a condition;
    'same colour' = % of those that also keep the same colour name."""
    methods = {"HSV threshold": _classical_real, "HSV + enhancement": _classical_real_enh,
               "YOLOv8n + K-Means": detect_yolo}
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
# Experiment 3: speed
# ===========================================================================
def run_fps(n_frames=60, include_yolo=True):
    """Average processing time and FPS per method on 640x480 frames (CPU)."""
    video = make_test_video()
    cap = cv2.VideoCapture(str(video))
    frames = []
    while len(frames) < n_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    def loop(fn):
        def run():
            for f in frames:
                fn(f)
        return run

    tracker = cd.CentroidTracker()
    tests = {
        "Classical: 1 colour": loop(lambda f: cd.detect_colours(f, colours=["red"])),
        "Classical: 6 colours": loop(lambda f: cd.detect_colours(f)),
        "Classical: 6 colours + tracking + drawing": loop(lambda f: cd.process_frame(f, tracker)),
        "Classical: + enhancement": loop(lambda f: cd.detect_colours(enhance_for_detection(f))),
    }
    if include_yolo:
        y640, y320 = get_yolo(640), get_yolo(320)
        tests.update({
            "YOLOv8n 640 (no colour)": loop(lambda f: y640.detect(f, with_colour=False)),
            "YOLOv8n 640 + K-Means": loop(lambda f: y640.detect(f)),
            "YOLOv8n 320 + K-Means": loop(lambda f: y320.detect(f)),
        })
    rows = []
    for name, fn in tests.items():
        _, ms = time_function(fn, repeats=1)
        per_frame = ms / len(frames)
        rows.append({"method": name, "ms_per_frame": per_frame, "fps": 1000.0 / per_frame})
    return pd.DataFrame(rows)


# ===========================================================================
# Experiment 4: HSV vs RGB stability under brightness change
# ===========================================================================
def run_brightness_sweep(factors=None):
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
def df_to_markdown(df, floatfmt="{:.2f}"):
    """Minimal DataFrame -> markdown table (no extra dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v)
                 else ("-" if isinstance(v, float) else str(v)) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_condition_examples(seed=105):
    """One scene under every condition, with HSV detections drawn (for a figure)."""
    out = []
    base, _ = make_scene(seed)
    for cond, fn in CONDITIONS.items():
        im = fn(base, np.random.default_rng(seed))
        out.append((cond, im, cd.draw_detections(im, detect_hsv(im), show_counts=False)))
    im, _ = make_scene(seed, clutter=True)
    out.append(("cluttered background", im, cd.draw_detections(im, detect_hsv(im), show_counts=False)))
    return out
