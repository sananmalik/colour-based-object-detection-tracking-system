"""
classical_detection.py
----------------------
PART 2A - Classical DIP colour-based object detection & tracking.

Pipeline (each step is a separate function so it can be shown in the GUI):

    BGR frame
      -> Gaussian blur                      (remove noise)
      -> BGR to HSV                         (separate colour from brightness)
      -> inRange thresholding per colour    (binary mask)
      -> morphology: opening + closing      (remove specks, fill holes)
      -> findContours + area filter         (one contour per object)
      -> bounding box, centroid (moments), shape (approxPolyDP)
      -> label "Red Circle", count per colour
      -> centroid tracker + motion trail    (video / webcam)

Run directly for the desktop (OpenCV window) tools:
    python classical_detection.py --tune               # HSV trackbar tuner (webcam)
    python classical_detection.py --tune --image x.jpg # tuner on a photo
    python classical_detection.py --track              # live tracking on webcam
    python classical_detection.py --track --video v.mp4
"""

import argparse
from collections import OrderedDict, deque

import cv2
import numpy as np

from utils import DRAW_COLOURS, FPSCounter, load_image

# ===========================================================================
# Default HSV ranges (OpenCV: H 0-179, S 0-255, V 0-255)
# ---------------------------------------------------------------------------
# Each colour is a list of (lower, upper) ranges. RED needs TWO ranges because
# red hue sits at both ends of the hue circle (near 0 and near 179).
# S_min / V_min reject grayish and very dark pixels (hue is unreliable there).
# ===========================================================================
COLOUR_RANGES = {
    "red":    [((0, 100, 70), (9, 255, 255)), ((170, 100, 70), (179, 255, 255))],
    "orange": [((10, 100, 100), (21, 255, 255))],
    "yellow": [((22, 90, 100), (34, 255, 255))],
    "green":  [((35, 70, 50), (85, 255, 255))],
    "blue":   [((95, 100, 50), (128, 255, 255))],
    "purple": [((129, 60, 50), (160, 255, 255))],
}


# ===========================================================================
# Step 1-3: pre-processing and thresholding
# ===========================================================================
def preprocess(img_bgr, blur_ksize=5):
    """Gaussian blur (reduces noise that would create small false blobs) then HSV."""
    if blur_ksize and blur_ksize > 1:
        k = blur_ksize if blur_ksize % 2 else blur_ksize + 1
        img_bgr = cv2.GaussianBlur(img_bgr, (k, k), 0)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)


def threshold_hsv(hsv, lower, upper):
    """Binary mask: 255 where lower <= pixel <= upper (in all 3 channels).

    If lower hue > upper hue (e.g. 170 -> 10) the range 'wraps around' the
    hue circle, so we OR two ranges together. This makes red easy to select
    with a single pair of sliders.
    """
    lower, upper = np.array(lower, np.uint8), np.array(upper, np.uint8)
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv, lower, upper)
    lo1, up1 = lower.copy(), upper.copy()
    up1[0] = 179
    lo2, up2 = lower.copy(), upper.copy()
    lo2[0] = 0
    return cv2.inRange(hsv, lo1, up1) | cv2.inRange(hsv, lo2, up2)


def colour_mask(hsv, colour, s_min=None, v_min=None):
    """Mask for a named colour, optionally overriding the S/V minimums
    (raising V_min helps in bright light, lowering it in dim light)."""
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, up in COLOUR_RANGES[colour]:
        lo = list(lo)
        if s_min is not None:
            lo[1] = s_min
        if v_min is not None:
            lo[2] = v_min
        mask |= threshold_hsv(hsv, lo, up)
    return mask


# ===========================================================================
# Step 4: morphology
# ===========================================================================
MORPH_OPS = {
    "erosion": None, "dilation": None,      # handled separately (cv2.erode/dilate)
    "opening": cv2.MORPH_OPEN, "closing": cv2.MORPH_CLOSE,
    "gradient": cv2.MORPH_GRADIENT,
}


def morph(mask, op="opening", ksize=5, iterations=1, shape="ellipse"):
    """Apply ONE morphological operation.

    erosion  : a pixel stays white only if the whole kernel fits in white ->
               objects shrink, small specks disappear.
    dilation : a pixel becomes white if ANY kernel pixel is white ->
               objects grow, small holes/gaps fill.
    opening  : erosion then dilation  -> removes small noise, keeps object size.
    closing  : dilation then erosion  -> fills small holes, keeps object size.
    gradient : dilation - erosion     -> object outline.
    """
    shapes = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}
    kernel = cv2.getStructuringElement(shapes[shape], (ksize, ksize))
    if op == "erosion":
        return cv2.erode(mask, kernel, iterations=iterations)
    if op == "dilation":
        return cv2.dilate(mask, kernel, iterations=iterations)
    return cv2.morphologyEx(mask, MORPH_OPS[op], kernel, iterations=iterations)


def clean_mask(mask, ksize=5, open_iter=1, close_iter=2):
    """Standard cleaning used by the detector: opening (remove specks),
    then closing (fill holes caused by highlights/reflections)."""
    if ksize <= 1:
        return mask
    mask = morph(mask, "opening", ksize, open_iter)
    return morph(mask, "closing", ksize, close_iter)


# ===========================================================================
# Step 5: contours, centroid, shape
# ===========================================================================
def classify_shape(contour):
    """Classify a contour as triangle / square / rectangle / pentagon / circle.

    approxPolyDP (Douglas-Peucker) simplifies the outline to a polygon whose
    edges deviate at most epsilon = 4 % of the perimeter from the original.
    The number of vertices tells us the shape. Circularity = 4*pi*A / P^2 is
    1.0 for a perfect circle and lower for anything else.
    """
    peri = cv2.arcLength(contour, True)
    if peri == 0:
        return "unknown"
    approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
    n = len(approx)
    circularity = 4 * np.pi * cv2.contourArea(contour) / (peri * peri)
    if n == 3:
        return "triangle"
    if n == 4:
        x, y, w, h = cv2.boundingRect(approx)
        ar = w / float(h)
        return "square" if 0.85 <= ar <= 1.15 else "rectangle"
    if n == 5 and circularity < 0.85:
        return "pentagon"
    if circularity > 0.80:
        return "circle"
    return "polygon"


def find_objects(mask, min_area=500, max_area=None):
    """Find external contours in a binary mask and describe each object.

    Returns a list of dicts: contour, bbox (x, y, w, h), area, centroid (cx, cy),
    shape. Contours smaller than min_area are treated as noise and dropped.
    The centroid uses image moments:  cx = M10 / M00,  cy = M01 / M00.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or (max_area and area > max_area):
            continue
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
        objects.append({
            "contour": c, "bbox": cv2.boundingRect(c), "area": float(area),
            "centroid": (cx, cy), "shape": classify_shape(c),
        })
    return objects


# ===========================================================================
# Full detector
# ===========================================================================
def detect_colours(img_bgr, colours=None, s_min=None, v_min=None, blur_ksize=5,
                   morph_ksize=5, min_area=500):
    """Detect objects of every requested colour.

    Returns (detections, masks):
      detections : list of dicts (find_objects fields + "colour" + "label")
      masks      : {colour: cleaned binary mask}  (for visualisation)
    """
    colours = colours or list(COLOUR_RANGES)
    hsv = preprocess(img_bgr, blur_ksize)
    detections, masks = [], {}
    for colour in colours:
        mask = clean_mask(colour_mask(hsv, colour, s_min, v_min), morph_ksize)
        masks[colour] = mask
        for obj in find_objects(mask, min_area):
            obj["colour"] = colour
            obj["label"] = f"{colour.capitalize()} {obj['shape'].capitalize()}"
            detections.append(obj)
    return detections, masks


def detect_custom_range(img_bgr, lower, upper, blur_ksize=5, morph_ksize=5, min_area=500):
    """Detection with a user-chosen HSV range (used by the sliders/trackbars).
    Returns (detections, raw_mask, cleaned_mask)."""
    hsv = preprocess(img_bgr, blur_ksize)
    raw = threshold_hsv(hsv, lower, upper)
    cleaned = clean_mask(raw, morph_ksize)
    dets = find_objects(cleaned, min_area)
    for d in dets:
        d["colour"] = "custom"
        d["label"] = d["shape"].capitalize()
    return dets, raw, cleaned


def count_by_colour(detections):
    """{'red': 2, 'blue': 1, ...} sorted by colour name."""
    counts = {}
    for d in detections:
        counts[d["colour"]] = counts.get(d["colour"], 0) + 1
    return dict(sorted(counts.items()))


# ===========================================================================
# Drawing
# ===========================================================================
def draw_detections(img_bgr, detections, show_contour=True, show_counts=True, fps=None):
    """Draw boxes, contours, centroids, labels and a count panel. Returns a copy."""
    out = img_bgr.copy()
    for d in detections:
        col = DRAW_COLOURS.get(d["colour"], (255, 255, 255))
        x, y, w, h = d["bbox"]
        if show_contour:
            cv2.drawContours(out, [d["contour"]], -1, col, 2)
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 1)
        cv2.circle(out, d["centroid"], 4, (255, 255, 255), -1)
        cv2.circle(out, d["centroid"], 4, (0, 0, 0), 1)
        _label(out, d["label"], (x, y - 6), col)
    if show_counts:
        counts = count_by_colour(detections)
        lines = [f"Total: {len(detections)}"] + [f"{k}: {v}" for k, v in counts.items()]
        if fps is not None:
            lines.insert(0, f"FPS: {fps:.1f}")
        _panel(out, lines)
    return out


def _label(img, text, org, colour):
    """Text with a filled background so it is readable on any image."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x, y = org
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + base - 2), colour, -1)
    text_col = (0, 0, 0) if sum(colour) > 380 else (255, 255, 255)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_col, 1, cv2.LINE_AA)


def _panel(img, lines):
    """Semi-transparent info panel in the bottom-left corner."""
    h = 20 * len(lines) + 10
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for t in lines) + 16
    top = img.shape[0] - h - 5
    overlay = img.copy()
    cv2.rectangle(overlay, (5, top), (5 + w, top + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (13, top + 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)


# ===========================================================================
# Tracking: centroid tracker with motion trails
# ===========================================================================
class CentroidTracker:
    """Very simple multi-object tracker.

    Each frame we match new detections to existing tracks by the SMALLEST
    centroid distance (greedy nearest-neighbour), only matching objects of
    the same colour and closer than max_distance pixels. Unmatched detections
    start new tracks; tracks unseen for max_missing frames are deleted.
    Every track keeps a deque of its last trail_length centroids -> trail.
    """

    def __init__(self, max_distance=80, max_missing=10, trail_length=40):
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.trail_length = trail_length
        self.next_id = 0
        self.tracks = OrderedDict()   # id -> {"centroid","colour","missing","trail"}

    def update(self, detections):
        """Match detections to tracks; adds d["track_id"] to each detection."""
        unmatched = set(range(len(detections)))
        pairs = []
        for tid, t in self.tracks.items():
            for j, d in enumerate(detections):
                if d["colour"] != t["colour"]:
                    continue
                dist = np.hypot(t["centroid"][0] - d["centroid"][0], t["centroid"][1] - d["centroid"][1])
                if dist <= self.max_distance:
                    pairs.append((dist, tid, j))
        used_tracks = set()
        for dist, tid, j in sorted(pairs):
            if tid in used_tracks or j not in unmatched:
                continue
            used_tracks.add(tid)
            unmatched.discard(j)
            t = self.tracks[tid]
            t["centroid"] = detections[j]["centroid"]
            t["missing"] = 0
            t["trail"].append(t["centroid"])
            detections[j]["track_id"] = tid
        for tid in list(self.tracks):
            if tid not in used_tracks:
                self.tracks[tid]["missing"] += 1
                if self.tracks[tid]["missing"] > self.max_missing:
                    del self.tracks[tid]
        for j in unmatched:
            d = detections[j]
            self.tracks[self.next_id] = {"centroid": d["centroid"], "colour": d["colour"], "missing": 0,
                                         "trail": deque([d["centroid"]], maxlen=self.trail_length)}
            d["track_id"] = self.next_id
            self.next_id += 1
        return detections

    def draw_trails(self, img):
        """Draw each track's trail; older points are thinner."""
        for tid, t in self.tracks.items():
            col = DRAW_COLOURS.get(t["colour"], (255, 255, 255))
            pts = list(t["trail"])
            for i in range(1, len(pts)):
                thickness = max(1, int(5 * i / len(pts)))
                cv2.line(img, pts[i - 1], pts[i], col, thickness, cv2.LINE_AA)
            if t["missing"] == 0:
                org = (t["centroid"][0] + 8, t["centroid"][1] + 18)
                cv2.putText(img, f"ID {tid}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, f"ID {tid}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                            cv2.LINE_AA)
        return img


def process_frame(frame, tracker=None, fps=None, **detect_kwargs):
    """Detect + (optionally) track + draw on one video frame.
    Returns (annotated_frame, detections)."""
    dets, _ = detect_colours(frame, **detect_kwargs)
    if tracker is not None:
        tracker.update(dets)
    out = draw_detections(frame, dets, fps=fps)
    if tracker is not None:
        tracker.draw_trails(out)
    return out, dets


# ===========================================================================
# Desktop tools (OpenCV windows) - need a display; the Streamlit app has
# slider equivalents for these.
# ===========================================================================
def run_trackbar_tuner(image_path=None, camera_index=0):
    """Interactive HSV range picker with OpenCV trackbars.

    Move the sliders until only your object is white in the mask.
    Keys: 'p' print current range, 'q'/ESC quit.
    """
    win = "HSV Tuner"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    defaults = {"H min": 0, "H max": 179, "S min": 100, "S max": 255, "V min": 70, "V max": 255,
                "Kernel": 5, "Min area": 500}
    maxima = {"H min": 179, "H max": 179, "S min": 255, "S max": 255, "V min": 255, "V max": 255,
              "Kernel": 21, "Min area": 5000}
    for name, val in defaults.items():
        cv2.createTrackbar(name, win, val, maxima[name], lambda _: None)

    cap = None if image_path else cv2.VideoCapture(camera_index)
    still = load_image(image_path) if image_path else None
    if cap is not None and not cap.isOpened():
        raise SystemExit("Could not open webcam. Use --image <path> instead.")
    print("Adjust sliders. 'p' = print range, 'q' = quit.")
    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            frame = still.copy()
        g = {n: cv2.getTrackbarPos(n, win) for n in defaults}
        lower = (g["H min"], g["S min"], g["V min"])
        upper = (g["H max"], g["S max"], g["V max"])
        dets, raw, cleaned = detect_custom_range(frame, lower, upper, morph_ksize=max(1, g["Kernel"]),
                                                 min_area=g["Min area"])
        result = draw_detections(frame, dets)
        masked = cv2.bitwise_and(frame, frame, mask=cleaned)
        top = np.hstack([result, masked])
        bottom = np.hstack([cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)])
        cv2.imshow(win, cv2.resize(np.vstack([top, bottom]), None, fx=0.6, fy=0.6))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("p"):
            print(f"lower={lower}, upper={upper}")
        elif key in (ord("q"), 27):
            break
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


def run_live_tracking(source=0, colours=None, save_path=None):
    """Real-time detection + tracking with motion trails on webcam or a video.
    Keys: 'q'/ESC quit, 'c' clear trails."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source}")
    tracker, fps = CentroidTracker(), FPSCounter()
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out, _ = process_frame(frame, tracker, fps=fps.tick(), colours=colours)
        if save_path:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
            writer.write(out)
        cv2.imshow("Colour tracking (q = quit, c = clear trails)", out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c"):
            tracker = CentroidTracker()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Classical colour detection tools")
    ap.add_argument("--tune", action="store_true", help="open the HSV trackbar tuner")
    ap.add_argument("--track", action="store_true", help="live detection + tracking")
    ap.add_argument("--image", help="image for the tuner (default: webcam)")
    ap.add_argument("--video", help="video file for tracking (default: webcam)")
    ap.add_argument("--save", help="save the tracking output video to this path")
    args = ap.parse_args()
    if args.tune:
        run_trackbar_tuner(args.image)
    elif args.track:
        run_live_tracking(args.video if args.video else 0, save_path=args.save)
    else:
        ap.print_help()
