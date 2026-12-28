"""
yolo_detection.py
-----------------
PART 2B - Deep-learning detection (YOLO11n) + dominant colour with K-Means.

  1. YOLO11n (nano, 2.6 M parameters, pre-trained on the 80 COCO classes)
     finds objects and gives  class name + confidence + bounding box.
  2. For every box, K-Means clustering groups the box's pixels into k colour
     clusters; the biggest (chromatic) cluster is the object's dominant
     colour -> label like "Red Car", "Blue Bottle".
  3. Detections can be filtered by colour ("show only red objects") and by class.

Runs on CPU. The first run downloads yolo11n.pt (~6 MB) automatically.

Improvements added later:
  - colour naming in CIELAB (naming="lab", improvement 5)
  - a model fine-tuned on our coloured shapes (models/yolo11n_shapes.pt, improvement 4)
  - ByteTrack tracking through Ultralytics (track(), improvement 7)
  - ONNX export for faster CPU inference (export_onnx(), improvement 9)
  - running the detector only on every N-th frame (FrameSkipper, improvement 10)

Command line:
    python yolo_detection.py --image sample_images/bus.jpg
    python yolo_detection.py --image photo.jpg --only red blue
    python yolo_detection.py --video 0                 # webcam
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from config import CUSTOM_MODEL, DEFAULT_MODEL, KMEANS_K, MODEL_DIR, OUTPUT_DIR, YOLO_CONF, YOLO_IMGSZ
from utils import (DRAW_COLOURS, FPSCounter, ThreadedCapture, bgr_to_colour_name, load_image, read_frame,
                   setup_logging)

log = logging.getLogger(__name__)
TRACK_LOW_CONF = 0.1  # track_low_thresh in Ultralytics' bytetrack.yaml
MODELS = {"YOLO11n (COCO, 80 classes)": DEFAULT_MODEL, "YOLO11n fine-tuned on shapes": str(CUSTOM_MODEL)}


def available_models() -> dict[str, str]:
    """Model choices for the GUI; the fine-tuned model only if its weights exist."""
    return {k: v for k, v in MODELS.items() if v == DEFAULT_MODEL or Path(v).exists()}


# ===========================================================================
# K-Means (implemented from scratch with NumPy) + dominant colour
# ===========================================================================
def _squared_distances(pixels: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance of every pixel to every centre: shape (N, k).

    Uses |p - c|^2 = |p|^2 - 2 p.c + |c|^2, so the middle term is one matrix
    product (fast) instead of an (N, k, 3) temporary array. The square root
    is not needed: the nearest centre is the same either way.
    """
    p2 = (pixels ** 2).sum(axis=1)[:, None]
    c2 = (centres ** 2).sum(axis=1)[None, :]
    return np.maximum(p2 - 2 * pixels @ centres.T + c2, 0)  # tiny negatives from rounding -> 0


def _kmeans_pp_init(pixels: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ starting centres (explained in kmeans_numpy)."""
    centres = [pixels[rng.integers(len(pixels))]]
    for _ in range(1, k):
        d2 = _squared_distances(pixels, np.array(centres)).min(axis=1)
        p = d2 / d2.sum() if d2.sum() > 0 else None  # all pixels identical: any pixel will do
        centres.append(pixels[rng.choice(len(pixels), p=p)])
    return np.array(centres, dtype=np.float32)


def kmeans_numpy(pixels: np.ndarray, k: int = KMEANS_K, max_iter: int = 20, tol: float = 0.5,
                 seed: int = 0, attempts: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K-Means clustering written with NumPy only.

    pixels   : (N, 3) float array (one row per pixel)
    Steps    : 1) pick k starting centres with k-means++ (spread out, see below)
               2) assign every pixel to its nearest centre (Euclidean distance)
               3) move each centre to the mean of its pixels
               4) repeat 2-3 until centres move less than `tol`
    attempts : K-Means can get stuck with a bad random start (two real clusters
               merged, one split in half). So we run it `attempts` times from
               different starts and keep the result with the smallest total
               squared distance ("inertia"). cv2.kmeans does the same.
    k-means++ : the first centre is a random pixel; every next centre is a
               random pixel chosen with probability proportional to its squared
               distance from the nearest centre so far, so the starting centres
               are spread over different colours instead of falling in one cluster.
    Returns (centres (k, 3), labels (N,), counts (k,))
    """
    rng = np.random.default_rng(seed)
    k = min(k, len(pixels))
    best = None
    for _ in range(attempts):
        centres = _kmeans_pp_init(pixels, k, rng)
        for _ in range(max_iter):
            labels = _squared_distances(pixels, centres).argmin(axis=1)  # nearest centre of every pixel
            # mean of each cluster: per-cluster sums (bincount with weights) / per-cluster counts
            counts = np.bincount(labels, minlength=k)
            sums = np.stack([np.bincount(labels, weights=pixels[:, c], minlength=k) for c in range(pixels.shape[1])],
                            axis=1)
            new = np.where(counts[:, None] > 0, sums / np.maximum(counts, 1)[:, None], centres).astype(np.float32)
            shift = np.abs(new - centres).max()
            centres = new
            if shift < tol:
                break
        dist = _squared_distances(pixels, centres)
        labels = dist.argmin(axis=1)
        inertia = float(dist.min(axis=1).sum())
        if best is None or inertia < best[0]:
            best = (inertia, centres, labels)
    _, centres, labels = best
    counts = np.bincount(labels, minlength=k)
    return centres, labels, counts


def kmeans_opencv(pixels: np.ndarray, k: int = KMEANS_K) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same clustering with OpenCV's optimised cv2.kmeans (for comparison)."""
    k = min(k, len(pixels))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centres = cv2.kmeans(pixels.astype(np.float32), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    return centres, labels, np.bincount(labels, minlength=k)


def dominant_colour(img_bgr: np.ndarray, bbox: tuple, k: int = KMEANS_K, inner: float = 0.6, sample_size: int = 40,
                    prefer_chromatic: bool = True, method: str = "numpy", naming: str = "hsv") -> dict:
    """Dominant colour of the region inside bbox (K-Means on the CIELAB pixels).

    - inner      : keep only the central `inner` fraction of the box, because
                   box corners usually contain background.
    - sample_size: crop is resized to sample_size x sample_size (1600 pixels)
                   so K-Means stays fast on CPU.
    - prefer_chromatic: if the biggest cluster is white/gray/black (e.g. a
                   window or tyre) but a coloured cluster has >= 25 % of the
                   pixels, report the coloured one ("Red Car", not "Gray Car").
    - naming     : "hsv" (hue bands) or "lab" (nearest CIELAB reference, improvement 5)
    Returns dict: name, bgr, share (fraction of pixels), palette (all clusters).
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    w, h = x2 - x1, y2 - y1
    mx, my = int(w * (1 - inner) / 2), int(h * (1 - inner) / 2)
    crop = img_bgr[max(y1 + my, 0):max(y2 - my, 0), max(x1 + mx, 0):max(x2 - mx, 0)]
    if crop.size == 0:
        return {"name": "unknown", "bgr": (128, 128, 128), "share": 0.0, "palette": []}
    crop = cv2.resize(crop, (sample_size, sample_size), interpolation=cv2.INTER_AREA)
    # Cluster in CIELAB, not BGR: in LAB, equal distances look like equal colour
    # differences, so a shaded and a lit part of the same red surface end up in
    # one cluster instead of being split by brightness.
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3).astype(np.float32)

    cluster = kmeans_numpy if method == "numpy" else kmeans_opencv
    centres, _, counts = cluster(pixels, k)
    # back to BGR for drawing and naming
    centres_bgr = cv2.cvtColor(np.clip(centres, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2BGR)[0]
    order = np.argsort(-counts)
    total = counts.sum()
    palette = [{"bgr": tuple(int(c) for c in centres_bgr[i]), "share": counts[i] / total,
                "name": bgr_to_colour_name(centres_bgr[i], naming)} for i in order if counts[i] > 0]

    best = palette[0]
    if prefer_chromatic and best["name"] in ("white", "gray", "black"):
        for p in palette[1:]:
            if p["name"] not in ("white", "gray", "black") and p["share"] >= 0.25:
                best = p
                break
    return {"name": best["name"], "bgr": best["bgr"], "share": float(best["share"]), "palette": palette}


# ===========================================================================
# YOLO detector
# ===========================================================================
class YOLODetector:
    """Thin wrapper around Ultralytics YOLO11 that adds colour labels.

    model_path : "yolo11n.pt" (COCO), models/yolo11n_shapes.pt (fine-tuned) or an exported .onnx file
    naming     : "hsv" or "lab" colour naming
    """

    def __init__(self, model_path: str = DEFAULT_MODEL, conf: float = YOLO_CONF, imgsz: int = YOLO_IMGSZ,
                 naming: str = "hsv"):
        from ultralytics import YOLO  # imported here so other modules work without it
        self.model_path = str(model_path)
        self.model = YOLO(self.model_path, task="detect")
        self.conf = conf
        self.imgsz = imgsz
        self.naming = naming
        self.class_names = self.model.names  # {0: 'person', 1: 'bicycle', ...}
        self._confirmed: set[int] = set()    # track ids that were seen with conf >= self.conf

    def _to_dets(self, res: object, img_bgr: np.ndarray, with_colour: bool, k: int,
                 timings: dict | None = None) -> list[dict]:
        """Turn an Ultralytics result into our detection dicts (adds the K-Means colour)."""
        t0 = time.perf_counter()
        dets = []
        ids = res.boxes.id.int().tolist() if res.boxes.id is not None else [None] * len(res.boxes)
        for box, tid in zip(res.boxes, ids):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_name = self.class_names[int(box.cls[0])]
            d = {"class_name": cls_name, "conf": float(box.conf[0]),
                 "bbox": (int(x1), int(y1), int(x2), int(y2)), "box_format": "xyxy",
                 "centroid": (int((x1 + x2) / 2), int((y1 + y2) / 2))}
            if tid is not None:
                d["track_id"] = int(tid)
            if with_colour:
                dc = dominant_colour(img_bgr, d["bbox"], k=k, naming=self.naming)
                d.update(colour=dc["name"], colour_bgr=dc["bgr"], colour_share=dc["share"],
                         palette=dc["palette"], label=f"{dc['name'].capitalize()} {cls_name.capitalize()}")
            else:
                d["label"] = cls_name.capitalize()
            dets.append(d)
        if timings is not None:  # Ultralytics measures its own three stages in res.speed (ms)
            timings.update({"Pre-processing (resize, normalise)": res.speed["preprocess"],
                            "Network (inference)": res.speed["inference"],
                            "Post-processing (NMS)": res.speed["postprocess"],
                            "K-Means colour": (time.perf_counter() - t0) * 1000})
        return dets

    def detect(self, img_bgr: np.ndarray, with_colour: bool = True, k: int = KMEANS_K,
               classes: list[int] | None = None, timings: dict | None = None) -> list[dict]:
        """Run YOLO on one BGR image.

        Returns a list of dicts: class_name, conf, bbox (x1, y1, x2, y2),
        centroid, and (if with_colour) colour, colour_bgr, colour_share, label.
        timings: optional dict that receives the time of each stage in ms.
        """
        res = self.model.predict(img_bgr, conf=self.conf, imgsz=self.imgsz, device="cpu",
                                 classes=classes, verbose=False)[0]
        return self._to_dets(res, img_bgr, with_colour, k, timings)

    def track(self, img_bgr: np.ndarray, with_colour: bool = True, k: int = KMEANS_K,
              classes: list[int] | None = None, tracker: str = "bytetrack.yaml") -> list[dict]:
        """Improvement 7: detection + ByteTrack (Ultralytics' built-in tracker).

        ByteTrack predicts every track with a Kalman filter and associates boxes
        by IoU in two rounds: first the confident detections, then the
        LOW-confidence ones, which recovers objects that are partly hidden.
        So the network must also return boxes below self.conf. Such a box is
        only kept if its track was seen before with conf >= self.conf.
        Call it on consecutive video frames; each detection gets "track_id".
        Call reset_tracker() before a new video.
        """
        res = self.model.track(img_bgr, conf=min(self.conf, TRACK_LOW_CONF), imgsz=self.imgsz, device="cpu",
                               classes=classes, persist=True, tracker=tracker, verbose=False)[0]
        dets = self._to_dets(res, img_bgr, with_colour, k)
        self._confirmed |= {d["track_id"] for d in dets if "track_id" in d and d["conf"] >= self.conf}
        return [d for d in dets if d["conf"] >= self.conf or d.get("track_id") in self._confirmed]

    def reset_tracker(self) -> None:
        """Forget all ByteTrack tracks (start of a new video)."""
        self._confirmed = set()
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()


# ===========================================================================
# Improvement 9: ONNX export for faster CPU inference
# ---------------------------------------------------------------------------
# ONNX is an open format for neural networks. ONNX Runtime runs the exported
# graph with optimised CPU kernels and without PyTorch's Python overhead,
# which usually makes YOLO11n noticeably faster on a laptop CPU. The input
# size is fixed at export time, so one file is exported per image size.
# ===========================================================================
def onnx_path(model_path: str = DEFAULT_MODEL, imgsz: int = YOLO_IMGSZ) -> Path:
    """Where the exported ONNX file for this model and size is stored."""
    stem = Path(model_path).stem
    return MODEL_DIR / f"{stem}_{imgsz}.onnx"


def export_onnx(model_path: str = DEFAULT_MODEL, imgsz: int = YOLO_IMGSZ) -> Path:
    """Export (once) and return the .onnx path. Needs the onnx + onnxruntime packages."""
    target = onnx_path(model_path, imgsz)
    if target.exists():
        return target
    from ultralytics import YOLO
    exported = Path(YOLO(model_path).export(format="onnx", imgsz=imgsz, dynamic=False, simplify=True,
                                            device="cpu", verbose=False))
    target.parent.mkdir(exist_ok=True)
    exported.replace(target)
    return target


# ===========================================================================
# Improvement 10: run the detector only on every N-th frame
# ---------------------------------------------------------------------------
# YOLO is the slow part of the video loop. On the frames in between, a Kalman
# tracker PREDICTS where each object has moved (tracking.KalmanTracker
# .predict_only). With N = 2 the detector runs half as often, so the loop is
# almost twice as fast, at the cost of slightly less accurate boxes on the
# predicted frames.
# ===========================================================================
class FrameSkipper:
    """Wrap any detect(frame) -> detections function; run it every `every` frames."""

    def __init__(self, detect_fn: Callable[[np.ndarray], list[dict]], every: int = 2, box_format: str = "xyxy",
                 max_distance: float = 80):
        from tracking import KalmanTracker
        self.detect_fn = detect_fn
        self.every = max(1, int(every))
        self.tracker = KalmanTracker(max_distance=max_distance, box_format=box_format)
        self.frame_index = 0

    def __call__(self, frame: np.ndarray) -> list[dict]:
        """Detections for this frame: real ones every N-th frame, Kalman predictions in between."""
        run_detector = self.frame_index % self.every == 0
        self.frame_index += 1
        if run_detector:
            return self.tracker.update(self.detect_fn(frame))
        return self.tracker.predict_only()


def filter_detections(dets: list[dict], colours: list[str] | None = None, classes: list[str] | None = None,
                      min_conf: float = 0.0) -> list[dict]:
    """Keep only detections whose colour is in `colours` and class in `classes`.
    e.g. filter_detections(dets, colours=["red"])  ->  'show me only red objects'."""
    out = []
    for d in dets:
        if colours and d.get("colour") not in colours:
            continue
        if classes and d["class_name"] not in classes:
            continue
        if d["conf"] < min_conf:
            continue
        out.append(d)
    return out


def class_name_to_id(detector: YOLODetector, names: list[str]) -> list[int]:
    """Convert class names (e.g. ['car', 'bottle']) to YOLO class ids."""
    lookup = {v: k for k, v in detector.class_names.items()}
    return [lookup[n] for n in names if n in lookup]


def draw_yolo(img_bgr: np.ndarray, dets: list[dict], fps: float | None = None,
              show_swatch: bool = True) -> np.ndarray:
    """Draw YOLO boxes coloured by the detected dominant colour."""
    out = img_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        col = DRAW_COLOURS.get(d.get("colour"), (0, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        text = f"{d['label']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1, th + 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 6 + (16 if show_swatch else 0), ty), col, -1)
        txt_col = (0, 0, 0) if sum(col) > 380 else (255, 255, 255)
        cv2.putText(out, text, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_col, 1, cv2.LINE_AA)
        if show_swatch and "colour_bgr" in d:  # small square showing the actual K-Means colour
            sx = x1 + tw + 6
            cv2.rectangle(out, (sx, ty - th - 4), (sx + 12, ty - 2), d["colour_bgr"], -1)
            cv2.rectangle(out, (sx, ty - th - 4), (sx + 12, ty - 2), (255, 255, 255), 1)
    if fps is not None:
        cv2.putText(out, f"FPS: {fps:.1f}  objects: {len(dets)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def run_video(source: int | str = 0, only_colours: list[str] | None = None, conf: float = YOLO_CONF,
              imgsz: int = 416, model_path: str = DEFAULT_MODEL, use_onnx: bool = False,
              every: int = 1, bytetrack: bool = False, naming: str = "hsv") -> None:
    """Live YOLO + colour on webcam/video. A smaller imgsz (416) is used for speed on CPU.

    use_onnx  : run the exported ONNX model (improvement 9)
    every     : run YOLO on every N-th frame, predict in between (improvement 10)
    bytetrack : track objects with ByteTrack (improvement 7)
    A webcam is read in a background thread (improvement 11).
    """
    path = export_onnx(model_path, imgsz) if use_onnx else model_path
    det = YOLODetector(path, conf=conf, imgsz=imgsz, naming=naming)
    is_camera = isinstance(source, int)
    cap = ThreadedCapture(source) if is_camera else cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        log.error("Could not open video source: %s", source)
        raise SystemExit(1)
    detect = det.track if bytetrack else det.detect
    step = FrameSkipper(detect, every) if every > 1 else detect
    fps, n = FPSCounter(), 0
    while True:
        ok, frame = read_frame(cap)  # waits for a camera frame, gives up after a few seconds
        if not ok:
            if n == 0:
                log.error("No frames received from %s.", source)
            break
        n += 1
        dets = filter_detections(step(frame), colours=only_colours)
        cv2.imshow("YOLO11 + colour (q = quit)", draw_yolo(frame, dets, fps=fps.tick()))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="YOLO11 detection with dominant colour")
    ap.add_argument("--image", help="input image")
    ap.add_argument("--video", help="video path, or 0 for webcam")
    ap.add_argument("--only", nargs="*", help="show only these colours, e.g. --only red blue")
    ap.add_argument("--conf", type=float, default=YOLO_CONF)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="weights, e.g. models/yolo11n_shapes.pt")
    ap.add_argument("--onnx", action="store_true", help="export to ONNX and run with ONNX Runtime")
    ap.add_argument("--every", type=int, default=1, help="run YOLO on every N-th video frame")
    ap.add_argument("--bytetrack", action="store_true", help="track objects with ByteTrack")
    ap.add_argument("--naming", choices=["hsv", "lab"], default="hsv", help="colour naming method")
    ap.add_argument("--out", default=str(OUTPUT_DIR / "yolo_result.jpg"))
    args = ap.parse_args()
    setup_logging()
    if args.video is not None:
        run_video(int(args.video) if args.video.isdigit() else args.video, args.only, args.conf,
                  model_path=args.model, use_onnx=args.onnx, every=args.every, bytetrack=args.bytetrack,
                  naming=args.naming)
    elif args.image:
        try:
            img = load_image(args.image, max_side=1280)
        except FileNotFoundError as e:
            log.error("%s", e)
            raise SystemExit(1)
        detector = YOLODetector(export_onnx(args.model, YOLO_IMGSZ) if args.onnx else args.model, conf=args.conf,
                                naming=args.naming)
        dets = filter_detections(detector.detect(img), colours=args.only)
        if not dets:
            log.warning("No objects found. Try a lower --conf or remove --only.")
        for d in dets:
            log.info("%-25s conf=%.2f  colour share=%.0f%%", d["label"], d["conf"], d["colour_share"] * 100)
        cv2.imwrite(args.out, draw_yolo(img, dets))
        log.info("Saved %s", args.out)
    else:
        ap.print_help()
