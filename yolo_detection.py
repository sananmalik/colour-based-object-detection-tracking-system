"""
yolo_detection.py
-----------------
PART 2B - Deep-learning detection (YOLOv8n) + dominant colour with K-Means.

  1. YOLOv8n (nano, 3.2 M parameters, pre-trained on the 80 COCO classes)
     finds objects and gives  class name + confidence + bounding box.
  2. For every box, K-Means clustering groups the box's pixels into k colour
     clusters; the biggest (chromatic) cluster is the object's dominant
     colour -> label like "Red Car", "Blue Bottle".
  3. Detections can be filtered by colour ("show only red objects") and by class.

Runs on CPU. The first run downloads yolov8n.pt (~6 MB) automatically.

Command line:
    python yolo_detection.py --image sample_images/bus.jpg
    python yolo_detection.py --image photo.jpg --only red blue
    python yolo_detection.py --video 0                 # webcam
"""

import argparse

import cv2
import numpy as np

from utils import DRAW_COLOURS, FPSCounter, bgr_to_colour_name, load_image

DEFAULT_MODEL = "yolov8n.pt"


# ===========================================================================
# K-Means (implemented from scratch with NumPy) + dominant colour
# ===========================================================================
def kmeans_numpy(pixels, k=3, max_iter=20, tol=0.5, seed=0):
    """K-Means clustering written with NumPy only.

    pixels : (N, 3) float array (one row per pixel)
    Steps  : 1) pick k random pixels as initial centres
             2) assign every pixel to its nearest centre (Euclidean distance)
             3) move each centre to the mean of its pixels
             4) repeat 2-3 until centres move less than `tol`
    Returns (centres (k, 3), labels (N,), counts (k,))
    """
    rng = np.random.default_rng(seed)
    k = min(k, len(pixels))
    centres = pixels[rng.choice(len(pixels), k, replace=False)].astype(np.float32)
    labels = np.zeros(len(pixels), dtype=np.int64)
    for _ in range(max_iter):
        # distance of every pixel to every centre: shape (N, k)
        dist = np.linalg.norm(pixels[:, None, :] - centres[None, :, :], axis=2)
        labels = dist.argmin(axis=1)
        new = np.array([pixels[labels == i].mean(axis=0) if np.any(labels == i) else centres[i]
                        for i in range(k)], dtype=np.float32)
        shift = np.abs(new - centres).max()
        centres = new
        if shift < tol:
            break
    counts = np.bincount(labels, minlength=k)
    return centres, labels, counts


def kmeans_opencv(pixels, k=3):
    """Same clustering with OpenCV's optimised cv2.kmeans (for comparison)."""
    k = min(k, len(pixels))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centres = cv2.kmeans(pixels.astype(np.float32), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    return centres, labels, np.bincount(labels, minlength=k)


def dominant_colour(img_bgr, bbox, k=3, inner=0.6, sample_size=40, prefer_chromatic=True,
                    method="numpy"):
    """Dominant colour of the region inside bbox.

    - inner      : keep only the central `inner` fraction of the box, because
                   box corners usually contain background.
    - sample_size: crop is resized to sample_size x sample_size (1600 pixels)
                   so K-Means stays fast on CPU.
    - prefer_chromatic: if the biggest cluster is white/gray/black (e.g. a
                   window or tyre) but a coloured cluster has >= 25 % of the
                   pixels, report the coloured one ("Red Car", not "Gray Car").
    Returns dict: name, bgr, share (fraction of pixels), palette (all clusters).
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    w, h = x2 - x1, y2 - y1
    mx, my = int(w * (1 - inner) / 2), int(h * (1 - inner) / 2)
    crop = img_bgr[max(y1 + my, 0):max(y2 - my, 0), max(x1 + mx, 0):max(x2 - mx, 0)]
    if crop.size == 0:
        return {"name": "unknown", "bgr": (128, 128, 128), "share": 0.0, "palette": []}
    crop = cv2.resize(crop, (sample_size, sample_size), interpolation=cv2.INTER_AREA)
    pixels = crop.reshape(-1, 3).astype(np.float32)

    cluster = kmeans_numpy if method == "numpy" else kmeans_opencv
    centres, _, counts = cluster(pixels, k)
    order = np.argsort(-counts)
    total = counts.sum()
    palette = [{"bgr": tuple(int(c) for c in centres[i]), "share": counts[i] / total,
                "name": bgr_to_colour_name(centres[i])} for i in order if counts[i] > 0]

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
    """Thin wrapper around Ultralytics YOLOv8 that adds colour labels."""

    def __init__(self, model_path=DEFAULT_MODEL, conf=0.35, imgsz=640):
        from ultralytics import YOLO  # imported here so other modules work without it
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.class_names = self.model.names  # {0: 'person', 1: 'bicycle', ...}

    def detect(self, img_bgr, with_colour=True, k=3, classes=None):
        """Run YOLO on one BGR image.

        Returns a list of dicts: class_name, conf, bbox (x1, y1, x2, y2),
        centroid, and (if with_colour) colour, colour_bgr, colour_share, label.
        """
        res = self.model.predict(img_bgr, conf=self.conf, imgsz=self.imgsz, device="cpu",
                                 classes=classes, verbose=False)[0]
        dets = []
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_name = self.class_names[int(box.cls[0])]
            d = {"class_name": cls_name, "conf": float(box.conf[0]),
                 "bbox": (int(x1), int(y1), int(x2), int(y2)),
                 "centroid": (int((x1 + x2) / 2), int((y1 + y2) / 2))}
            if with_colour:
                dc = dominant_colour(img_bgr, d["bbox"], k=k)
                d.update(colour=dc["name"], colour_bgr=dc["bgr"], colour_share=dc["share"],
                         palette=dc["palette"], label=f"{dc['name'].capitalize()} {cls_name.capitalize()}")
            else:
                d["label"] = cls_name.capitalize()
            dets.append(d)
        return dets


def filter_detections(dets, colours=None, classes=None, min_conf=0.0):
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


def class_name_to_id(detector, names):
    """Convert class names (e.g. ['car', 'bottle']) to YOLO class ids."""
    lookup = {v: k for k, v in detector.class_names.items()}
    return [lookup[n] for n in names if n in lookup]


def draw_yolo(img_bgr, dets, fps=None, show_swatch=True):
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


def run_video(source=0, only_colours=None, conf=0.35, imgsz=416):
    """Live YOLO + colour on webcam/video. A smaller imgsz (416) is used for speed on CPU."""
    det = YOLODetector(conf=conf, imgsz=imgsz)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source}")
    fps = FPSCounter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = filter_detections(det.detect(frame), colours=only_colours)
        cv2.imshow("YOLOv8 + colour (q = quit)", draw_yolo(frame, dets, fps=fps.tick()))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="YOLOv8 detection with dominant colour")
    ap.add_argument("--image", help="input image")
    ap.add_argument("--video", help="video path, or 0 for webcam")
    ap.add_argument("--only", nargs="*", help="show only these colours, e.g. --only red blue")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="outputs/yolo_result.jpg")
    args = ap.parse_args()
    if args.video is not None:
        run_video(int(args.video) if args.video.isdigit() else args.video, args.only, args.conf)
    elif args.image:
        img = load_image(args.image, max_side=1280)
        detector = YOLODetector(conf=args.conf)
        dets = filter_detections(detector.detect(img), colours=args.only)
        for d in dets:
            print(f"{d['label']:<25} conf={d['conf']:.2f}  colour share={d['colour_share']:.0%}")
        cv2.imwrite(args.out, draw_yolo(img, dets))
        print(f"Saved {args.out}")
    else:
        ap.print_help()
