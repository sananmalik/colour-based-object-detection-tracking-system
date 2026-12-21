"""
utils.py
--------
Shared helper functions used by every module of the project:
image loading/saving, BGR<->RGB handling, resizing, timing, a synthetic
test-image generator and helpers for the Streamlit download button.

NOTE ON COLOUR ORDER
OpenCV stores colour images as **BGR** (Blue, Green, Red), while Matplotlib,
Streamlit and PIL expect **RGB**. Every function in this project takes and
returns BGR (OpenCV convention) unless its name says otherwise; convert with
`bgr_to_rgb()` only at the moment of displaying.
"""

import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_ROOT / "sample_images"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


# ---------------------------------------------------------------------------
# Loading / saving / conversion
# ---------------------------------------------------------------------------
def load_image(path, max_side=800):
    """Read an image from disk as BGR uint8 and shrink it if it is very large."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return resize_keep_aspect(img, max_side)


def load_image_from_bytes(data, max_side=800):
    """Decode an uploaded file (bytes, e.g. from Streamlit's file_uploader)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Uploaded file is not a valid image.")
    return resize_keep_aspect(img, max_side)


def save_image(img_bgr, path):
    """Save a BGR image, creating the parent folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img_bgr)
    return path


def image_to_png_bytes(img_bgr):
    """Encode a BGR (or grayscale) image to PNG bytes (for st.download_button)."""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("PNG encoding failed.")
    return buf.tobytes()


def bgr_to_rgb(img):
    """Convert BGR -> RGB for display. Grayscale images are returned unchanged."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_keep_aspect(img, max_side=800):
    """Downscale so the longest side is <= max_side (keeps aspect ratio)."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def ensure_uint8(img):
    """Clip any numeric array to [0, 255] and cast to uint8."""
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Webcam
# ---------------------------------------------------------------------------
def grab_webcam_frame(camera_index=0):
    """Capture a single frame from the webcam (returns None if no camera)."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return None
    # Throw away a few frames so the camera's auto-exposure can settle.
    frame = None
    for _ in range(5):
        ok, frame = cap.read()
        if not ok:
            frame = None
    cap.release()
    return frame


# ---------------------------------------------------------------------------
# Timing helpers (used for "from scratch vs OpenCV" and FPS comparisons)
# ---------------------------------------------------------------------------
def time_function(func, *args, repeats=5, **kwargs):
    """Run func several times; return (last_result, average_time_in_ms)."""
    result = func(*args, **kwargs)  # warm-up run (not timed)
    start = time.perf_counter()
    for _ in range(repeats):
        result = func(*args, **kwargs)
    avg_ms = (time.perf_counter() - start) * 1000.0 / repeats
    return result, avg_ms


class FPSCounter:
    """Smoothed frames-per-second counter for video loops."""

    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing
        self.fps = 0.0
        self._last = None

    def tick(self):
        now = time.perf_counter()
        if self._last is not None:
            inst = 1.0 / max(now - self._last, 1e-6)
            self.fps = inst if self.fps == 0 else self.smoothing * self.fps + (1 - self.smoothing) * inst
        self._last = now
        return self.fps


# ---------------------------------------------------------------------------
# Synthetic test image (useful when no camera / photo is available)
# ---------------------------------------------------------------------------
def make_test_image(width=640, height=480):
    """Create a BGR image with coloured shapes on a light background.

    Contains red, green, blue, yellow, orange and purple circles, squares and
    triangles, so it can be used to test colour detection and shape detection.
    """
    img = np.full((height, width, 3), 235, dtype=np.uint8)
    # A soft vertical gradient so the background is not perfectly uniform.
    grad = np.linspace(-20, 10, height).astype(np.int16)[:, None, None]
    img = ensure_uint8(img.astype(np.int16) + grad)

    colours = {  # BGR values
        "red": (40, 40, 220), "green": (60, 180, 60), "blue": (200, 90, 30),
        "yellow": (30, 220, 240), "orange": (20, 130, 250), "purple": (160, 50, 130),
    }
    cv2.circle(img, (100, 110), 55, colours["red"], -1)
    cv2.rectangle(img, (220, 50), (330, 160), colours["green"], -1)
    tri = np.array([[470, 50], [410, 165], [530, 165]], np.int32)
    cv2.fillPoly(img, [tri], colours["blue"])
    cv2.rectangle(img, (40, 260), (160, 380), colours["yellow"], -1)
    cv2.circle(img, (290, 320), 60, colours["blue"], -1)
    tri2 = np.array([[470, 250], [400, 380], [540, 380]], np.int32)
    cv2.fillPoly(img, [tri2], colours["red"])
    cv2.circle(img, (580, 110), 35, colours["orange"], -1)
    cv2.rectangle(img, (190, 410), (260, 465), colours["purple"], -1)
    cv2.circle(img, (580, 420), 30, colours["green"], -1)
    return img


def get_default_image():
    """Return the bundled 'fruits.jpg' sample, or a synthetic image if missing."""
    path = SAMPLE_DIR / "fruits.jpg"
    if path.exists():
        return load_image(path)
    return make_test_image()


# ---------------------------------------------------------------------------
# Colour naming (shared by classical and YOLO modules)
# ---------------------------------------------------------------------------
# BGR colour used to DRAW each colour's boxes/labels.
DRAW_COLOURS = {
    "red": (0, 0, 255), "orange": (0, 140, 255), "yellow": (0, 230, 255),
    "green": (0, 200, 0), "cyan": (230, 220, 0), "blue": (255, 80, 0),
    "purple": (200, 0, 160), "pink": (180, 105, 255), "white": (245, 245, 245),
    "gray": (128, 128, 128), "black": (30, 30, 30), "brown": (40, 80, 140),
}


def hsv_to_colour_name(h, s, v):
    """Name a single HSV colour (OpenCV ranges: H 0-179, S/V 0-255).

    Achromatic colours are decided first from S and V (hue is meaningless
    when saturation is low), then the hue angle picks the colour family.
    """
    h, s, v = float(h), float(s), float(v)
    if v < 50:
        return "black"
    if s < 40:
        return "white" if v > 190 else "gray"
    if h < 10 or h >= 170:
        return "red"
    if h < 22:
        return "orange" if v >= 140 else "brown"
    if h < 35:
        return "yellow"
    if h < 85:
        return "green"
    if h < 100:
        return "cyan"
    if h < 130:
        return "blue"
    if h < 150:
        return "purple"
    return "pink"


def bgr_to_colour_name(bgr):
    """Name a single BGR colour, e.g. bgr_to_colour_name((0, 0, 255)) -> 'red'."""
    pixel = np.uint8([[bgr]])
    h, s, v = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]
    return hsv_to_colour_name(h, s, v)


# ---------------------------------------------------------------------------
# Synthetic test video (moving coloured balls) for tracking / evaluation
# ---------------------------------------------------------------------------
def make_test_video(path=None, n_frames=150, width=640, height=480, fps=25):
    """Write (and return the path of) an .mp4 with 3 coloured balls moving on a
    textured background. Useful to test tracking without a webcam."""
    path = Path(path or SAMPLE_DIR / "moving_balls.mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rng = np.random.default_rng(1)
    bg = rng.integers(150, 230, (height // 20, width // 20, 3), dtype=np.uint8)
    bg = cv2.GaussianBlur(cv2.resize(bg, (width, height), interpolation=cv2.INTER_NEAREST), (31, 31), 0)
    balls = [  # (BGR colour, radius, centre-path function of t in [0,1])
        ((40, 40, 220), 30, lambda t: (80 + 480 * t, 120 + 60 * np.sin(6 * t))),
        ((60, 180, 60), 35, lambda t: (320 + 200 * np.cos(2 * np.pi * t), 260 + 150 * np.sin(2 * np.pi * t))),
        ((200, 90, 30), 28, lambda t: (560 - 460 * t, 400 - 250 * t)),
    ]
    for i in range(n_frames):
        frame = bg.copy()
        t = i / (n_frames - 1)
        for colour, r, f in balls:
            x, y = f(t)
            cv2.circle(frame, (int(x), int(y)), r, colour, -1)
        writer.write(frame)
    writer.release()
    return path
