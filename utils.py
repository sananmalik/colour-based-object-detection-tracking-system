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

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from config import (CAMERA_INDEX, CAMERA_TIMEOUT_S, COLOUR_RANGES, LOG_FORMAT, LOG_LEVEL,  # noqa: F401
                    MIN_IMAGE_SIDE, OUTPUT_DIR, PROJECT_ROOT, SAMPLE_DIR)

log = logging.getLogger(__name__)


def setup_logging(level: int = LOG_LEVEL) -> None:
    """Send log messages to the console with time, level and module name.

    Call once at the start of a script. Modules only do
    `log = logging.getLogger(__name__)` and `log.info(...)`; this function
    decides where the messages go and how they look.
    """
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")


# ---------------------------------------------------------------------------
# Loading / saving / conversion
# ---------------------------------------------------------------------------
def load_image(path: str | Path, max_side: int | None = 800) -> np.ndarray:
    """Read an image from disk as BGR uint8 and shrink it if it is very large."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return resize_keep_aspect(img, max_side)


def load_image_from_bytes(data: bytes, max_side: int | None = 800) -> np.ndarray:
    """Decode an uploaded file (bytes, e.g. from Streamlit's file_uploader)."""
    if not data:
        raise ValueError("The file is empty.")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("The file is not a valid image.")
    if min(img.shape[:2]) < MIN_IMAGE_SIDE:
        raise ValueError(f"The image is too small ({img.shape[1]} x {img.shape[0]} px); "
                         f"each side must be at least {MIN_IMAGE_SIDE} px.")
    return resize_keep_aspect(img, max_side)


def save_image(img_bgr: np.ndarray, path: str | Path) -> Path:
    """Save a BGR image, creating the parent folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img_bgr):
        raise OSError(f"Could not write image to: {path}")
    return path


def image_to_png_bytes(img_bgr: np.ndarray) -> bytes:
    """Encode a BGR (or grayscale) image to PNG bytes (for st.download_button)."""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("PNG encoding failed.")
    return buf.tobytes()


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR -> RGB for display. Grayscale images are returned unchanged."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_keep_aspect(img: np.ndarray, max_side: int | None = 800) -> np.ndarray:
    """Downscale so the longest side is <= max_side (keeps aspect ratio); None = keep the size."""
    if not isinstance(img, np.ndarray) or img.size == 0 or img.ndim not in (2, 3):
        raise ValueError("img must be a non-empty grayscale or colour image array.")
    if max_side is None:
        return img
    if isinstance(max_side, bool) or not isinstance(max_side, (int, np.integer)) or max_side <= 0:
        raise ValueError("max_side must be a positive integer or None.")
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("img must have positive width and height.")
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def ensure_uint8(img: np.ndarray) -> np.ndarray:
    """Clip any numeric array to [0, 255] and cast to uint8."""
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Webcam
# ---------------------------------------------------------------------------
def grab_webcam_frame(camera_index: int = CAMERA_INDEX) -> np.ndarray | None:
    """Capture a single frame from the webcam (returns None if no camera)."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        log.warning("No camera found at index %d", camera_index)
        return None
    # Throw away a few frames so the camera's auto-exposure can settle.
    frame = None
    for _ in range(5):
        ok, frame = cap.read()
        if not ok:
            frame = None
    cap.release()
    return frame


class ThreadedCapture:
    """Improvement 11: read webcam frames in a background thread.

    cv2.VideoCapture.read() waits for the camera's next frame (about 33 ms at
    30 FPS). In a simple loop that wait is added to the processing time. Here
    a separate thread keeps reading and stores only the NEWEST frame, so the
    processing loop never waits for the camera and never works on old frames.
    Same interface as cv2.VideoCapture: isOpened(), read(), release().
    """

    def __init__(self, source: int | str = 0):
        import threading
        self.cap = cv2.VideoCapture(source)
        self._frame = None
        self._new = False
        self._lock = threading.Lock()
        self._running = self.cap.isOpened()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        if self._running:
            self._thread.start()

    def _loop(self) -> None:
        """Background thread: keep reading and store only the newest frame."""
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                self._running = False
                break
            with self._lock:
                self._frame, self._new = frame, True

    def isOpened(self) -> bool:  # noqa: N802 - same name as cv2.VideoCapture
        """True if the camera or file was opened."""
        return self.cap.isOpened()

    def get(self, prop: int) -> float:
        """Read a capture property (e.g. cv2.CAP_PROP_FPS), like cv2.VideoCapture.get."""
        return self.cap.get(prop)

    @property
    def running(self) -> bool:
        """False once the camera stopped delivering frames."""
        return self._running

    def read(self) -> tuple[bool, np.ndarray | None]:
        """(True, newest frame) if a frame arrived since the last call, else (False, None)."""
        with self._lock:
            if not self._new:
                return False, None
            self._new = False
            return True, self._frame.copy()

    def release(self) -> None:
        """Stop the reader thread and close the source."""
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


def read_frame(cap: cv2.VideoCapture | ThreadedCapture,
               timeout: float = CAMERA_TIMEOUT_S) -> tuple[bool, np.ndarray | None]:
    """Next frame from a video file or a camera; (False, None) when there is none.

    A ThreadedCapture returns (False, None) while the camera has no NEW frame
    yet, so here we wait for one. If the camera sends nothing for `timeout`
    seconds (for example another program is using it) we stop waiting instead
    of hanging for ever.
    """
    if not isinstance(cap, ThreadedCapture):
        return cap.read()
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        ok, frame = cap.read()
        if ok:
            return True, frame
        if not cap.running:  # the camera stopped
            break
        time.sleep(0.003)
    return False, None


# ---------------------------------------------------------------------------
# Timing helpers (used for "from scratch vs OpenCV" and FPS comparisons)
# ---------------------------------------------------------------------------
def time_function(func: Callable, *args, repeats: int = 5, **kwargs) -> tuple:
    """Run func several times; return (last_result, average_time_in_ms)."""
    result = func(*args, **kwargs)  # warm-up run (not timed)
    start = time.perf_counter()
    for _ in range(repeats):
        result = func(*args, **kwargs)
    avg_ms = (time.perf_counter() - start) * 1000.0 / repeats
    return result, avg_ms


class FPSCounter:
    """Smoothed frames-per-second counter for video loops."""

    def __init__(self, smoothing: float = 0.9):
        self.smoothing = smoothing
        self.fps = 0.0
        self._last = None

    def tick(self) -> float:
        """Call once per frame; returns the smoothed frames-per-second value."""
        now = time.perf_counter()
        if self._last is not None:
            inst = 1.0 / max(now - self._last, 1e-6)
            self.fps = inst if self.fps == 0 else self.smoothing * self.fps + (1 - self.smoothing) * inst
        self._last = now
        return self.fps


# ---------------------------------------------------------------------------
# Synthetic test image (useful when no camera / photo is available)
# ---------------------------------------------------------------------------
def make_test_image(width: int = 640, height: int = 480) -> np.ndarray:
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


def get_default_image() -> np.ndarray:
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


def hsv_to_colour_name(h: float, s: float, v: float) -> str:
    """Name a single HSV colour (OpenCV ranges: H 0-179, S/V 0-255).

    Achromatic colours are decided first from S and V (hue is meaningless
    when saturation is low), then the hue ranges of config.COLOUR_RANGES pick
    the colour family, so the names match the classical detector. Dark orange
    is called brown.
    """
    h, s, v = float(h), float(s), float(v)
    if v < 50:
        return "black"
    if s < 40:
        return "white" if v > 190 else "gray"
    name = next((colour for colour, ranges in COLOUR_RANGES.items()
                 if any(lo[0] <= int(h) <= up[0] for lo, up in ranges)), "unknown")
    return "brown" if name == "orange" and v < 140 else name


def bgr_to_colour_name(bgr: tuple | np.ndarray, method: str = "hsv") -> str:
    """Name a single BGR colour, e.g. bgr_to_colour_name((0, 0, 255)) -> 'red'.

    method = "hsv" (hue bands, the original rule) or "lab" (nearest reference
    colour in CIELAB, improvement 5).
    """
    if method == "lab":
        return lab_colour_name(bgr)
    pixel = np.uint8([[np.clip(bgr, 0, 255)]])
    h, s, v = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]
    return hsv_to_colour_name(h, s, v)


# ---------------------------------------------------------------------------
# Improvement 5: colour naming by distance in CIELAB
# ---------------------------------------------------------------------------
# CIELAB is designed so that equal distances look like roughly equal colour
# differences to a human (L = lightness, a = green-red, b = blue-yellow).
# A colour is named after the NEAREST reference colour (Euclidean distance).
#
# Two changes make the names stable under lighting:
#   1. Lightness gets a small weight (0.35): dark red and light red are both red.
#   2. Darkening (shadow, low light) shrinks a and b together with L, which
#      would turn orange into "brown". For dark colours (L < 60) a and b are
#      therefore scaled up by 60 / L, i.e. compared as if the colour were lit
#      normally. Bright colours are left unchanged.
# Colours whose (scaled) chroma C = sqrt(a^2 + b^2) is low are named
# white / gray / black from L alone, because their hue is meaningless.
# Reference colours are typical sRGB values of each colour name (RGB order).
LAB_REFERENCES_RGB = {
    "red": [(200, 30, 35), (150, 20, 25), (235, 80, 80)],
    "orange": [(245, 130, 30), (230, 100, 20)],
    "yellow": [(240, 220, 50), (220, 190, 40)],
    "green": [(50, 160, 60), (30, 110, 40), (120, 200, 90)],
    "cyan": [(40, 190, 200)],
    "blue": [(30, 80, 200), (20, 40, 130), (80, 140, 230)],
    "purple": [(130, 50, 160), (90, 30, 110)],
    "pink": [(240, 120, 180)],
    "brown": [(120, 70, 30)],
}
LAB_L_WEIGHT = 0.35
LAB_ACHROMATIC_CHROMA = 14.0
LAB_REFERENCE_L = 60.0


def bgr_to_lab(bgr: tuple | np.ndarray) -> np.ndarray:
    """Convert BGR colour(s) (0-255) to CIELAB with L in 0-100, a and b in about -128..127."""
    arr = np.asarray(bgr, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(arr, cv2.COLOR_BGR2LAB).reshape(-1, 3)


def _lighting_normalised(lab: np.ndarray) -> np.ndarray:
    """(weighted L, a, b) with dark colours' a and b scaled up to L = 60 (see notes above)."""
    lab = np.atleast_2d(lab).astype(np.float32)
    scale = np.maximum(1.0, LAB_REFERENCE_L / np.maximum(lab[:, 0], 8.0))
    weighted_l = LAB_L_WEIGHT * np.maximum(lab[:, 0], LAB_REFERENCE_L)
    return np.column_stack([weighted_l, lab[:, 1:] * scale[:, None]])


_REF_NAMES = [n for n, cols in LAB_REFERENCES_RGB.items() for _ in cols]
_REF_NORM = _lighting_normalised(bgr_to_lab([c[::-1] for cols in LAB_REFERENCES_RGB.values() for c in cols]))


def lab_colour_name(bgr: tuple | np.ndarray) -> str:
    """Name a BGR colour by its nearest reference colour in (lighting-normalised) CIELAB."""
    lab = bgr_to_lab(bgr)[0]
    if lab[0] < 6:
        return "black"
    v = _lighting_normalised(lab)[0]
    if float(np.hypot(v[1], v[2])) < LAB_ACHROMATIC_CHROMA:
        return "black" if lab[0] < 25 else ("white" if lab[0] > 85 else "gray")
    return _REF_NAMES[int(np.argmin(((_REF_NORM - v) ** 2).sum(axis=1)))]


# ---------------------------------------------------------------------------
# Synthetic test video (moving coloured balls) for tracking / evaluation
# ---------------------------------------------------------------------------
def make_test_video(path: str | Path | None = None, n_frames: int = 150, width: int = 640, height: int = 480,
                    fps: int = 25) -> Path:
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
