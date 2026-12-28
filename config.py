"""
config.py
---------
All project settings in one place. Change a value here and every module
(the detectors, the Streamlit app and the demo scripts) uses the new value.

Only plain values live here: no functions with logic, no classes. The other
modules import what they need, for example
    from config import MIN_AREA, YOLO_CONF
"""

from __future__ import annotations

import logging
from pathlib import Path

# ===========================================================================
# Folders and model files
# ===========================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_ROOT / "sample_images"      # photos used by the app and the evaluation
OUTPUT_DIR = PROJECT_ROOT / "outputs"            # figures, tables and videos made by the demo scripts
MODEL_DIR = PROJECT_ROOT / "models"              # fine-tuned weights and ONNX exports
DEFAULT_MODEL = str(PROJECT_ROOT / "yolo11n.pt")  # YOLO11 nano; absolute path, so it works from any folder
CUSTOM_MODEL = MODEL_DIR / "yolo11n_shapes.pt"   # made by train_custom_yolo.py
# The earlier YOLOv8n models, kept only for the YOLOv8n vs YOLO11n comparison (run_part3_demo.py)
OLD_MODEL = str(PROJECT_ROOT / "yolov8n.pt")
OLD_CUSTOM_MODEL = MODEL_DIR / "yolov8n_shapes.pt"

# ===========================================================================
# Project details shown in the app
# ===========================================================================
PROJECT_TITLE = "Colour-Based Object Detection and Tracking System"
SUBTITLE = "A comparison of classical digital image processing and deep learning for colour object detection"
TEAM = [("Naveed Ahmed", "Team member"), ("Muhammad Zeeshan", "Team member"), ("Sanan Malik", "Team member")]
CLASS_NAME = "CS 5A"
COURSE = "Digital Image Processing"
INSTRUCTOR = "Sir Sehryar Ahmad Khan"

# ===========================================================================
# Input: uploads, image size and camera
# ===========================================================================
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]
MAX_IMAGE_MB = 20        # larger image uploads are refused with a message
MAX_VIDEO_MB = 200       # larger video uploads are refused with a message
MIN_IMAGE_SIDE = 32      # smaller images are refused (too small to detect anything)
DEFAULT_MAX_SIDE = 720   # large images are reduced to this longest side (keeps a CPU fast)
CAMERA_INDEX = 0         # 0 = the first webcam of the computer
CAMERA_TIMEOUT_S = 5.0   # give up if the camera sends no frame for this many seconds

# ===========================================================================
# Classical detection (HSV thresholding)
# ---------------------------------------------------------------------------
# OpenCV ranges: H 0-179, S 0-255, V 0-255. Each colour is a list of
# (lower, upper) ranges. Red needs TWO ranges because red hue sits at both
# ends of the hue circle (near 0 and near 179). The S and V minimums reject
# grayish and very dark pixels, where hue is unreliable.
# Together the hue ranges cover the whole circle 0-179 without gaps or overlaps.
# The YOLO pipeline names colours with the same hue ranges (utils.hsv_to_colour_name),
# so both pipelines always use the same name for the same hue.
# ===========================================================================
COLOUR_RANGES = {
    "red":    [((0, 100, 70), (9, 255, 255)), ((170, 100, 70), (179, 255, 255))],
    "orange": [((10, 100, 100), (21, 255, 255))],
    "yellow": [((22, 90, 100), (34, 255, 255))],
    "green":  [((35, 70, 50), (85, 255, 255))],
    "cyan":   [((86, 90, 60), (94, 255, 255))],
    "blue":   [((95, 100, 50), (128, 255, 255))],
    "purple": [((129, 60, 50), (160, 255, 255))],
    "pink":   [((161, 60, 80), (169, 255, 255))],
}
BLUR_KSIZE = 5       # Gaussian blur kernel before the HSV conversion
MORPH_KSIZE = 5      # kernel of the opening and closing
MIN_AREA = 500       # contours smaller than this (pixels) are ignored
CLUTTER_DEFAULTS = {"min_solidity": 0.75, "texture_base": 0.8, "texture_per_noise": 0.06}

# ===========================================================================
# YOLO detection
# ===========================================================================
YOLO_CONF = 0.35     # confidence threshold
YOLO_IMGSZ = 640     # network input size (px)
KMEANS_K = 3         # colour clusters per box

# ===========================================================================
# Logging
# ===========================================================================
LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
