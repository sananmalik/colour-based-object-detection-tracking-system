"""
Home page: project overview and the current input image.
"""

from __future__ import annotations

import streamlit as st

import classical_detection as cd
import colour_processing as cp
import ui_components as ui
from app_common import ALGORITHMS
from utils import time_function


def render(inp: dict) -> None:
    """Home page: project overview and the current input image."""
    img = inp["img"]
    input_caption = inp["caption"]
    ui.page_header("Overview", "A system that detects, labels, counts and tracks objects by colour using two "
                               "approaches, and compares them under different conditions.")
    dets, ms = time_function(lambda: cd.detect_colours(img, min_area=800)[0], repeats=5)
    ui.metric_row([
        ("Colour spaces covered", len(cp.CHANNEL_INFO), "", "RGB, HSV, LAB, YCrCb, Gray"),
        ("Algorithms implemented", len(ALGORITHMS), "", "listed on the About page"),
        ("Avg FPS (classical)", f"{1000 / max(ms, 1e-3):.0f}", "", f"{ms:.1f} ms per image, mean of 5 runs"),
        ("Objects detected", len(dets), "", "classical method, current image"),
    ])
    ui.section_header("Processing pipeline", "The stages shared by both detection approaches.")
    ui.pipeline_diagram([
        ("Input", "Image, webcam frame or video"),
        ("Preprocessing", "Resizing, Gaussian blur, optional enhancement"),
        ("Colour space", "BGR to HSV conversion"),
        ("Segmentation", "HSV thresholding and morphology"),
        ("Detection", "Contours and moments, or YOLO11n"),
        ("Output", "Labels, counts, tracks, metrics"),
    ])
    ui.section_header("Current input and project modules")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        ui.image_card(ui.draw_boxes(img, ui.classical_items(dets)), "Classical detection on the current input",
                      input_caption)
    with c2:
        ui.html_table([
            {"Page": "Colour Spaces", "Content": "Channels, histograms, equalization, from-scratch code"},
            {"Page": "Enhancement", "Content": "Gamma, stretching, CLAHE, white balance, filters, pseudo-colour"},
            {"Page": "Colour Detection", "Content": "HSV thresholding, morphology, contours, shapes, tracking"},
            {"Page": "YOLO Detection", "Content": "YOLO11n with K-Means dominant colour and filtering"},
            {"Page": "Comparison", "Content": "Accuracy, speed and robustness of all methods"},
            {"Page": "About", "Content": "Team, course details and technologies"},
        ], ["Page", "Content"], title="Project modules")
