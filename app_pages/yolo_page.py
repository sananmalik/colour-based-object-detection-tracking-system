"""
YOLO Detection page: YOLO11 with K-Means colour, model options, tracking and frame skipping.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

import streamlit as st

import ui_components as ui
from config import KMEANS_K, YOLO_CONF, YOLO_IMGSZ
from app_common import (Process, download_png, get_yolo, results_panel, run_live_webcam, run_video_loop, yolo_available,
                        yolo_detect_cached, line_settings)
from tracking import make_tracker
from utils import DRAW_COLOURS


def render(inp: dict) -> None:
    """YOLO Detection page: YOLO11 + K-Means colour, ONNX, ByteTrack / Kalman, frame skipping."""
    img = inp["img"]
    max_side = inp["max_side"]
    source = inp["source"]
    video_path = inp["video_path"]
    ui.page_header("YOLO Detection", "YOLO11n object detection with the dominant colour of each object found by "
                                     "K-Means clustering.")
    if not yolo_available():
        ui.info_card("Ultralytics is not installed", "Install it with <code>pip install ultralytics</code> and "
                     "restart the app.")
        return
    from yolo_detection import FrameSkipper, available_models, filter_detections
    models = available_models()
    with st.sidebar.expander("Model settings", expanded=True):
        model_name = st.selectbox("Model", list(models), help="The fine-tuned model detects the four shapes "
                                  "(circle, square, rectangle, triangle); train it with train_custom_yolo.py.")
        conf = st.slider("Confidence threshold", 0.05, 0.95, YOLO_CONF, 0.05)
        imgsz = st.select_slider("Input size (px)", [320, 416, 512, 640], YOLO_IMGSZ, help="Smaller is faster.")
        k = st.slider("K-Means clusters (k)", 2, 6, KMEANS_K)
        naming = st.radio("Colour naming", ["HSV rules", "CIELAB distance"], horizontal=True,
                          help="CIELAB names stay correct under shadow and low light more often.")
        use_onnx = st.checkbox("Use ONNX Runtime", help="Exports the model to ONNX once and runs it with ONNX "
                               "Runtime. Often faster on a CPU; needs the onnx and onnxruntime packages.")
    try:
        det = get_yolo(imgsz, conf, models[model_name], "lab" if naming.startswith("CIELAB") else "hsv", use_onnx)
    except Exception as e:  # e.g. onnx not installed
        st.error(f"The model could not be loaded: {e}")
        return
    with st.sidebar.expander("Filters"):
        only_colours = st.multiselect("Show only these colours", list(DRAW_COLOURS),
                                      help="For example, select red to show only red objects.")
        only_classes = st.multiselect("Show only these classes", sorted(det.class_names.values()))
    with st.sidebar.expander("Video and webcam"):
        if source == "Video":
            max_frames = st.slider("Frames to process", 10, 300, 60, 10, key="y_frames")
        track_mode = st.radio("Tracking", ["None", "ByteTrack", "Kalman filter"], horizontal=True,
                              help="ByteTrack is built into Ultralytics; the Kalman tracker is ours.")
        every = st.slider("Run YOLO every N frames", 1, 4, 1, help="Between detections, the Kalman tracker "
                          "predicts the boxes. N = 2 almost doubles the frame rate.")

    with st.spinner("Running YOLO11 detection"):
        all_dets, ms, stages = yolo_detect_cached(img, imgsz, conf, models[model_name],
                                                  "lab" if naming.startswith("CIELAB") else "hsv", use_onnx, k)
    dets = filter_detections(all_dets, colours=only_colours or None, classes=only_classes or None)
    t0 = time.perf_counter()
    annotated = ui.draw_boxes(img, ui.yolo_items(dets))
    stages = {**stages, "Drawing": (time.perf_counter() - t0) * 1000}

    tab_res, tab_video = st.tabs(["Result", "Video and webcam"])
    with tab_res:
        left, right = st.columns([3, 2], gap="large")
        with left:
            view = st.segmented_control("View", ["Detections", "Compare with original"], default="Detections",
                                        key="y_view", label_visibility="collapsed")
            if view == "Compare with original":
                with ui.card_container():
                    ui.before_after_slider(img, annotated, 600, "Original", "Detections")
                    st.caption("Drag the divider (or use the arrow keys) to compare.")
            else:
                ui.image_card(annotated, "Detection results", f"{len(dets)} of {len(all_dets)} detections shown")
            download_png(annotated, "yolo_detection.png", "dl_yolo")
        with right:
            results_panel(dets, ms, "yolo", stages)
            if not dets:
                ui.note("No objects match. The COCO model recognises 80 everyday classes (person, car, bottle and "
                        "others); the fine-tuned model recognises the four shapes.")

    with tab_video:
        ui.section_header("Video and live webcam", "YOLO11 detection with colour labels and optional tracking on a "
                                                   "video or the live webcam.")
        with ui.card_container():
            def make_step() -> Callable[[np.ndarray], list[dict]]:
                """A fresh per-video detection step with the chosen tracking and frame skipping."""
                if track_mode == "ByteTrack":
                    det.reset_tracker()
                    base = lambda f: det.track(f, k=k)  # noqa: E731
                else:
                    base = lambda f: det.detect(f, k=k)  # noqa: E731
                if every > 1:
                    return FrameSkipper(base, every)
                if track_mode == "Kalman filter":
                    tracker = make_tracker("kalman", box_format="xyxy")
                    return lambda f: tracker.update(base(f))
                return base

            def make_process() -> Process:
                """Frame function for the video and webcam loops: detect, filter and draw."""
                step = make_step()

                def process(frame: np.ndarray) -> tuple[np.ndarray, list[dict]]:
                    """Detect, filter and draw one frame."""
                    d = filter_detections(step(frame), colours=only_colours or None, classes=only_classes or None)
                    return ui.draw_boxes(frame, ui.yolo_items(d)), d
                return process
            line = line_settings("y")
            if line and track_mode == "None" and every == 1:
                ui.note("Line counting needs track IDs: choose ByteTrack or Kalman filter under Video and webcam.")
                line = None
            if source == "Video":
                if st.button("Process video with YOLO", key="y_video"):
                    with st.spinner("Processing video"):
                        run_video_loop(make_process(), video_path, "yolo", max_frames, max_side, line)
            else:
                st.caption("Select Video as the input source to process a video file.")
            run_live_webcam(make_process(), "y", max_side, line)
