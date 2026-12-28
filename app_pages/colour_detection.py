"""
Colour Detection page: classical HSV pipeline, click-to-pick, presets, video and webcam.
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
import streamlit as st

import classical_detection as cd
import evaluation as ev
import ui_components as ui
from config import BLUR_KSIZE, MIN_AREA, MORPH_KSIZE
from app_common import download_png, hue_strip, line_settings, results_panel, run_live_webcam, run_video_loop
from tracking import make_tracker
from utils import bgr_to_rgb


CL_DEFAULTS = {
    "cl_mode": "Preset colours", "cl_colours": list(cd.COLOUR_RANGES),
    "cl_sv_manual": False, "cl_smin": 90, "cl_vmin": 60,
    "cl_hmin": 100, "cl_hmax": 130, "cl_s": (90, 255), "cl_v": (60, 255), "cl_blur": BLUR_KSIZE,
    "cl_kernel": MORPH_KSIZE, "cl_area": MIN_AREA, "cl_enhance": False, "cl_adaptive": False,
    "cl_clutter": False, "cl_shapes": True, "cl_tracker": "Kalman filter",
}
# Allowed values of the settings, used by the widgets' ranges and to check a loaded settings file
CL_LIMITS = {"cl_smin": (0, 255), "cl_vmin": (0, 255), "cl_hmin": (0, 179), "cl_hmax": (0, 179), "cl_s": (0, 255),
             "cl_v": (0, 255), "cl_blur": (1, 15), "cl_kernel": (1, 21), "cl_area": (50, 10000)}
CL_CHOICES = {"cl_mode": ["Preset colours", "Custom HSV range"], "cl_colours": list(cd.COLOUR_RANGES),
              "cl_tracker": ["Kalman filter", "Centroid (original)"]}


def _valid_setting(key: str, value: object) -> bool:
    """True if `value` has the right type and range for the setting `key`."""
    def number(v: object) -> bool:
        """Whole number inside the limits of this setting (True / False do not count as numbers)."""
        lo, hi = CL_LIMITS[key]
        return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi

    default = CL_DEFAULTS[key]
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, tuple):  # a range slider: [low, high]
        return isinstance(value, list) and len(value) == 2 and all(number(v) for v in value) and value[0] <= value[1]
    if isinstance(default, list):
        return isinstance(value, list) and all(v in CL_CHOICES[key] for v in value)
    if key in CL_CHOICES:
        return value in CL_CHOICES[key]
    return number(value) and (key not in ("cl_blur", "cl_kernel") or value % 2 == 1)  # kernels are odd


def parse_settings(data: bytes) -> dict:
    """Read a saved settings file. Raises ValueError with a clear message if it cannot be used."""
    try:
        values = json.loads(data)
    except ValueError:
        raise ValueError("This file is not valid JSON.") from None
    if not isinstance(values, dict):
        raise ValueError("This file does not contain detection settings.")
    values = {k: v for k, v in values.items() if k in CL_DEFAULTS}
    if not values:
        raise ValueError("This file does not contain detection settings.")
    wrong = [k for k, v in values.items() if not _valid_setting(k, v)]
    if wrong:
        raise ValueError(f"Invalid value for: {', '.join(wrong)}.")
    if "cl_smin" in values or "cl_vmin" in values:  # files saved before this switch existed always used the sliders
        values.setdefault("cl_sv_manual", True)
    return values


def apply_settings(values: dict) -> None:
    """Callback: copy saved values into the widgets' session state (runs before the widgets are drawn)."""
    for k, v in values.items():
        if k in CL_DEFAULTS:
            st.session_state[k] = tuple(v) if isinstance(CL_DEFAULTS[k], tuple) else v


def pick_colour(bgr_patch_median: np.ndarray, tolerance: int) -> tuple[int, int, int]:
    """Improvement 17: turn a clicked colour into a custom HSV range (hue +- tolerance, wraps around).

    The widgets already exist in this run, so the values are stored as 'pending' and
    applied at the start of the next run (before the widgets are drawn)."""
    h, s_, v = cv2.cvtColor(np.uint8([[bgr_patch_median]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    st.session_state["pending_settings"] = {
        "cl_mode": "Custom HSV range",
        "cl_hmin": int((h - tolerance) % 180),
        "cl_hmax": int((h + tolerance) % 180),
        "cl_s": (int(max(s_ - 70, 30)), 255),
        "cl_v": (int(max(v - 90, 25)), 255),
    }
    return int(h), int(s_), int(v)


def classical_settings() -> dict:
    """Sidebar parameters for classical detection. Returns a config dict."""
    for k, v in CL_DEFAULTS.items():  # first visit in this browser session: default values
        st.session_state.setdefault(k, v)
    if "pending_settings" in st.session_state:
        apply_settings(st.session_state.pop("pending_settings"))
    cfg = {}
    with st.sidebar.expander("Detection mode", expanded=True):
        cfg["mode"] = st.radio("Mode", ["Preset colours", "Custom HSV range"], label_visibility="collapsed",
                               key="cl_mode")
        if cfg["mode"] == "Preset colours":
            cfg["colours"] = st.multiselect("Colours to detect", list(cd.COLOUR_RANGES), key="cl_colours")
            manual = st.checkbox("Set S and V minimums by hand", key="cl_sv_manual",
                                 help="Off: every colour uses its own minimums from config.py. "
                                      "On: the two sliders apply to all colours.")
            s_min = st.slider("Minimum saturation (S)", 0, 255, help="Rejects grayish pixels.", key="cl_smin",
                              disabled=not manual)
            v_min = st.slider("Minimum value (V)", 0, 255, help="Rejects dark pixels.", key="cl_vmin",
                              disabled=not manual)
            cfg["s_min"], cfg["v_min"] = (s_min, v_min) if manual else (None, None)
        else:
            h_min = st.slider("Hue minimum", 0, 179, key="cl_hmin")
            h_max = st.slider("Hue maximum", 0, 179, key="cl_hmax")
            st.image(bgr_to_rgb(hue_strip(h_min, h_max)), width="stretch",
                     caption="Selected hue range. Minimum above maximum wraps around (for red, use 170 to 10).")
            s = st.slider("Saturation range", 0, 255, key="cl_s")
            v = st.slider("Value range", 0, 255, key="cl_v")
            cfg["lower"], cfg["upper"] = (h_min, s[0], v[0]), (h_max, s[1], v[1])
        cfg["adaptive"] = st.checkbox("Adaptive S and V thresholds", key="cl_adaptive",
                                      help="Derives the minimum S (Otsu) and V (0.25 x 90th percentile) from the "
                                           "image itself. Helps in low light. Overrides the S and V minimums.")
    with st.sidebar.expander("Preprocessing and morphology"):
        cfg["blur"] = st.slider("Gaussian blur kernel", 1, 15, step=2, key="cl_blur")
        cfg["kernel"] = st.slider("Morphology kernel", 1, 21, step=2, help="Opening then closing. 1 disables it.",
                                  key="cl_kernel")
        cfg["min_area"] = st.slider("Minimum object area (px)", 50, 10000, step=50, key="cl_area")
        cfg["enhance"] = st.checkbox("Enhance first (Gray-World and CLAHE)", key="cl_enhance",
                                     help="Helps in low light and under colour casts.")
        cfg["clutter"] = st.checkbox("Clutter filter", key="cl_clutter",
                                     help="Keeps only solid, smooth regions (solidity and texture tests). Removes "
                                          "false detections on busy backgrounds; can also remove textured natural "
                                          "objects such as fruit.")
        cfg["shapes"] = st.checkbox("Show shape names", key="cl_shapes")
    with st.sidebar.expander("Tracking"):
        cfg["tracker"] = st.radio("Tracker", ["Kalman filter", "Centroid (original)"], key="cl_tracker",
                                  help="The Kalman filter predicts each object's motion, so identities survive "
                                       "short occlusions.")
    with st.sidebar.expander("Presets"):  # improvement 18
        saved = {k: st.session_state[k] for k in CL_DEFAULTS}
        st.download_button("Save settings (JSON)", json.dumps(saved, indent=2), "detection_settings.json",
                           "application/json", key="preset_dl")
        up = st.file_uploader("Load settings", type=["json"], key="preset_up")
        if up is not None:
            try:
                values = parse_settings(up.getvalue())
                st.button("Apply loaded settings", on_click=apply_settings, args=(values,), key="preset_apply")
            except ValueError as e:
                st.error(str(e))
    return cfg


def run_classical(frame: np.ndarray, cfg: dict, tracker: object | None = None,
                  timings: dict | None = None) -> tuple[list[dict], dict]:
    """Detect objects with the classical pipeline. Returns (detections, masks).
    timings: optional dict that receives the time of each stage in ms."""
    t0 = time.perf_counter()
    src = ev.enhance_for_detection(frame) if cfg["enhance"] else frame
    if timings is not None and cfg["enhance"]:
        timings["Enhancement"] = (time.perf_counter() - t0) * 1000
    if cfg["mode"] == "Custom HSV range":
        lower, upper = list(cfg["lower"]), list(cfg["upper"])
        if cfg["adaptive"]:
            lower[1], lower[2] = cd.adaptive_sv(cd.preprocess(src, cfg["blur"]))
        dets, raw, cleaned = cd.detect_custom_range(src, lower, upper, cfg["blur"], cfg["kernel"], cfg["min_area"],
                                                    timings=timings)
        for d in dets:
            d["label"] = d["shape"].capitalize() if cfg["shapes"] else "Object"
        masks = {"raw": raw, "cleaned": cleaned}
    else:
        dets, masks = cd.detect_colours(src, cfg["colours"], cfg["s_min"], cfg["v_min"], cfg["blur"], cfg["kernel"],
                                        cfg["min_area"], adaptive=cfg["adaptive"], clutter_filter=cfg["clutter"],
                                        timings=timings)
        for o in dets:
            o["label"] = f"{o['colour'].capitalize()} {o['shape']}" if cfg["shapes"] else o["colour"].capitalize()
    if cfg["mode"] == "Custom HSV range" and cfg["clutter"]:
        t0 = time.perf_counter()
        dets = cd.filter_clutter(dets, src)
        if timings is not None:
            timings["Clutter filter"] = (time.perf_counter() - t0) * 1000
    if tracker is not None:
        tracker.update(dets)
    return dets, masks


def new_tracker(cfg: dict) -> object:
    """Create the tracker chosen in the sidebar (Kalman or the original centroid tracker)."""
    return make_tracker("centroid" if cfg["tracker"].startswith("Centroid") else "kalman")


def render(inp: dict) -> None:
    """Colour Detection page: classical HSV pipeline, click-to-pick, video and webcam."""
    img = inp["img"]
    input_caption = inp["caption"]
    max_side = inp["max_side"]
    source = inp["source"]
    video_path = inp["video_path"]
    cfg = classical_settings()
    mask_names = cfg.get("colours", []) if cfg["mode"] == "Preset colours" else ["raw", "cleaned"]
    with st.sidebar.expander("Morphology explorer"):
        m_name = st.selectbox("Mask", mask_names, index=0) if mask_names else None
        m_k = st.slider("Kernel size", 3, 21, 5, 2, key="morph_k")
        m_it = st.slider("Iterations", 1, 5, 1, key="morph_it")
    if source == "Video":
        with st.sidebar.expander("Video"):
            max_frames = st.slider("Frames to process", 20, 600, 150, 10, key="cl_frames")

    ui.page_header("Colour Detection", "Classical pipeline: HSV thresholding, morphological cleaning, contour "
                                       "analysis and tracking.")
    stages = {}  # time of each stage in ms, filled in by run_classical
    t0 = time.perf_counter()
    dets, masks = run_classical(img, cfg, timings=stages)
    t1 = time.perf_counter()
    annotated = ui.draw_boxes(img, ui.classical_items(dets))
    stages["Drawing"] = (time.perf_counter() - t1) * 1000
    ms = (t1 - t0) * 1000
    combined = np.zeros(img.shape[:2], np.uint8)  # all colour masks together
    for name, m in masks.items():
        if name != "raw":
            combined |= m

    tab_res, tab_pick, tab_masks, tab_video = st.tabs(["Result", "Pick a colour", "Masks and morphology",
                                                       "Video and webcam"])
    with tab_res:
        left, right = st.columns([3, 2], gap="large")
        with left:
            view = st.segmented_control("View", ["Detections", "Compare with original", "Mask"],
                                        default="Detections", key="cl_view", label_visibility="collapsed")
            if view == "Compare with original":
                with ui.card_container():
                    ui.before_after_slider(img, annotated, 600, "Original", "Detections")
                    st.caption("Drag the divider (or use the arrow keys) to compare.")
            elif view == "Mask":
                ui.image_card(combined, "Segmentation mask", input_caption,
                              "White pixels passed the HSV thresholds and the morphological cleaning.")
            else:
                ui.image_card(annotated, "Detection results", input_caption)
            download_png(annotated, "colour_detection.png", "dl_cl")
        with right:
            if not dets:
                ui.note("No objects found. Set lower S and V minimums by hand, switch on adaptive thresholds, or "
                        "reduce the minimum area in the sidebar.")
            results_panel(dets, ms, "classical", stages)

    with tab_pick:
        ui.section_header("Pick a colour", "Click an object in the image to set a custom HSV range around its "
                                           "colour. The detection mode switches to Custom HSV range.")
        p1, p2 = st.columns([3, 2], gap="large")
        with p1, ui.card_container():
            try:
                from streamlit_image_coordinates import streamlit_image_coordinates
            except ImportError:
                streamlit_image_coordinates = None
                st.caption("Install streamlit-image-coordinates to enable clicking on the image.")
            click = (streamlit_image_coordinates(bgr_to_rgb(img), width="stretch", key="pick_click",
                                                 cursor="crosshair") if streamlit_image_coordinates else None)
        with p2:
            tol = st.slider("Hue tolerance (+- levels)", 3, 30, 10, key="pick_tol")
            if click and click.get("unix_time") != st.session_state.get("pick_done"):
                st.session_state["pick_done"] = click.get("unix_time")
                sx, sy = img.shape[1] / click["width"], img.shape[0] / click["height"]
                x, y = int(click["x"] * sx), int(click["y"] * sy)
                patch = img[max(y - 4, 0):y + 5, max(x - 4, 0):x + 5].reshape(-1, 3)
                st.session_state["pick_result"] = (x, y, pick_colour(np.median(patch, axis=0), tol))
                st.rerun()
            if "pick_result" in st.session_state:
                x, y, (h, s_, v) = st.session_state["pick_result"]
                ui.kv_card("Picked colour", [("Pixel", f"({x}, {y})"), ("Hue", h), ("Saturation", s_), ("Value", v),
                                             ("Range set",
                                              f"H {st.session_state.cl_hmin} to {st.session_state.cl_hmax}")])
            else:
                ui.note("No colour picked yet. The median of a 9 x 9 patch around the click is used.")

    with tab_masks:
        ui.section_header("Segmentation masks", "Binary masks after thresholding and morphology. White pixels "
                                                "belong to the selected colour.")
        shown = [("Masked image", cv2.bitwise_and(img, img, mask=combined))] + \
                [(f"Mask: {n}", m) for n, m in list(masks.items())[:3]]
        for col, (title, m) in zip(st.columns(4), shown):
            ui.image_card(m, title, target=col)

        ui.section_header("Morphology explorer", "The selected mask under each morphological operation "
                                                 "(kernel and iterations are set in the sidebar).")
        if m_name and m_name in masks:
            ops = ["erosion", "dilation", "opening", "closing", "gradient"]
            for col, op in zip(st.columns(len(ops)), ops):
                result = cd.morph(masks[m_name], op, m_k, m_it)
                ui.image_card(result, op.capitalize(), f"{int((result > 0).mean() * 100)}% white", target=col)
        else:
            ui.note("Select at least one colour to use the morphology explorer.")

    with tab_video:
        ui.section_header("Real-time tracking", "Detection and tracking (Kalman filter or centroid, chosen in the "
                                                "sidebar) with motion trails on a video or the live webcam.")
        with ui.card_container():
            def process(frame: np.ndarray, tracker: object) -> tuple[np.ndarray, list[dict]]:
                """Detect, draw boxes and trails on one frame."""
                d, _ = run_classical(frame, cfg, tracker)
                out = ui.draw_boxes(frame, ui.classical_items(d))
                tracker.draw_trails(out)
                return out, d
            line = line_settings("cl")
            if source == "Video":
                if st.button("Process video with tracking", key="cl_video"):
                    tracker = new_tracker(cfg)
                    with st.spinner("Processing video"):
                        run_video_loop(lambda f: process(f, tracker), video_path, "classical", max_frames, max_side,
                                       line)
            else:
                st.caption("Select Video as the input source to process a video file.")
            live_tracker = new_tracker(cfg)
            run_live_webcam(lambda f: process(f, live_tracker), "cl", max_side, line)
