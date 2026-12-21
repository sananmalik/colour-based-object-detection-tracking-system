"""
app.py
------
Streamlit dashboard for the project.

Run:   streamlit run app.py

Pages (sidebar navigation): Home, Colour Spaces, Enhancement, Colour Detection,
YOLO Detection, Comparison, About. All parameters are in the sidebar, grouped in
expandable sections; the main area shows results only. Styling lives in
styles.py and reusable pieces in ui_components.py.
"""

import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import classical_detection as cd
import colour_processing as cp
import evaluation as ev
import ui_components as ui
from tracking import make_tracker
from utils import (DRAW_COLOURS, OUTPUT_DIR, SAMPLE_DIR, FPSCounter, ThreadedCapture, bgr_to_rgb,
                   image_to_png_bytes, load_image, load_image_from_bytes, make_test_image, make_test_video,
                   resize_keep_aspect, time_function)

# ---------------------------------------------------------------------------
# Project details (edit here)
# ---------------------------------------------------------------------------
PROJECT_TITLE = "Colour-Based Object Detection and Tracking System"
SUBTITLE = "A comparison of classical digital image processing and deep learning for colour object detection"
TEAM = [("Naveed Ahmed", "Team member"), ("Muhammad Zeeshan", "Team member"), ("Sanan Malik", "Team member")]
CLASS_NAME = "CS 5A"
COURSE = "Digital Image Processing"
INSTRUCTOR = "Sir Sehryar Ahmad Khan"

PAGES = ["Home", "Colour Spaces", "Enhancement", "Colour Detection", "YOLO Detection", "Comparison", "About"]
METHOD_COLOURS = {"RGB threshold": ui.SERIES[0], "HSV threshold": ui.SERIES[1],
                  "HSV + enhancement": ui.SERIES[2], "HSV improved": ui.SERIES[3],
                  "YOLOv8n + K-Means": ui.SERIES[4], "YOLOv8n fine-tuned": ui.SERIES[5]}
ALGORITHMS = [
    ("Colour space conversion (RGB, HSV, LAB, YCrCb, Gray)", "Colour Spaces", "OpenCV; HSV and Gray also in NumPy"),
    ("Histogram equalization", "Colour Spaces", "NumPy (from scratch) and OpenCV"),
    ("Gamma correction", "Enhancement", "Look-up table"),
    ("Contrast stretching", "Enhancement", "NumPy"),
    ("CLAHE on the L channel", "Enhancement", "OpenCV"),
    ("Gray-World white balance", "Enhancement", "NumPy"),
    ("Gaussian filter", "Enhancement", "OpenCV"),
    ("Median filter", "Enhancement", "OpenCV"),
    ("Bilateral filter", "Enhancement", "OpenCV"),
    ("Pseudo-colouring", "Enhancement", "OpenCV and NumPy look-up table"),
    ("HSV colour thresholding", "Colour Detection", "OpenCV"),
    ("Morphological operations", "Colour Detection", "OpenCV"),
    ("Contour analysis and image moments", "Colour Detection", "OpenCV"),
    ("Shape classification (Douglas-Peucker)", "Colour Detection", "OpenCV"),
    ("Centroid tracking", "Colour Detection", "Python / NumPy"),
    ("Adaptive S and V thresholds (Otsu, percentiles)", "Colour Detection", "OpenCV and NumPy"),
    ("Clutter filter (solidity, Laplacian texture, noise estimate)", "Colour Detection", "OpenCV and NumPy"),
    ("Kalman filter tracking with Hungarian assignment", "Colour Detection", "OpenCV and lap"),
    ("K-Means clustering", "YOLO Detection", "NumPy (from scratch)"),
    ("Colour naming in CIELAB", "YOLO Detection", "OpenCV and NumPy"),
    ("YOLOv8n object detection", "YOLO Detection", "Ultralytics"),
    ("YOLOv8n fine-tuning (transfer learning)", "YOLO Detection", "Ultralytics"),
    ("ByteTrack multi-object tracking", "YOLO Detection", "Ultralytics"),
    ("ONNX Runtime inference", "YOLO Detection", "ONNX Runtime"),
]

st.set_page_config(page_title="Colour Detection and Tracking", page_icon=None, layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()


# ===========================================================================
# Helpers
# ===========================================================================
@st.cache_resource(show_spinner="Exporting the model to ONNX (once)")
def _onnx_file(model_path, imgsz):
    from yolo_detection import export_onnx
    return str(export_onnx(model_path, imgsz))


@st.cache_resource(show_spinner="Loading the YOLOv8n model")
def _load_yolo(model_path, imgsz):
    from yolo_detection import YOLODetector
    return YOLODetector(model_path, imgsz=imgsz)


def get_yolo(imgsz, conf, model_path=None, naming="hsv", use_onnx=False):
    """Cached detector; ONNX models are exported once per model and size (improvement 9)."""
    from yolo_detection import DEFAULT_MODEL
    model_path = model_path or DEFAULT_MODEL
    if use_onnx:
        model_path = _onnx_file(model_path, imgsz)
    det = _load_yolo(model_path, imgsz)
    det.conf, det.naming = conf, naming
    return det


def yolo_available():
    """Return True if the ultralytics package can be imported."""
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


def download_png(img, filename, key):
    """Show a download button for an image as PNG."""
    st.download_button("Download result (PNG)", image_to_png_bytes(img), file_name=filename,
                       mime="image/png", key=key)


def hue_strip(h_min, h_max, width=360, height=18):
    """Hue bar with the selected range highlighted (helps when choosing H sliders)."""
    h = np.tile(np.linspace(0, 179, width).astype(np.uint8), (height, 1))
    strip = cv2.cvtColor(np.dstack([h, np.full_like(h, 255), np.full_like(h, 255)]), cv2.COLOR_HSV2BGR)
    sel = (h >= h_min) & (h <= h_max) if h_min <= h_max else (h >= h_min) | (h <= h_max)
    strip[~sel] = (strip[~sel] * 0.22).astype(np.uint8)
    return strip


def histogram_fig(img, space, title):
    """Interactive per-channel histogram for one colour space."""
    data = cp.convert_colour_spaces(img)[space]
    names = list(data["channels"])
    if space == "RGB":
        colours = [ui.CHANNEL_COLOURS[n] for n in names]
    elif space == "Gray":
        colours = [ui.NEUTRAL]
    else:
        colours = ui.SERIES[:3]
    fig = go.Figure()
    x = np.arange(256)
    for h, c, n in zip(cp.compute_histograms(data["image"]), colours, names):
        fig.add_trace(go.Scatter(x=x, y=h, mode="lines", name=n, line=dict(color=c, width=2),
                                 hovertemplate=f"{n}: value %{{x}}<br>%{{y:,.0f}} pixels<extra></extra>"))
    ui.style_fig(fig, 300, title, "Pixel value", "Pixel count")
    fig.update_xaxes(range=[0, 255])
    return fig


def v_histogram_fig(before, after, title):
    """Brightness (V of HSV, or gray level) histogram before vs after an operation."""
    def v(img):
        return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    fig = go.Figure()
    for img, name, colour in [(before, "Before", ui.SERIES[0]), (after, "After", ui.SERIES[1])]:
        h = cp.compute_histograms(v(img))[0]
        fig.add_trace(go.Scatter(x=np.arange(256), y=h, mode="lines", name=name, line=dict(color=colour, width=2),
                                 hovertemplate=f"{name}: value %{{x}}<br>%{{y:,.0f}} pixels<extra></extra>"))
    ui.style_fig(fig, 280, title, "Brightness value", "Pixel count")
    fig.update_xaxes(range=[0, 255])
    return fig


def brightness_stats(img):
    """Mean and standard deviation of brightness (the V channel for colour images)."""
    v = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    return float(v.mean()), float(v.std())


BOX_COL = "Box x1,y1,x2,y2"


def detection_rows(dets, kind):
    """Rows for the detection table."""
    rows = []
    for i, d in enumerate(dets, start=1):
        if kind == "classical":
            x, y, w, h = d["bbox"]
            box, conf = (x, y, x + w, y + h), "n/a"
        else:
            box, conf = d["bbox"], f"{d['conf'] * 100:.0f}%"
        colour = d.get("colour", "")
        row = {"#": i, "Label": d["label"],
               "Colour": f'{ui.swatch(DRAW_COLOURS.get(colour, (200, 200, 200)))} {colour}',
               "Conf.": conf, BOX_COL: '<span class="mono">{},{},{},{}</span>'.format(*[int(v) for v in box])}
        if kind == "yolo":
            row["Palette"] = '<span class="pal">' + "".join(
                f'<span class="swatch" style="width:{max(int(p["share"] * 48), 4)}px;border-radius:2px;'
                f'background: rgb{tuple(p["bgr"][::-1])};"></span>' for p in d["palette"]) + "</span>"
        rows.append(row)
    return rows


def results_panel(dets, ms, kind):
    """Right-hand results panel: metric cards, per-colour counts and the detection table."""
    counts = cd.count_by_colour(dets)
    ui.metric_row([("Objects", len(dets), "", "after filtering"),
                   ("Colours", len(counts), "", "distinct colour labels")], 2)
    ui.metric_row([("Processing time", f"{ms:.1f}", "ms", "per image"),
                   ("Throughput", f"{1000 / max(ms, 1e-3):.0f}", "FPS", "1000 / time")], 2)
    if counts:
        ui.kv_card("Objects per colour",
                   [(f'{ui.swatch(DRAW_COLOURS.get(c, (200, 200, 200)))} {c}', n) for c, n in counts.items()])
    cols = ["#", "Label", "Colour", "Conf.", BOX_COL] + (["Palette"] if kind == "yolo" else [])
    ui.html_table(detection_rows(dets, kind), cols, numeric=("#",), scroll=True,
                  html_cols=("Colour", BOX_COL, "Palette"),
                  title="Detections")
    if dets:  # improvement 19: export the table
        st.download_button("Download detections (CSV)", detections_csv(dets, kind), f"{kind}_detections.csv",
                           "text/csv", key=f"csv_{kind}")


def detections_csv(dets, kind):
    """Plain table of detections for spreadsheets: label, colour, confidence, box, centroid, area."""
    rows = []
    for i, d in enumerate(dets, start=1):
        if kind == "classical":
            x, y, w, h = d["bbox"]
            x1, y1, x2, y2 = x, y, x + w, y + h
        else:
            x1, y1, x2, y2 = d["bbox"]
        rows.append({"id": i, "label": d["label"], "colour": d.get("colour", ""),
                     "class": d.get("class_name", d.get("shape", "")),
                     "confidence": round(d["conf"], 4) if "conf" in d else "",
                     "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                     "centroid_x": int(d["centroid"][0]), "centroid_y": int(d["centroid"][1]),
                     "area_px": int(d.get("area", (x2 - x1) * (y2 - y1)))})
    return pd.DataFrame(rows).to_csv(index=False).encode()


def run_video_loop(process, path, prefix, max_frames, max_side):
    """Play a video through process(frame) -> annotated frame, with live preview and download."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        st.error("The video could not be opened.")
        return
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
    holder, info, bar = st.empty(), st.empty(), st.progress(0.0)
    fpsc, writer, n = FPSCounter(), None, 0
    out_path = Path(tempfile.gettempdir()) / f"{prefix}_result.mp4"
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize_keep_aspect(frame, max_side)
        out = ui.draw_fps(process(frame), fpsc.tick())
        if writer is None:
            h, w = out.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
        writer.write(out)
        holder.image(bgr_to_rgb(out), width="stretch")
        n += 1
        bar.progress(min(n / min(total, max_frames), 1.0))
        info.caption(f"Frame {n} of {min(total, max_frames)}")
    cap.release()
    if writer is not None:
        writer.release()
        st.toast(f"Video processed: {n} frames.")
        st.download_button("Download processed video (MP4)", out_path.read_bytes(), file_name=out_path.name,
                           mime="video/mp4", key=f"{prefix}_dlvid")


def run_live_webcam(process, prefix, max_side):
    """Live webcam loop on the computer running Streamlit, with FPS overlay and LIVE status."""
    run = st.toggle("Start live webcam", key=f"{prefix}_live")
    if not run:
        st.caption("Reads camera 0 on the computer running this app. Switch off to stop.")
        return
    cap = ThreadedCapture(0)  # improvement 11: frames are read in a background thread
    if not cap.isOpened():
        cap.release()
        st.error("No camera was found on the computer running this app.")
        return
    ui.live_indicator()
    holder, fpsc = st.empty(), FPSCounter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if cap.running:  # no new frame yet
                    time.sleep(0.003)
                    continue
                st.warning("The camera stopped sending frames.")
                break
            frame = resize_keep_aspect(frame, max_side)
            holder.image(bgr_to_rgb(ui.draw_fps(process(frame), fpsc.tick())), width="stretch")
            time.sleep(0.001)
    finally:
        cap.release()


# ===========================================================================
# Sidebar: navigation and input
# ===========================================================================
st.sidebar.markdown('<div class="sb-title">Colour Detection and Tracking</div>'
                    f'<div class="sb-sub">{COURSE} &middot; {CLASS_NAME}</div>', unsafe_allow_html=True)
ui.sidebar_label("Navigation")
page = st.sidebar.radio("Navigation", PAGES, key="nav", label_visibility="collapsed")

ui.sidebar_label("Settings")
with st.sidebar.expander("Input source", expanded=True):
    source = st.radio("Source", ["Sample images", "Upload image", "Webcam", "Video"], label_visibility="collapsed")
    img, video_path = None, None
    if source == "Sample images":
        samples = {"Fruits (photo)": "fruits.jpg", "Street scene with bus (photo)": "bus.jpg",
                   "Football players (photo)": "zidane.jpg", "Baboon (photo)": "baboon.jpg",
                   "Coloured shapes (synthetic)": "__shapes__", "Cluttered scene (synthetic)": "__clutter__"}
        key = samples[st.selectbox("Sample image", list(samples))]
    elif source == "Upload image":
        upload = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    elif source == "Webcam":
        st.caption("Take a snapshot with the browser camera. Live processing is available on the "
                   "Colour Detection and YOLO Detection pages.")
        shot = st.camera_input("Webcam snapshot", label_visibility="collapsed")
    else:
        video_upload = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])

with st.sidebar.expander("Image size and lighting"):
    max_side = st.slider("Maximum image side (px)", 320, 1280, 720, 40,
                         help="Large images are reduced to keep processing fast on a CPU.")
    condition = st.selectbox("Simulated lighting condition", list(ev.CONDITIONS),
                             help="The same conditions used in the evaluation (Part 3).")

# ---- load the input image -----------------------------------------------------
if source == "Sample images":
    if key == "__shapes__":
        img = make_test_image()
    elif key == "__clutter__":
        img = ev.make_scene(7, clutter=True)[0]
    else:
        path = SAMPLE_DIR / key
        if not path.exists() and key in ("bus.jpg", "zidane.jpg"):
            ev._real_images()  # copies the Ultralytics sample images if the package is installed
        img = load_image(path, max_side) if path.exists() else make_test_image()
elif source == "Upload image" and upload is not None:
    img = load_image_from_bytes(upload.getvalue(), max_side)
elif source == "Webcam" and shot is not None:
    img = load_image_from_bytes(shot.getvalue(), max_side)
elif source == "Video":
    if video_upload is not None:
        tmp = Path(tempfile.gettempdir()) / f"upload_{video_upload.name}"
        tmp.write_bytes(video_upload.getvalue())
        video_path = str(tmp)
    else:
        video_path = str(make_test_video())
    cap = cv2.VideoCapture(video_path)
    ok, first = cap.read()
    cap.release()
    img = resize_keep_aspect(first, max_side) if ok else None

if img is not None and condition != "normal":
    img = ev.CONDITIONS[condition](img, np.random.default_rng(0))

# ===========================================================================
# Header
# ===========================================================================
ui.hero(PROJECT_TITLE, SUBTITLE,
        f"{', '.join(n for n, _ in TEAM)}  |  {CLASS_NAME}  |  {COURSE}  |  Instructor: {INSTRUCTOR}")

if img is None and page != "About":
    ui.page_header(page, "No input image is selected.")
    ui.info_card("Select an input", "Choose a sample image, upload an image or take a webcam snapshot in the "
                 "<b>Input source</b> section of the sidebar.")
    st.stop()

input_caption = f"{img.shape[1]} x {img.shape[0]} px" if img is not None else ""
input_title = "Input image" + (f" ({condition})" if condition != "normal" else "")


# ===========================================================================
# Page: Home
# ===========================================================================
def page_home():
    """Home page: project overview and the current input image."""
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
        ("Detection", "Contours and moments, or YOLOv8n"),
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
            {"Page": "YOLO Detection", "Content": "YOLOv8n with K-Means dominant colour and filtering"},
            {"Page": "Comparison", "Content": "Accuracy, speed and robustness of all methods"},
            {"Page": "About", "Content": "Team, course details and technologies"},
        ], ["Page", "Content"], title="Project modules")


# ===========================================================================
# Page: Colour spaces
# ===========================================================================
def page_colour_spaces():
    """Colour Spaces page: channels, histograms and from-scratch vs OpenCV."""
    with st.sidebar.expander("Colour space", expanded=True):
        space = st.radio("Colour space", list(cp.CHANNEL_INFO), label_visibility="collapsed")
    ui.page_header("Colour Space Conversion", "The input image in five colour spaces, with each channel shown "
                                              "separately.")
    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        ui.image_card(img, input_title, input_caption, cp.CHANNEL_INFO[space]["_about"])
    with c2:
        with ui.card_container():
            ui.show_fig(histogram_fig(img, space, f"{space} histogram"))

    ui.section_header(f"{space} channels", "Each channel displayed as a grayscale image.")
    data = cp.convert_colour_spaces(img)[space]
    channels = list(data["channels"].items())
    cols = st.columns(3)
    for col, (name, ch) in zip(cols, channels):
        ui.image_card(ch, f"{space}: {name}", f"range {int(ch.min())}-{int(ch.max())}",
                      cp.CHANNEL_INFO[space][name], target=col)
    if space == "HSV":
        ui.image_card(cp.hue_channel_visual(img), "Hue in colour", "S and V set to maximum",
                      "Shows only the hue of each pixel, which is what HSV thresholding uses.", target=cols[0])

    ui.section_header("Histogram equalization", "Equalizing R, G and B separately compared with equalizing only "
                                                "the V channel of HSV.")
    eq_rgb, eq_v = cp.equalize_rgb_separately(img), cp.equalize_hsv_v(img)
    s_rgb, s_v = cp.mean_hue_shift(img, eq_rgb), cp.mean_hue_shift(img, eq_v)
    e1, e2, e3 = st.columns(3)
    ui.image_card(img, "Original", target=e1)
    ui.image_card(eq_rgb, "R, G and B equalized separately", f"hue shift {s_rgb:.1f} deg", target=e2)
    ui.image_card(eq_v, "V channel equalized", f"hue shift {s_v:.1f} deg", target=e3)
    ui.metric_row([("Mean hue shift, RGB method", f"{s_rgb:.1f}", "deg", "colours change"),
                   ("Mean hue shift, V method", f"{s_v:.1f}", "deg", "colours preserved"),
                   ("Interpretation", "R:G:B ratio", "", "separate curves per channel change the hue")])
    download_png(eq_v, "equalized_v_channel.png", "dl_eq")

    ui.section_header("From-scratch implementations", "NumPy versions of three operations compared with OpenCV "
                                                      "for speed and agreement.")
    if st.button("Run comparison", key="scratch_btn"):
        with st.spinner("Timing the NumPy and OpenCV implementations"):
            rows = cp.compare_scratch_vs_opencv(img, repeats=5)
        ui.html_table([{"Operation": r["operation"], "NumPy (ms)": f"{r['time_scratch_ms']:.2f}",
                        "OpenCV (ms)": f"{r['time_opencv_ms']:.3f}", "OpenCV faster by": f"{r['speedup']:.0f}x",
                        "Mean abs. difference": f"{r['mean_abs_diff']:.3f}",
                        "Pixels within 1 level": f"{r['pct_pixels_within_1']:.2f}%"} for r in rows],
                      ["Operation", "NumPy (ms)", "OpenCV (ms)", "OpenCV faster by", "Mean abs. difference",
                       "Pixels within 1 level"],
                      numeric=("NumPy (ms)", "OpenCV (ms)", "OpenCV faster by", "Mean abs. difference",
                               "Pixels within 1 level"), title="Results")
        s1, s2 = st.columns(2)
        ui.image_card(rows[1]["scratch_output"][:, :, 0], "Hue from NumPy implementation", target=s1)
        ui.image_card(rows[1]["opencv_output"][:, :, 0], "Hue from cv2.cvtColor", target=s2)
        st.toast("Comparison complete.")


# ===========================================================================
# Page: Enhancement
# ===========================================================================
METHOD_NOTES = {
    "Gamma correction": "out = 255 x (in / 255)^(1 / gamma). Gamma above 1 brightens dark regions; below 1 "
                        "darkens. Implemented with a 256-entry look-up table.",
    "Contrast stretching": "Linear mapping of the chosen percentile range to 0-255. Stretching only V keeps "
                           "the colours unchanged.",
    "CLAHE (L channel of LAB)": "Each tile is equalized separately and the histogram is clipped, so local "
                                "contrast improves without amplifying noise. Only L is changed.",
    "Gray-World white balance": "Assumes the average scene colour is gray and scales each channel by "
                                "mean_gray / mean_channel to remove colour casts.",
    "Noise filtering": "Gaussian: weighted average. Median: neighbourhood median, best for salt-and-pepper "
                       "noise. Bilateral: weights by distance and colour similarity, preserving edges.",
    "Pseudo-colouring": "Each gray level is mapped to a colour through a look-up table, which makes small "
                        "intensity differences easier to see.",
}


def page_enhancement():
    """Enhancement page: gamma, stretching, CLAHE, white balance, filters, pseudo-colour."""
    psnr_vals = None
    with st.sidebar.expander("Operation", expanded=True):
        op = st.selectbox("Operation", list(METHOD_NOTES))
        before, out = img, img
        if op == "Gamma correction":
            out = cp.gamma_correction(img, st.slider("Gamma", 0.2, 3.0, 1.8, 0.1))
        elif op == "Contrast stretching":
            lo, hi = st.slider("Percentiles mapped to 0 and 255", 0, 100, (2, 98))
            keep = st.checkbox("Stretch V only (preserve colours)", True)
            out = cp.contrast_stretching(img, lo, max(hi, lo + 1), keep)
        elif op == "CLAHE (L channel of LAB)":
            out = cp.clahe_on_lab(img, st.slider("Clip limit", 0.5, 8.0, 2.0, 0.5),
                                  st.slider("Tile grid size", 2, 16, 8))
        elif op == "Gray-World white balance":
            if st.checkbox("Add a warm colour cast first", True):
                before = cp.add_colour_cast(img)
            out = cp.gray_world_white_balance(before)
        elif op == "Noise filtering":
            noise = st.selectbox("Noise added before filtering", ["Gaussian", "Salt and pepper", "None"])
            if noise == "Gaussian":
                before = cp.add_gaussian_noise(img, st.slider("Noise standard deviation", 5, 60, 20))
            elif noise == "Salt and pepper":
                before = cp.add_salt_pepper_noise(img, st.slider("Noise amount", 0.01, 0.2, 0.04, 0.01))
            filt = st.radio("Filter", ["Gaussian", "Median", "Bilateral"], horizontal=True)
            if filt == "Bilateral":
                out = cp.bilateral_filter(before, st.slider("Diameter", 3, 21, 9, 2),
                                          st.slider("Sigma colour", 10, 200, 75), st.slider("Sigma space", 10, 200, 75))
            else:
                k = st.slider("Kernel size", 3, 21, 5, 2)
                out = cp.gaussian_filter(before, k) if filt == "Gaussian" else cp.median_filter(before, k)
            psnr_vals = (cp.psnr(img, before), cp.psnr(img, out))
        else:
            cmap = st.selectbox("Colour map", list(cp.COLORMAPS) + ["Hand-made heat map (NumPy)"])
            before = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            out = cp.pseudo_colour_scratch(before) if cmap.startswith("Hand") else cp.pseudo_colour(before, cmap)
    with st.sidebar.expander("Display"):
        view = st.radio("Before and after view", ["Slider", "Side by side"], horizontal=True)
        width = st.slider("Slider width (px)", 500, 1300, 860, 20)

    ui.page_header("Image Enhancement and Filtering", "Point operations, adaptive equalization, white balance, "
                                                      "noise filtering and pseudo-colouring.")
    c1, c2 = st.columns([3, 1], gap="large")
    with c1:
        if view == "Slider":
            b_img = cv2.cvtColor(before, cv2.COLOR_GRAY2BGR) if before.ndim == 2 else before
            with ui.card_container():
                ui.before_after_slider(b_img, out, width)
                st.caption(f"{op}. Drag the divider (or use the arrow keys) to compare.")
        else:
            s1, s2 = st.columns(2)
            ui.image_card(before, "Before", target=s1)
            ui.image_card(out, "After", op, target=s2)
    with c2:
        mb, sb = brightness_stats(before)
        ma, sa = brightness_stats(out)
        ui.metric_row([("Mean brightness", f"{ma:.0f}", "", f"before {mb:.0f}")], 1)
        ui.metric_row([("Contrast (std. dev.)", f"{sa:.0f}", "", f"before {sb:.0f}")], 1)
        if psnr_vals:
            ui.metric_row([("PSNR", f"{psnr_vals[1]:.1f}", "dB", f"before filtering {psnr_vals[0]:.1f} dB")], 1)
        ui.info_card("Method", METHOD_NOTES[op])
        download_png(out, "enhancement_result.png", "dl_enh")

    ui.section_header("Brightness histogram", "Distribution of the V channel (or gray level) before and after "
                                              "the operation.")
    with ui.card_container():
        ui.show_fig(v_histogram_fig(before, out, None))


# ===========================================================================
# Page: Colour detection
# ===========================================================================
# Session-state keys of the classical settings (used by presets and click-to-pick)
CL_DEFAULTS = {
    "cl_mode": "Preset colours", "cl_colours": list(cd.COLOUR_RANGES), "cl_smin": 90, "cl_vmin": 60,
    "cl_hmin": 100, "cl_hmax": 130, "cl_s": (90, 255), "cl_v": (60, 255), "cl_blur": 5, "cl_kernel": 5,
    "cl_area": 800, "cl_enhance": False, "cl_adaptive": False, "cl_clutter": False, "cl_shapes": True,
    "cl_tracker": "Kalman filter",
}
for _k, _v in CL_DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def apply_settings(values):
    """Callback: copy saved values into the widgets' session state (runs before the widgets are drawn)."""
    for k, v in values.items():
        if k in CL_DEFAULTS:
            st.session_state[k] = tuple(v) if isinstance(CL_DEFAULTS[k], tuple) else v


def pick_colour(bgr_patch_median, tolerance):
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


def classical_settings():
    """Sidebar parameters for classical detection. Returns a config dict."""
    if "pending_settings" in st.session_state:
        apply_settings(st.session_state.pop("pending_settings"))
    cfg = {}
    with st.sidebar.expander("Detection mode", expanded=True):
        cfg["mode"] = st.radio("Mode", ["Preset colours", "Custom HSV range"], label_visibility="collapsed",
                               key="cl_mode")
        if cfg["mode"] == "Preset colours":
            cfg["colours"] = st.multiselect("Colours to detect", list(cd.COLOUR_RANGES), key="cl_colours")
            cfg["s_min"] = st.slider("Minimum saturation (S)", 0, 255, help="Rejects grayish pixels.", key="cl_smin")
            cfg["v_min"] = st.slider("Minimum value (V)", 0, 255, help="Rejects dark pixels.", key="cl_vmin")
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
                values = json.loads(up.getvalue())
                st.button("Apply loaded settings", on_click=apply_settings, args=(values,), key="preset_apply")
            except ValueError:
                st.error("This file is not valid JSON.")
    return cfg


def run_classical(frame, cfg, tracker=None):
    """Detect objects with the classical pipeline. Returns (detections, masks)."""
    src = ev.enhance_for_detection(frame) if cfg["enhance"] else frame
    if cfg["mode"] == "Custom HSV range":
        lower, upper = list(cfg["lower"]), list(cfg["upper"])
        if cfg["adaptive"]:
            lower[1], lower[2] = cd.adaptive_sv(cd.preprocess(src, cfg["blur"]))
        dets, raw, cleaned = cd.detect_custom_range(src, lower, upper, cfg["blur"], cfg["kernel"], cfg["min_area"])
        for d in dets:
            d["label"] = d["shape"].capitalize() if cfg["shapes"] else "Object"
        masks = {"raw": raw, "cleaned": cleaned}
    else:
        hsv = cd.preprocess(src, cfg["blur"])
        s_min, v_min = cd.adaptive_sv(hsv) if cfg["adaptive"] else (cfg["s_min"], cfg["v_min"])
        dets, masks = [], {}
        for c in cfg["colours"]:
            m = cd.clean_mask(cd.colour_mask(hsv, c, s_min, v_min), cfg["kernel"])
            masks[c] = m
            for o in cd.find_objects(m, cfg["min_area"]):
                o["colour"] = c
                o["label"] = f"{c.capitalize()} {o['shape']}" if cfg["shapes"] else c.capitalize()
                dets.append(o)
    if cfg["clutter"]:
        dets = cd.filter_clutter(dets, src)
    if tracker is not None:
        tracker.update(dets)
    return dets, masks


def new_tracker(cfg):
    """Create the tracker chosen in the sidebar (Kalman or the original centroid tracker)."""
    return make_tracker("centroid" if cfg["tracker"].startswith("Centroid") else "kalman")


def page_colour_detection():
    """Colour Detection page: classical HSV pipeline, click-to-pick, video and webcam."""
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
    t0 = time.perf_counter()
    dets, masks = run_classical(img, cfg)
    ms = (time.perf_counter() - t0) * 1000
    annotated = ui.draw_boxes(img, ui.classical_items(dets))

    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.image_card(annotated, "Detection results", input_caption)
        download_png(annotated, "colour_detection.png", "dl_cl")
    with right:
        results_panel(dets, ms, "classical")

    ui.section_header("Pick a colour", "Click an object in the image to set a custom HSV range around its "
                                       "colour. The detection mode switches to Custom HSV range.")
    p1, p2 = st.columns([3, 2], gap="large")
    with p1, ui.card_container():
        try:
            from streamlit_image_coordinates import streamlit_image_coordinates
        except ImportError:
            streamlit_image_coordinates = None
            st.caption("Install streamlit-image-coordinates to enable clicking on the image.")
        click = (streamlit_image_coordinates(bgr_to_rgb(img), width="stretch", key="pick_click", cursor="crosshair")
                 if streamlit_image_coordinates else None)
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
                                         ("Range set", f"H {st.session_state.cl_hmin} to {st.session_state.cl_hmax}")])
        else:
            ui.note("No colour picked yet. The median of a 9 x 9 patch around the click is used.")

    ui.section_header("Segmentation masks", "Binary masks after thresholding and morphology. White pixels belong "
                                            "to the selected colour.")
    combined = np.zeros(img.shape[:2], np.uint8)
    for name, m in masks.items():
        if name != "raw":
            combined |= m
    shown = [("Masked image", cv2.bitwise_and(img, img, mask=combined))] + \
            [(f"Mask: {n}", m) for n, m in list(masks.items())[:3]]
    for col, (title, m) in zip(st.columns(4), shown):
        ui.image_card(m, title, target=col)

    ui.section_header("Morphology explorer", "The selected mask under each morphological operation "
                                             "(kernel and iterations are set in the sidebar).")
    if m_name and m_name in masks:
        ops = ["erosion", "dilation", "opening", "closing", "gradient"]
        for col, op in zip(st.columns(len(ops)), ops):
            ui.image_card(cd.morph(masks[m_name], op, m_k, m_it), op.capitalize(),
                          f"{int((cd.morph(masks[m_name], op, m_k, m_it) > 0).mean() * 100)}% white", target=col)
    else:
        ui.note("Select at least one colour to use the morphology explorer.")

    ui.section_header("Real-time tracking", "Detection and tracking (Kalman filter or centroid, chosen in the "
                                            "sidebar) with motion trails on a video or the live webcam.")
    with ui.card_container():
        def process(frame, tracker):
            d, _ = run_classical(frame, cfg, tracker)
            out = ui.draw_boxes(frame, ui.classical_items(d))
            tracker.draw_trails(out)
            return out
        if source == "Video":
            if st.button("Process video with tracking", key="cl_video"):
                tracker = new_tracker(cfg)
                with st.spinner("Processing video"):
                    run_video_loop(lambda f: process(f, tracker), video_path, "classical", max_frames, max_side)
        else:
            st.caption("Select Video as the input source to process a video file.")
        live_tracker = new_tracker(cfg)
        run_live_webcam(lambda f: process(f, live_tracker), "cl", max_side)


# ===========================================================================
# Page: YOLO detection
# ===========================================================================
def page_yolo():
    """YOLO Detection page: YOLOv8 + K-Means colour, ONNX, ByteTrack / Kalman, frame skipping."""
    ui.page_header("YOLO Detection", "YOLOv8n object detection with the dominant colour of each object found by "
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
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
        imgsz = st.select_slider("Input size (px)", [320, 416, 512, 640], 640, help="Smaller is faster.")
        k = st.slider("K-Means clusters (k)", 2, 6, 3)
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

    with st.spinner("Running YOLOv8 detection"):
        t0 = time.perf_counter()
        all_dets = det.detect(img, k=k)
        ms = (time.perf_counter() - t0) * 1000
    dets = filter_detections(all_dets, colours=only_colours or None, classes=only_classes or None)
    annotated = ui.draw_boxes(img, ui.yolo_items(dets))

    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.image_card(annotated, "Detection results", f"{len(dets)} of {len(all_dets)} detections shown")
        download_png(annotated, "yolo_detection.png", "dl_yolo")
    with right:
        results_panel(dets, ms, "yolo")
        if not dets:
            ui.note("No objects match. The COCO model recognises 80 everyday classes (person, car, bottle and "
                    "others); the fine-tuned model recognises the four shapes.")

    ui.section_header("Video and live webcam", "YOLOv8 detection with colour labels and optional tracking on a "
                                               "video or the live webcam.")
    with ui.card_container():
        def make_step():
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

        def make_process():
            step = make_step()

            def process(frame):
                d = filter_detections(step(frame), colours=only_colours or None, classes=only_classes or None)
                return ui.draw_boxes(frame, ui.yolo_items(d))
            return process
        if source == "Video":
            if st.button("Process video with YOLO", key="y_video"):
                with st.spinner("Processing video"):
                    run_video_loop(make_process(), video_path, "yolo", max_frames, max_side)
        else:
            st.caption("Select Video as the input source to process a video file.")
        run_live_webcam(make_process(), "y", max_side)


# ===========================================================================
# Page: Comparison
# ===========================================================================
def f1_fig(acc):
    """Grouped bar chart of F1 by condition with standard-deviation error bars."""
    methods = [m for m in METHOD_COLOURS if m in set(acc["method"])]
    conds = list(dict.fromkeys(acc["condition"]))
    fig = go.Figure()
    for m in methods:
        sub = acc[acc["method"] == m].set_index("condition").reindex(conds)
        err = sub["f1_std"] if "f1_std" in sub else None
        fig.add_trace(go.Bar(x=conds, y=sub["f1"], name=m, marker_color=METHOD_COLOURS[m],
                             error_y=dict(type="data", array=err, visible=err is not None, thickness=1,
                                          width=2, color=ui.NEUTRAL),
                             customdata=np.stack([sub["precision"], sub["recall"]], axis=1),
                             hovertemplate=f"{m}<br>%{{x}}<br>F1 %{{y:.2f}}<br>precision %{{customdata[0]:.2f}}"
                                           "<br>recall %{customdata[1]:.2f}<extra></extra>"))
    ui.style_fig(fig, 340, "F1 score by condition (mean and std over repeated runs)", None, "F1 score")
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.05])
    return fig


def counts_fig(acc):
    """Detections per image for each method, with the ground-truth count as a marker."""
    methods = [m for m in METHOD_COLOURS if m in set(acc["method"])]
    conds = list(dict.fromkeys(acc["condition"]))
    fig = go.Figure()
    for m in methods:
        sub = acc[acc["method"] == m].set_index("condition").reindex(conds)
        fig.add_trace(go.Bar(x=conds, y=sub["detections_per_image"], name=m, marker_color=METHOD_COLOURS[m],
                             hovertemplate=f"{m}<br>%{{x}}<br>%{{y:.1f}} detections per image<extra></extra>"))
    gt = acc.groupby("condition", sort=False)["gt_per_image"].first().reindex(conds)
    fig.add_trace(go.Scatter(x=conds, y=gt, mode="markers", name="Ground truth",
                             marker=dict(symbol="line-ew", size=38, line=dict(width=3, color=ui.NEUTRAL)),
                             hovertemplate="%{x}<br>ground truth %{y:.1f} objects per image<extra></extra>"))
    ui.style_fig(fig, 340, "Detections per image", None, "Detections per image")
    fig.update_layout(barmode="group")
    return fig


def fps_fig(fps):
    """Horizontal bar chart of frames per second on the CPU."""
    fps = fps.sort_values("fps")
    colours = [METHOD_COLOURS["YOLOv8n + K-Means"] if m.startswith("YOLO") else METHOD_COLOURS["HSV threshold"]
               for m in fps["method"]]
    err = fps["fps"] * fps["ms_std"] / fps["ms_per_frame"] if "ms_std" in fps else None
    fig = go.Figure(go.Bar(x=fps["fps"], y=fps["method"], orientation="h", marker_color=colours,
                           error_x=dict(type="data", array=err, visible=err is not None, thickness=1, width=2,
                                        color=ui.NEUTRAL),
                           text=[f"{v:.0f}" for v in fps["fps"]], textposition="outside",
                           textfont=dict(family="JetBrains Mono, monospace", color=ui.NEUTRAL),
                           customdata=fps["ms_per_frame"],
                           hovertemplate="%{y}<br>%{x:.1f} FPS<br>%{customdata:.1f} ms per frame<extra></extra>"))
    fig.add_vline(x=25, line=dict(color="rgba(255,255,255,0.35)", dash="dot", width=1))
    fig.add_annotation(x=25, y=1.0, yref="paper", yanchor="bottom", text="25 FPS", showarrow=False,
                       xanchor="left", font=dict(color=ui.NEUTRAL, size=11))
    ui.style_fig(fig, 40 + 28 * len(fps), "Speed on CPU (640 x 480 frames)", "Frames per second", None,
                 legend=False)
    fig.update_layout(margin=dict(t=30))
    fig.update_xaxes(range=[0, fps["fps"].max() * 1.18])
    return fig


def robustness_fig(real):
    """Percentage of objects still found in real photos under each simulated condition."""
    methods = [m for m in METHOD_COLOURS if m in set(real["method"])]
    conds = list(dict.fromkeys(real["condition"]))
    fig = go.Figure()
    for m in methods:
        sub = real[real["method"] == m].set_index("condition").reindex(conds)
        fig.add_trace(go.Bar(x=conds, y=sub["kept_%"], name=m, marker_color=METHOD_COLOURS[m],
                             hovertemplate=f"{m}<br>%{{x}}<br>%{{y:.0f}}% of objects still found<extra></extra>"))
    ui.style_fig(fig, 340, "Real photos: objects still found", None, "Objects still found (%)")
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 105])
    return fig


def tracking_fig(trk):
    """MOTA of each tracker, labelled with the number of identity switches."""
    trk = trk.iloc[::-1]
    colours = [METHOD_COLOURS["YOLOv8n fine-tuned"] if m.startswith("YOLO") else METHOD_COLOURS["HSV improved"]
               for m in trk["method"]]
    fig = go.Figure(go.Bar(x=trk["MOTA"], y=trk["method"], orientation="h", marker_color=colours,
                           text=[f"{v:.2f} | {int(s)} ID switches" for v, s in zip(trk["MOTA"], trk["ID switches"])],
                           textposition="inside", insidetextanchor="end",
                           textfont=dict(family="JetBrains Mono, monospace", color="#0B0F19", size=11),
                           customdata=np.stack([trk["ID switches"], trk["missed"], trk["fps"]], axis=1),
                           hovertemplate="%{y}<br>MOTA %{x:.3f}<br>%{customdata[0]:.0f} ID switches<br>"
                                         "%{customdata[1]:.0f} missed<br>%{customdata[2]:.0f} FPS<extra></extra>"))
    ui.style_fig(fig, 60 + 34 * len(trk), "Tracking accuracy (CLEAR-MOT)", "MOTA (higher is better)", None,
                 legend=False)
    fig.update_xaxes(range=[0, 1.0])
    return fig


def page_comparison():
    """Comparison page: current image, lighting test and the saved evaluation results."""
    ui.page_header("Comparison", "Classical DIP and YOLOv8 on the current image, under simulated lighting, and in "
                                 "the full evaluation.")
    ui.section_header("Current image")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        t0 = time.perf_counter()
        cl = cd.detect_colours(img, min_area=800)[0]
        cl_ms = (time.perf_counter() - t0) * 1000
        ui.image_card(ui.draw_boxes(img, ui.classical_items(cl)), "Classical DIP", "HSV thresholding")
        ui.metric_row([("Objects", len(cl)), ("Time", f"{cl_ms:.1f}", "ms"),
                       ("FPS", f"{1000 / max(cl_ms, 1e-3):.0f}")])
    with c2:
        if yolo_available():
            ydet = get_yolo(640, 0.35)
            with st.spinner("Running YOLOv8 detection"):
                t0 = time.perf_counter()
                yd = ydet.detect(img)
                y_ms = (time.perf_counter() - t0) * 1000
            ui.image_card(ui.draw_boxes(img, ui.yolo_items(yd)), "YOLOv8", "YOLOv8n with K-Means colour")
            ui.metric_row([("Objects", len(yd)), ("Time", f"{y_ms:.1f}", "ms"),
                           ("FPS", f"{1000 / max(y_ms, 1e-3):.0f}")])
        else:
            ui.info_card("YOLOv8", "Install ultralytics to include YOLOv8 in the comparison.")

    ui.section_header("Lighting test on the current image", "Number of objects each method detects under every "
                                                            "simulated condition. A stable count indicates "
                                                            "robustness.")
    if st.button("Run lighting test", key="light_btn"):
        rows, previews = [], []
        with st.spinner("Running all methods under each lighting condition"):
            for cond, fn in ev.CONDITIONS.items():
                im = fn(img, np.random.default_rng(0))
                r = {"Condition": cond, "HSV threshold": len(cd.detect_colours(im, min_area=800)[0]),
                     "HSV + enhancement": len(cd.detect_colours(ev.enhance_for_detection(im), min_area=800)[0]),
                     "HSV improved": len(cd.detect_colours(im, min_area=800, adaptive=True,
                                                           clutter_filter=True)[0])}
                if yolo_available():
                    r["YOLOv8n + K-Means"] = len(get_yolo(640, 0.35).detect(im))
                rows.append(r)
                previews.append((cond, im))
        df = pd.DataFrame(rows)
        methods = [c for c in df.columns if c != "Condition"]
        fig = go.Figure([go.Bar(x=df["Condition"], y=df[m], name=m, marker_color=METHOD_COLOURS[m],
                                hovertemplate=f"{m}<br>%{{x}}<br>%{{y}} objects<extra></extra>") for m in methods])
        ui.style_fig(fig, 320, "Objects detected per condition", None, "Objects")
        fig.update_layout(barmode="group")
        with ui.card_container():
            ui.show_fig(fig)
        for col, (cond, im) in zip(st.columns(len(previews)), previews):
            ui.image_card(im, cond, target=col)
        st.toast("Lighting test complete.")

    ui.section_header("Evaluation results", "Synthetic scenes with ground truth (3 runs x 40 images per "
                                            "condition, mean and standard deviation), a labelled photo, "
                                            "real-photo robustness, tracking and speed. Generated by "
                                            "run_part3_demo.py.")
    res = OUTPUT_DIR / "part3"
    if not (res / "accuracy.csv").exists():
        ui.info_card("No saved evaluation", "Run <code>python run_part3_demo.py</code> once (about 10-15 minutes; "
                     "<code>--quick</code> takes about 2), then reload this page.")
    else:
        acc = pd.read_csv(res / "accuracy.csv")
        with ui.card_container():
            ui.show_fig(f1_fig(acc))
        g1, g2 = st.columns(2, gap="large")
        with g1, ui.card_container():
            ui.show_fig(counts_fig(acc))
        if (res / "real_robustness.csv").exists():
            with g2, ui.card_container():
                ui.show_fig(robustness_fig(pd.read_csv(res / "real_robustness.csv")))
        f1 = acc.pivot(index="condition", columns="method", values="f1").reindex(acc["condition"].unique())
        std = (acc.pivot(index="condition", columns="method", values="f1_std").reindex(f1.index)
               if "f1_std" in acc else None)
        methods = [m for m in METHOD_COLOURS if m in f1.columns]

        def cell(c, m):
            return f"{f1.loc[c, m]:.2f}" + (f" \u00b1 {std.loc[c, m]:.2f}" if std is not None else "")
        ui.html_table([{"Condition": c, **{m: cell(c, m) for m in methods}} for c in f1.index],
                      ["Condition"] + methods, numeric=tuple(methods), title="F1 score by condition (mean \u00b1 std)")

        ui.section_header("Error analysis", "Which colours are confused, which pipeline step matters, and how the "
                                            "colour is named.")
        h1, h2 = st.columns(2, gap="large")
        if (res / "confusion.csv").exists():
            conf = pd.read_csv(res / "confusion.csv")
            with h1, ui.card_container():
                options = [m for m in METHOD_COLOURS if m in set(conf["method"])]
                cm_method = st.selectbox("Method", options, index=options.index("HSV threshold")
                                         if "HSV threshold" in options else 0, key="cm_method")
                cm = conf[conf["method"] == cm_method].pivot_table(
                    index="true", columns="predicted", values="count", aggfunc="sum", fill_value=0)
                cm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
                ui.show_fig(ui.heatmap_fig(cm, "Colour confusion (row-normalised)", "Predicted colour",
                                           "True colour", height=380))
        if (res / "naming.csv").exists():
            nm = pd.read_csv(res / "naming.csv").set_index("condition")[["HSV rules", "CIELAB distance"]] / 100
            with h2, ui.card_container():
                ui.show_fig(ui.heatmap_fig(nm, "Colour naming accuracy (true box given)", "Method", None,
                                           height=380))
        if (res / "ablation.csv").exists():
            abl = pd.read_csv(res / "ablation.csv")
            tab = abl.pivot(index="variant", columns="condition", values="f1")
            tab = tab.reindex(list(dict.fromkeys(abl["variant"])))[list(dict.fromkeys(abl["condition"]))]
            with ui.card_container():
                ui.show_fig(ui.heatmap_fig(tab, "Ablation study: F1 when one step is removed or added",
                                           None, None, height=60 + 36 * len(tab)))

        ui.section_header("Tracking and speed")
        t1, t2 = st.columns(2, gap="large")
        if (res / "tracking.csv").exists():
            with t1, ui.card_container():
                ui.show_fig(tracking_fig(pd.read_csv(res / "tracking.csv")))
        if (res / "fps.csv").exists():
            with t2, ui.card_container():
                ui.show_fig(fps_fig(pd.read_csv(res / "fps.csv")))
        if (res / "real_labelled.csv").exists():
            lab = pd.read_csv(res / "real_labelled.csv")
            names = {"precision": "Precision", "recall": "Recall", "f1": "F1",
                     "found_ignoring_colour": "Found (any colour)"}
            cols = list(names.values())
            ui.html_table([{"Method": r["method"], "Photos": int(r["photos"]), "Objects": int(r["objects"]),
                            **{n: f"{r[c]:.2f}" for c, n in names.items()}} for _, r in lab.iterrows()],
                          ["Method", "Photos", "Objects"] + cols, numeric=("Photos", "Objects", *cols),
                          title="Hand-labelled real photos (label more with annotate.py)")
        md = res / "results_table.md"
        if md.exists():
            st.download_button("Download results tables (Markdown)", md.read_text(), "results_table.md", key="dl_md")

    ui.section_header("Limitations and future work")
    l1, l2 = st.columns(2, gap="large")
    ui.info_card("Limitations", "Thresholds still fail when an object has the same hue as the background. The "
                 "clutter filter removes some textured regions but not flat, same-coloured ones. Shape labels "
                 "suit only flat shapes. The fine-tuned YOLO model knows only four synthetic shapes and misses "
                 "partly hidden objects. ONNX Runtime was not faster than PyTorch on our test CPU. The labelled "
                 "real-photo set is very small, so its numbers are only indicative.", target=l1)
    ui.info_card("Future work", "Label 50 or more real photos with annotate.py and report mAP on them. Fine-tune "
                 "YOLO on real photos of the target objects. Try OpenVINO or INT8 quantisation for faster CPU "
                 "inference. Learn the colour boundaries from data (for example a small classifier on LAB values) "
                 "instead of fixed prototypes. Re-identification features for long occlusions.", target=l2)


# ===========================================================================
# Page: About
# ===========================================================================
def page_about():
    """About page: team, course, technologies and the list of algorithms."""
    ui.page_header("About", "Project team, course details and the technologies used.")
    ui.section_header("Team")
    for col, (name, role) in zip(st.columns(len(TEAM)), TEAM):
        ui.info_card(name, role, target=col)
    ui.section_header("Course details")
    c1, c2 = st.columns([2, 3], gap="large")
    ui.kv_card("Course", [("Course", COURSE), ("Class", CLASS_NAME), ("Instructor", INSTRUCTOR),
                          ("Project", "Semester project")], target=c1)
    versions = {}
    for mod in ("cv2", "numpy", "matplotlib", "plotly", "streamlit", "ultralytics", "onnxruntime", "lap"):
        try:
            versions[mod] = getattr(__import__(mod), "__version__", "installed")
        except ImportError:
            versions[mod] = "not installed"
    ui.html_table([
        {"Library": "OpenCV", "Version": versions["cv2"], "Used for": "Image processing and classical detection"},
        {"Library": "NumPy", "Version": versions["numpy"], "Used for": "Arrays and from-scratch implementations"},
        {"Library": "Ultralytics", "Version": versions["ultralytics"],
         "Used for": "YOLOv8n detection, fine-tuning and ByteTrack"},
        {"Library": "ONNX Runtime", "Version": versions["onnxruntime"], "Used for": "Optional faster CPU inference"},
        {"Library": "lap", "Version": versions["lap"], "Used for": "Hungarian assignment in the Kalman tracker"},
        {"Library": "Streamlit", "Version": versions["streamlit"], "Used for": "User interface"},
        {"Library": "Plotly", "Version": versions["plotly"], "Used for": "Interactive charts"},
        {"Library": "Matplotlib", "Version": versions["matplotlib"], "Used for": "Report figures"},
    ], ["Library", "Version", "Used for"], numeric=("Version",), title="Technologies", target=c2)
    ui.section_header("Algorithms implemented", f"{len(ALGORITHMS)} techniques from the course syllabus.")
    ui.html_table([{"#": i, "Algorithm": a, "Page": p, "Implementation": impl}
                   for i, (a, p, impl) in enumerate(ALGORITHMS, start=1)],
                  ["#", "Algorithm", "Page", "Implementation"], numeric=("#",))


# ===========================================================================
# Router
# ===========================================================================
{"Home": page_home, "Colour Spaces": page_colour_spaces, "Enhancement": page_enhancement,
 "Colour Detection": page_colour_detection, "YOLO Detection": page_yolo, "Comparison": page_comparison,
 "About": page_about}[page]()
