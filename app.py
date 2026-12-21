"""
app.py
------
Streamlit dashboard for the project.

Run:   streamlit run app.py

Pages (sidebar navigation): Home, Colour Spaces, Enhancement, Colour Detection,
YOLO Detection, Comparison, About. All parameters are in the sidebar, grouped in
expandable sections; the main area shows results only.

This file only builds the sidebar, loads the input image and calls the chosen
page. Each page lives in app_pages/<page>.py and has a render(inp) function;
shared helpers are in app_common.py, styling in styles.py and reusable
interface pieces in ui_components.py.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import evaluation as ev
import ui_components as ui
from app_common import CLASS_NAME, COURSE, INSTRUCTOR, PAGES, PROJECT_TITLE, SUBTITLE, TEAM
from app_pages import about, colour_detection, colour_spaces, comparison, enhancement, home, yolo_page
from utils import (SAMPLE_DIR, load_image, load_image_from_bytes, make_test_image, make_test_video,
                   resize_keep_aspect)

st.set_page_config(page_title="Colour Detection and Tracking", page_icon=None, layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()


st.sidebar.markdown('<div class="sb-title">Colour Detection and Tracking</div>'
                    f'<div class="sb-sub">{COURSE} &middot; {CLASS_NAME}</div>', unsafe_allow_html=True)
ui.sidebar_label("Navigation")
page = st.sidebar.radio("Navigation", PAGES, key="nav", label_visibility="collapsed")

ui.sidebar_label("Settings")
with st.sidebar.expander("Input source", expanded=True):
    source = st.radio("Source", ["Sample images", "Upload image", "Webcam", "Video"], label_visibility="collapsed")
    img, video_path, input_name = None, None, source
    if source == "Sample images":
        samples = {"Fruits (photo)": "fruits.jpg", "Street scene with bus (photo)": "bus.jpg",
                   "Football players (photo)": "zidane.jpg", "Baboon (photo)": "baboon.jpg",
                   "Coloured shapes (synthetic)": "__shapes__", "Cluttered scene (synthetic)": "__clutter__"}
        input_name = st.selectbox("Sample image", list(samples))
        key = samples[input_name]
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
    input_name = upload.name
    try:
        img = load_image_from_bytes(upload.getvalue(), max_side)
    except ValueError:
        st.error("This file could not be read as an image. Please upload a valid JPG, PNG, BMP or WEBP file.")
elif source == "Webcam" and shot is not None:
    try:
        img = load_image_from_bytes(shot.getvalue(), max_side)
    except ValueError:
        st.error("The camera photo could not be read. Please take the photo again.")
elif source == "Video":
    input_name = video_upload.name if video_upload is not None else "Test video (synthetic)"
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
if page == "Home":
    ui.hero(PROJECT_TITLE, SUBTITLE,
            f"{', '.join(n for n, _ in TEAM)}  |  {CLASS_NAME}  |  {COURSE}  |  Instructor: {INSTRUCTOR}")
elif img is not None and page != "About":  # slim bar: which input every result on this page belongs to
    ui.context_bar(PROJECT_TITLE, [("Input", input_name), ("Size", f"{img.shape[1]} x {img.shape[0]} px"),
                                   ("Lighting", condition)])
else:
    ui.context_bar(PROJECT_TITLE, [])

if img is None and page != "About":
    ui.page_header(page, "No input image is selected.")
    ui.info_card("Select an input", "Choose a sample image, upload an image or take a webcam snapshot in the "
                 "<b>Input source</b> section of the sidebar.")
    st.stop()

input_caption = f"{img.shape[1]} x {img.shape[0]} px" if img is not None else ""
input_title = "Input image" + (f" ({condition})" if condition != "normal" else "")

# ===========================================================================
# Show the selected page
# ===========================================================================
inp = {"img": img, "source": source, "video_path": video_path, "max_side": max_side, "condition": condition,
       "caption": input_caption, "title": input_title}
RENDER = {"Home": home.render, "Colour Spaces": colour_spaces.render, "Enhancement": enhancement.render,
          "Colour Detection": colour_detection.render, "YOLO Detection": yolo_page.render,
          "Comparison": comparison.render, "About": about.render}
RENDER[page](inp)
ui.sidebar_footer([", ".join(n for n, _ in TEAM), f"{CLASS_NAME}, {COURSE}", f"Instructor: {INSTRUCTOR}"])
