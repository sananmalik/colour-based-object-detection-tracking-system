"""
app.py
------
PART 4 - Streamlit GUI for the whole project.

Run:   streamlit run app.py
Then open the URL it prints (normally http://localhost:8501).

Sidebar : input source (Sample / Upload Image / Webcam / Video), size and a
          lighting-condition simulator.
Tabs    : Colour Spaces | Enhancement | Colour Detection | YOLO Detection | Comparison
"""

import tempfile
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import classical_detection as cd  # noqa: E402
import colour_processing as cp  # noqa: E402
import evaluation as ev  # noqa: E402
from utils import (DRAW_COLOURS, OUTPUT_DIR, SAMPLE_DIR, FPSCounter, bgr_to_rgb,  # noqa: E402
                   image_to_png_bytes, load_image, load_image_from_bytes, make_test_image,
                   make_test_video, resize_keep_aspect)

# ---------------------------------------------------------------------------
# EDIT THESE FOR YOUR TEAM
# ---------------------------------------------------------------------------
PROJECT_TITLE = "Smart Colour-Based Object Detection & Tracking System"
SUBTITLE = "using Classical Digital Image Processing and Deep Learning"
TEAM = ["Naveed Ahmed", "Muhammad Zeeshan", "Sanan Malik"]
CLASS_NAME = "CS 5A"
INSTRUCTOR = "[Instructor's name]"
COURSE = "Digital Image Processing"

METHOD_COLOURS = {"RGB threshold": "#257de0", "HSV threshold": "#f47230",
                  "HSV + enhancement": "#00b894", "YOLOv8n + K-Means": "#f2a600"}

st.set_page_config(page_title="Smart Colour Detection", page_icon="🎨", layout="wide")

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
  .hero {background: linear-gradient(120deg, #1f3c88 0%, #2a7ab0 55%, #22a39f 100%);
         color: #fff; padding: 1.3rem 1.6rem; border-radius: 14px; margin-bottom: 1rem;}
  .hero h1 {font-size: 1.75rem; margin: 0; color: #fff; line-height: 1.25;}
  .hero p {margin: .25rem 0 0 0; opacity: .92; font-size: .98rem;}
  .hero .meta {margin-top: .6rem; font-size: .88rem; opacity: .9;}
  .hero .chip {display: inline-block; background: rgba(255,255,255,.18); border-radius: 999px;
               padding: .1rem .65rem; margin: .15rem .25rem 0 0;}
  .note {background: #f4f7fb; border-left: 4px solid #2a7ab0; padding: .6rem .9rem;
         border-radius: 6px; font-size: .92rem; color: #24303f; margin: .3rem 0 .8rem 0;}
  .stTabs [data-baseweb="tab-list"] {gap: .35rem;}
  .stTabs [data-baseweb="tab"] {background: #f1f4f8; border-radius: 8px 8px 0 0; padding: .45rem 1rem;}
  .stTabs [aria-selected="true"] {background: #1f3c88 !important; color: #fff !important;}
  .stTabs [aria-selected="true"] p {color: #fff !important;}
  div[data-testid="stMetric"] {background: #f7f9fc; border: 1px solid #e3e8ef; border-radius: 10px;
                               padding: .5rem .8rem;}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="hero">
  <h1>🎨 {PROJECT_TITLE}</h1>
  <p>{SUBTITLE}</p>
  <div class="meta">
    {''.join(f'<span class="chip">👤 {m}</span>' for m in TEAM)}
    <span class="chip">🏫 {CLASS_NAME}</span>
    <span class="chip">📘 {COURSE}</span>
    <span class="chip">👨‍🏫 {INSTRUCTOR}</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ===========================================================================
# Helpers
# ===========================================================================
def show(img, caption=None):
    """Display a BGR or grayscale image full column width."""
    st.image(bgr_to_rgb(img), caption=caption, width="stretch")


def download(img, name, key, label="⬇️ Download processed image"):
    st.download_button(label, image_to_png_bytes(img), file_name=name, mime="image/png", key=key)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading YOLOv8n model (first time downloads ~6 MB)...")
def _load_yolo(imgsz):
    from yolo_detection import YOLODetector
    return YOLODetector(imgsz=imgsz)


def get_yolo(imgsz, conf):
    """Cached model per input size; the confidence threshold is set on every call."""
    det = _load_yolo(imgsz)
    det.conf = conf
    return det


def yolo_available():
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


def hue_strip(h_min, h_max, width=360, height=26):
    """A hue colour bar with the selected range highlighted (helps choose sliders)."""
    h = np.tile(np.linspace(0, 179, width).astype(np.uint8), (height, 1))
    strip = cv2.cvtColor(np.dstack([h, np.full_like(h, 255), np.full_like(h, 255)]), cv2.COLOR_HSV2BGR)
    sel = (h >= h_min) & (h <= h_max) if h_min <= h_max else (h >= h_min) | (h <= h_max)
    strip[~sel] = (strip[~sel] * 0.25).astype(np.uint8)
    return strip


def hist_figure(img, space):
    """Matplotlib figure with one histogram line per channel."""
    data = cp.convert_colour_spaces(img)[space]
    names = list(data["channels"])
    cols = {"RGB": ["#ec4647", "#008a17", "#257de0"], "HSV": ["#6a4ce2", "#f47230", "#191919"],
            "LAB": ["#191919", "#ee7fac", "#f2a600"], "YCrCb": ["#191919", "#ec4647", "#257de0"],
            "Gray": ["#191919"]}[space]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    for h, c, n in zip(cp.compute_histograms(data["image"]), cols, names):
        ax.plot(h, color=c, lw=1.4, label=n)
    ax.set_xlim(0, 255)
    ax.set_xlabel("Pixel value")
    ax.set_ylabel("Pixel count")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.legend(frameon=False, ncol=len(names))
    fig.tight_layout()
    return fig


# ===========================================================================
# Sidebar: input
# ===========================================================================
st.sidebar.header("📥 Input")
source = st.sidebar.radio("Choose input source", ["Sample Image", "Upload Image", "Webcam", "Video"])
max_side = st.sidebar.slider("Max image size (px)", 320, 1280, 720, 40,
                             help="Large images are shrunk to keep the app fast on a laptop CPU.")

img = None
video_path = None
if source == "Sample Image":
    samples = {"Fruits (real photo)": "fruits.jpg", "Bus street scene (real photo)": "bus.jpg",
               "Football players (real photo)": "zidane.jpg", "Baboon (real photo)": "baboon.jpg",
               "Coloured shapes (synthetic)": "__shapes__", "Cluttered scene (synthetic)": "__clutter__"}
    choice = st.sidebar.selectbox("Sample", list(samples))
    key = samples[choice]
    if key == "__shapes__":
        img = make_test_image()
    elif key == "__clutter__":
        img = ev.make_scene(7, clutter=True)[0]
    else:
        p = SAMPLE_DIR / key
        if not p.exists() and key in ("bus.jpg", "zidane.jpg"):
            ev._real_images()  # copies Ultralytics' bundled sample images if installed
        img = load_image(p, max_side) if p.exists() else make_test_image()
elif source == "Upload Image":
    up = st.sidebar.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up is not None:
        img = load_image_from_bytes(up.getvalue(), max_side)
elif source == "Webcam":
    st.sidebar.caption("Take a snapshot with your browser camera. For LIVE tracking use the "
                       "'Live webcam' option inside the Colour Detection / YOLO tabs.")
    shot = st.sidebar.camera_input("Webcam snapshot")
    if shot is not None:
        img = load_image_from_bytes(shot.getvalue(), max_side)
else:  # Video
    vid = st.sidebar.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if vid is not None:
        tmp = Path(tempfile.gettempdir()) / f"upload_{vid.name}"
        tmp.write_bytes(vid.getvalue())
        video_path = str(tmp)
    else:
        video_path = str(make_test_video())
        st.sidebar.caption("No video uploaded: using the bundled synthetic 'moving balls' video.")
    cap = cv2.VideoCapture(video_path)
    ok, first = cap.read()
    cap.release()
    img = resize_keep_aspect(first, max_side) if ok else None

st.sidebar.header("🌗 Simulate lighting")
condition = st.sidebar.selectbox("Apply a test condition to the input", list(ev.CONDITIONS),
                                 help="Same conditions as the Part 3 evaluation.")
if img is not None and condition != "normal":
    img = ev.CONDITIONS[condition](img, np.random.default_rng(0))

st.sidebar.markdown("---")
st.sidebar.caption("Runs fully on CPU. OpenCV · NumPy · Matplotlib · Ultralytics YOLOv8 · Streamlit")

if img is None:
    st.info("👈 Choose or upload an image (or take a webcam snapshot) in the sidebar to begin.")
    st.stop()

tabs = st.tabs(["🎨 Colour Spaces", "✨ Enhancement", "🎯 Colour Detection", "🤖 YOLO Detection",
                "📊 Comparison"])

# ===========================================================================
# TAB 1: Colour spaces
# ===========================================================================
with tabs[0]:
    st.subheader("Colour spaces and their channels")
    c1, c2 = st.columns([1, 2])
    with c1:
        show(img, "Input image" + (f" ({condition})" if condition != "normal" else ""))
    with c2:
        space = st.radio("Colour space", list(cp.CHANNEL_INFO), horizontal=True)
        note(cp.CHANNEL_INFO[space]["_about"])
        st.pyplot(hist_figure(img, space), clear_figure=True)

    data = cp.convert_colour_spaces(img)[space]
    cols = st.columns(len(data["channels"]))
    for col, (name, ch) in zip(cols, data["channels"].items()):
        with col:
            st.image(ch, caption=f"{space} - {name}", width="stretch", clamp=True)
            st.caption(cp.CHANNEL_INFO[space][name])
    if space == "HSV":
        st.image(cp.hue_channel_visual(img), caption="Hue shown in colour (S and V set to max)", width=420)

    st.markdown("#### Histogram equalization: RGB channels separately vs. V channel only")
    eq_rgb, eq_v = cp.equalize_rgb_separately(img), cp.equalize_hsv_v(img)
    s_rgb, s_v = cp.mean_hue_shift(img, eq_rgb), cp.mean_hue_shift(img, eq_v)
    e1, e2, e3 = st.columns(3)
    with e1:
        show(img, "Original")
    with e2:
        show(eq_rgb, "Equalize R, G, B separately")
        st.metric("Mean hue shift", f"{s_rgb:.1f}°", help="How much colours changed (lower is better)")
    with e3:
        show(eq_v, "Equalize V of HSV only")
        st.metric("Mean hue shift", f"{s_v:.1f}°")
        download(eq_v, "equalized_v.png", "dl_eq")
    note("Each R, G, B channel gets a <b>different</b> mapping curve, so the R:G:B ratio (= the hue) "
         "changes and colours look wrong. Equalizing only V improves contrast but leaves H and S untouched.")

    with st.expander("🧮 From-scratch NumPy implementations vs OpenCV"):
        if st.button("Run speed / accuracy comparison"):
            rows = cp.compare_scratch_vs_opencv(img, repeats=5)
            st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if "output" not in k} for r in rows])
                         .rename(columns={"time_scratch_ms": "NumPy (ms)", "time_opencv_ms": "OpenCV (ms)",
                                          "speedup": "OpenCV faster by (x)", "mean_abs_diff": "Mean |diff|",
                                          "pct_pixels_within_1": "% pixels within ±1"}).round(3),
                         hide_index=True, width="stretch")
            s1, s2 = st.columns(2)
            with s1:
                st.image(rows[1]["scratch_output"][:, :, 0], caption="Hue - our NumPy RGB→HSV", width="stretch")
            with s2:
                st.image(rows[1]["opencv_output"][:, :, 0], caption="Hue - cv2.cvtColor", width="stretch")

# ===========================================================================
# TAB 2: Enhancement & filtering
# ===========================================================================
with tabs[1]:
    st.subheader("Colour enhancement, filtering and pseudo-colouring")
    op = st.selectbox("Operation", ["Gamma correction", "Contrast stretching", "CLAHE on L channel (LAB)",
                                    "Gray-World white balance", "Noise filtering", "Pseudo-colouring"])
    left, right = st.columns([1, 3])
    before, out = img, img
    with left:
        if op == "Gamma correction":
            g = st.slider("Gamma (γ)", 0.2, 3.0, 1.8, 0.1)
            out = cp.gamma_correction(img, g)
            note("out = 255·(in/255)<sup>1/γ</sup>. γ &gt; 1 brightens shadows, γ &lt; 1 darkens. "
                 "Implemented with a 256-entry look-up table.")
        elif op == "Contrast stretching":
            lo, hi = st.slider("Percentiles mapped to 0 and 255", 0, 100, (2, 98))
            keep = st.checkbox("Preserve colours (stretch V only)", True)
            out = cp.contrast_stretching(img, lo, max(hi, lo + 1), keep)
            note("Linear mapping of the [low, high] percentile range to [0, 255].")
        elif op == "CLAHE on L channel (LAB)":
            clip = st.slider("Clip limit", 0.5, 8.0, 2.0, 0.5)
            tile = st.slider("Tile grid size", 2, 16, 8)
            out = cp.clahe_on_lab(img, clip, tile)
            note("Equalizes each tile separately (local contrast) and clips the histogram so noise "
                 "is not amplified. Only L is changed, so colours (a, b) stay the same.")
        elif op == "Gray-World white balance":
            if st.checkbox("First add a warm colour cast (to see the correction)", True):
                before = cp.add_colour_cast(img)
            out = cp.gray_world_white_balance(before)
            mb = before.reshape(-1, 3).mean(0)
            st.caption(f"Channel means before: B={mb[0]:.0f}, G={mb[1]:.0f}, R={mb[2]:.0f}")
            note("Assumes the average scene colour is gray and scales each channel by "
                 "mean_gray / mean_channel.")
        elif op == "Noise filtering":
            noise = st.selectbox("Add noise first", ["Gaussian", "Salt & pepper", "None"])
            if noise == "Gaussian":
                before = cp.add_gaussian_noise(img, st.slider("Noise σ", 5, 60, 20))
            elif noise == "Salt & pepper":
                before = cp.add_salt_pepper_noise(img, st.slider("Noise amount", 0.01, 0.2, 0.04, 0.01))
            filt = st.radio("Filter", ["Gaussian", "Median", "Bilateral"], horizontal=True)
            if filt == "Bilateral":
                d = st.slider("Diameter d", 3, 21, 9, 2)
                sc = st.slider("σ colour", 10, 200, 75)
                ss = st.slider("σ space", 10, 200, 75)
                out = cp.bilateral_filter(before, d, sc, ss)
            else:
                k = st.slider("Kernel size", 3, 21, 5, 2)
                out = cp.gaussian_filter(before, k) if filt == "Gaussian" else cp.median_filter(before, k)
            m1, m2 = st.columns(2)
            m1.metric("PSNR before", f"{cp.psnr(img, before):.1f} dB")
            m2.metric("PSNR after", f"{cp.psnr(img, out):.1f} dB",
                      f"{cp.psnr(img, out) - cp.psnr(img, before):+.1f} dB")
        else:
            cmap = st.selectbox("Colour map", list(cp.COLORMAPS) + ["Hand-made heat (NumPy)"])
            before = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            out = cp.pseudo_colour_scratch(before) if cmap.startswith("Hand") else cp.pseudo_colour(before, cmap)
            note("Each gray level is mapped to a colour through a look-up table, so small intensity "
                 "differences become visible.")
    with right:
        b1, b2 = st.columns(2)
        with b1:
            show(before, "Before")
        with b2:
            show(out, f"After: {op}")
        download(out, f"{op.split()[0].lower()}_result.png", "dl_enh")
        if op != "Pseudo-colouring" and out.ndim == 3:
            h1, h2 = st.columns(2)
            with h1:
                st.pyplot(hist_figure(before, "HSV"), clear_figure=True)
            with h2:
                st.pyplot(hist_figure(out, "HSV"), clear_figure=True)
            st.caption("HSV histograms before (left) and after (right).")


# ===========================================================================
# TAB 3: Classical colour detection
# ===========================================================================
def classical_controls(prefix):
    """Sidebar-like controls inside the tab; returns a function frame -> (annotated, dets, masks)."""
    mode = st.radio("Detection mode", ["Preset colours", "Custom HSV range (sliders)"], horizontal=True,
                    key=f"{prefix}_mode")
    c1, c2, c3 = st.columns(3)
    blur = c1.slider("Gaussian blur kernel", 1, 15, 5, 2, key=f"{prefix}_blur")
    kernel = c2.slider("Morphology kernel", 1, 21, 5, 2, key=f"{prefix}_k",
                       help="Opening (remove specks) then closing (fill holes). 1 = off")
    min_area = c3.slider("Min object area (px)", 50, 10000, 800, 50, key=f"{prefix}_area")
    enhance = st.checkbox("Enhance first (Gray-World WB + CLAHE) - helps in low light / colour casts",
                          key=f"{prefix}_enh")
    show_shape = st.checkbox("Show shape names", True, key=f"{prefix}_shape")

    if mode == "Preset colours":
        colours = st.multiselect("Colours to detect", list(cd.COLOUR_RANGES), list(cd.COLOUR_RANGES),
                                 key=f"{prefix}_cols")
        s1, s2 = st.columns(2)
        s_min = s1.slider("S min (reject grayish)", 0, 255, 90, key=f"{prefix}_smin")
        v_min = s2.slider("V min (reject dark)", 0, 255, 60, key=f"{prefix}_vmin")
        lower = upper = None
    else:
        h1, h2 = st.columns(2)
        h_min = h1.slider("H min", 0, 179, 100, key=f"{prefix}_hmin")
        h_max = h2.slider("H max", 0, 179, 130, key=f"{prefix}_hmax")
        st.image(bgr_to_rgb(hue_strip(h_min, h_max)), caption="Selected hue range (H min > H max wraps around "
                 "- use e.g. 170 → 10 for red)", width="stretch")
        s_rng = st.slider("S range", 0, 255, (90, 255), key=f"{prefix}_s")
        v_rng = st.slider("V range", 0, 255, (60, 255), key=f"{prefix}_v")
        lower, upper = (h_min, s_rng[0], v_rng[0]), (h_max, s_rng[1], v_rng[1])

    def run(frame, tracker=None, fps=None):
        src = ev.enhance_for_detection(frame) if enhance else frame
        if lower is not None:
            dets, raw, cleaned = cd.detect_custom_range(src, lower, upper, blur, kernel, min_area)
            masks = {"raw": raw, "cleaned": cleaned}
        else:
            hsv = cd.preprocess(src, blur)
            dets, masks = [], {}
            for c in colours:
                m = cd.clean_mask(cd.colour_mask(hsv, c, s_min, v_min), kernel)
                masks[c] = m
                for o in cd.find_objects(m, min_area):
                    o["colour"] = c
                    o["label"] = f"{c.capitalize()} {o['shape'].capitalize()}" if show_shape else c.capitalize()
                    dets.append(o)
        if not show_shape and lower is not None:
            for d in dets:
                d["label"] = "Object"
        if tracker is not None:
            tracker.update(dets)
        annotated = cd.draw_detections(frame, dets, fps=fps)
        if tracker is not None:
            tracker.draw_trails(annotated)
        return annotated, dets, masks
    return run


def run_video_loop(process, path, prefix, max_frames, save=True):
    """Play a video through `process(frame, fps) -> annotated` with a live preview."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        st.error("Could not open the video source.")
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
        out = process(frame, fpsc.tick())
        if save:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
            writer.write(out)
        holder.image(bgr_to_rgb(out), width="stretch")
        n += 1
        bar.progress(min(n / min(total, max_frames), 1.0))
        info.caption(f"Frame {n} · {fpsc.fps:.1f} FPS")
    cap.release()
    if writer is not None:
        writer.release()
        st.download_button("⬇️ Download processed video", out_path.read_bytes(), file_name=out_path.name,
                           mime="video/mp4", key=f"{prefix}_dlvid")


def run_live_webcam(process, prefix):
    """Live webcam loop (works when the app runs on your own laptop)."""
    run = st.toggle("▶️ Start live webcam", key=f"{prefix}_live")
    if not run:
        st.caption("Uses OpenCV to read camera 0 on the computer running Streamlit. "
                   "Switch the toggle off to stop.")
        return
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("No camera found on the computer running this app.")
        return
    holder, fpsc = st.empty(), FPSCounter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                st.warning("Camera stopped sending frames.")
                break
            holder.image(bgr_to_rgb(process(resize_keep_aspect(frame, max_side), fpsc.tick())), width="stretch")
            time.sleep(0.001)
    finally:
        cap.release()


with tabs[2]:
    st.subheader("Classical detection: HSV threshold → morphology → contours")
    run_classical = classical_controls("cl")
    annotated, dets, masks = run_classical(img)

    r1, r2 = st.columns([3, 2])
    with r1:
        show(annotated, f"Detections ({len(dets)} objects)")
        download(annotated, "colour_detection.png", "dl_cl")
    with r2:
        counts = cd.count_by_colour(dets)
        st.metric("Total objects", len(dets))
        mcols = st.columns(min(max(len(counts), 1), 3))
        for i, (c, v) in enumerate(counts.items()):
            mcols[i % len(mcols)].metric(c.capitalize(), v)
        if dets:
            st.dataframe(pd.DataFrame([{"label": d["label"], "area (px)": int(d["area"]),
                                        "centroid (x, y)": str(d["centroid"]), "bbox (x, y, w, h)": str(d["bbox"])}
                                       for d in dets]), hide_index=True, width="stretch")

    st.markdown("#### Masks")
    combined = np.zeros(img.shape[:2], np.uint8)
    for name, m in masks.items():
        if name != "raw":
            combined |= m
    mm = st.columns(min(len(masks), 4) + 1)
    with mm[0]:
        st.image(cv2.bitwise_and(bgr_to_rgb(img), bgr_to_rgb(img), mask=combined),
                 caption="Masked image (all selected colours)", width="stretch")
    for col, (name, m) in zip(mm[1:], list(masks.items())[:4]):
        with col:
            st.image(m, caption=f"{name} mask", width="stretch")

    with st.expander("🔬 Morphology explorer (erosion, dilation, opening, closing)"):
        if not masks:
            st.info("Select at least one colour above.")
        else:
            name = st.selectbox("Mask", list(masks), index=list(masks).index("raw") if "raw" in masks else 0)
            k = st.slider("Kernel size", 3, 21, 5, 2, key="morph_k")
            it = st.slider("Iterations", 1, 5, 1, key="morph_it")
            ops = ["erosion", "dilation", "opening", "closing", "gradient"]
            for col, opn in zip(st.columns(len(ops)), ops):
                with col:
                    st.image(cd.morph(masks[name], opn, k, it), caption=opn, width="stretch")

    st.markdown("#### 🎥 Real-time tracking with motion trails")
    if source == "Video":
        mf = st.slider("Frames to process", 20, 600, 150, 10, key="cl_mf")
        if st.button("Process video with tracking", type="primary"):
            tracker = cd.CentroidTracker()
            run_video_loop(lambda f, fps: run_classical(f, tracker, fps)[0], video_path, "classical", mf)
    else:
        st.caption("Choose **Video** in the sidebar to track objects in a video, or use the live webcam below.")
    live_tracker = cd.CentroidTracker()
    run_live_webcam(lambda f, fps: run_classical(f, live_tracker, fps)[0], "cl")

# ===========================================================================
# TAB 4: YOLO
# ===========================================================================
with tabs[3]:
    st.subheader("Deep learning: YOLOv8n + dominant colour (K-Means)")
    if not yolo_available():
        st.error("Ultralytics is not installed. Run `pip install ultralytics` and restart the app.")
    else:
        y1, y2, y3 = st.columns(3)
        conf = y1.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
        imgsz = y2.select_slider("Input size (smaller = faster)", [320, 416, 512, 640], 640)
        k = y3.slider("K-Means clusters (k)", 2, 6, 3)
        det = get_yolo(imgsz, conf)
        f1c, f2c = st.columns(2)
        only_colours = f1c.multiselect("Show only these colours (empty = all)", list(DRAW_COLOURS),
                                       help="e.g. pick 'red' for 'show me only red objects'")
        only_classes = f2c.multiselect("Show only these classes (empty = all)", sorted(det.class_names.values()))

        from yolo_detection import draw_yolo, filter_detections
        t0 = time.perf_counter()
        all_dets = det.detect(img, k=k)
        ms = (time.perf_counter() - t0) * 1000
        dets_y = filter_detections(all_dets, colours=only_colours or None, classes=only_classes or None)
        out = draw_yolo(img, dets_y)
        a1, a2 = st.columns([3, 2])
        with a1:
            show(out, f"{len(dets_y)} of {len(all_dets)} detections shown")
            download(out, "yolo_colour_detection.png", "dl_yolo")
        with a2:
            m1, m2 = st.columns(2)
            m1.metric("Objects", len(dets_y))
            m2.metric("Time (CPU)", f"{ms:.0f} ms")
            for i, d in enumerate(dets_y):
                sw = "".join(f'<span style="display:inline-block;width:{max(int(p["share"] * 120), 4)}px;'
                             f'height:14px;background:rgb{tuple(p["bgr"][::-1])};border:1px solid #fff"></span>'
                             for p in d["palette"])
                st.markdown(f"**{d['label']}** · conf {d['conf']:.2f} · {d['colour_share']:.0%} of pixels"
                            f"<br>{sw} <small>K-Means palette</small>", unsafe_allow_html=True)
            if not dets_y:
                st.info("No objects match. YOLO only knows the 80 COCO classes (person, car, bottle, ...).")

        st.markdown("#### 🎥 Video / live webcam")
        if source == "Video":
            mf = st.slider("Frames to process", 10, 300, 60, 10, key="y_mf")
            if st.button("Process video with YOLO", type="primary"):
                run_video_loop(lambda f, fps: draw_yolo(f, filter_detections(det.detect(f, k=k),
                                                                             colours=only_colours or None),
                                                        fps=fps), video_path, "yolo", mf)
        run_live_webcam(lambda f, fps: draw_yolo(f, filter_detections(det.detect(f, k=k),
                                                                      colours=only_colours or None), fps=fps), "y")

# ===========================================================================
# TAB 5: Comparison
# ===========================================================================
with tabs[4]:
    st.subheader("Classical vs. YOLO")
    st.markdown("##### On the current image")
    t0 = time.perf_counter()
    cl_dets, _ = cd.detect_colours(img, min_area=800)
    cl_ms = (time.perf_counter() - t0) * 1000
    cc1, cc2 = st.columns(2)
    with cc1:
        show(cd.draw_detections(img, cl_dets), "Classical HSV")
        st.metric("Classical", f"{len(cl_dets)} objects")
        st.caption(f"{cl_ms:.1f} ms per image · ≈{1000 / max(cl_ms, 1e-3):.0f} FPS")
    with cc2:
        if yolo_available():
            from yolo_detection import draw_yolo
            ydet = get_yolo(640, 0.35)
            t0 = time.perf_counter()
            y_dets = ydet.detect(img)
            y_ms = (time.perf_counter() - t0) * 1000
            show(draw_yolo(img, y_dets), "YOLOv8n + K-Means")
            st.metric("YOLO", f"{len(y_dets)} objects")
            st.caption(f"{y_ms:.1f} ms per image · ≈{1000 / max(y_ms, 1e-3):.0f} FPS")
        else:
            st.info("Install ultralytics to compare with YOLO.")

    st.markdown("##### Lighting test on this image")
    if st.button("Run all lighting conditions on this image"):
        base = img
        rows, previews = [], []
        for cond, fn in ev.CONDITIONS.items():
            im = fn(base, np.random.default_rng(0))
            r = {"condition": cond, "HSV threshold": len(cd.detect_colours(im, min_area=800)[0]),
                 "HSV + enhancement": len(cd.detect_colours(ev.enhance_for_detection(im), min_area=800)[0])}
            if yolo_available():
                r["YOLOv8n"] = len(get_yolo(640, 0.35).detect(im))
            rows.append(r)
            previews.append((cond, im))
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch")
        pc = st.columns(len(previews))
        for col, (cond, im) in zip(pc, previews):
            with col:
                show(im, cond)
        st.caption("Number of objects each method detects. A stable count across conditions = robust method.")

    st.markdown("##### Evaluation results (Part 3)")
    res_dir = OUTPUT_DIR / "part3"
    acc_csv = res_dir / "accuracy.csv"
    if acc_csv.exists():
        acc = pd.read_csv(acc_csv)
        methods = [m for m in METHOD_COLOURS if m in set(acc["method"])]
        f1 = acc.pivot(index="condition", columns="method", values="f1").reindex(acc["condition"].unique())
        st.markdown("**F1 score by condition** (synthetic scenes with ground truth)")
        st.bar_chart(f1[methods].reset_index(), x="condition", y=methods, stack=False,
                     color=[METHOD_COLOURS[m] for m in methods], y_label="F1 score", x_label="", sort=False)
        st.dataframe(f1[methods].round(2), width="stretch")
        fps_csv = res_dir / "fps.csv"
        if fps_csv.exists():
            fps = pd.read_csv(fps_csv).sort_values("fps", ascending=False)
            st.markdown("**Speed on CPU** (frames per second, 640×480)")
            st.bar_chart(fps, x="method", y="fps", horizontal=True, sort="-fps", color="#f47230",
                         x_label="FPS", y_label="")
        imgs = sorted(res_dir.glob("*.png"))
        if imgs:
            with st.expander("All Part 3 figures"):
                for p in imgs:
                    st.image(str(p), caption=p.name, width="stretch")
        md = res_dir / "results_table.md"
        if md.exists():
            st.download_button("⬇️ Download results tables (markdown)", md.read_text(), "results_table.md",
                               key="dl_md")
    else:
        st.info("No saved evaluation yet. Run `python run_part3_demo.py` once (≈1-2 min), then reload this tab.")

    with st.expander("⚠️ Limitations and future work"):
        st.markdown("""
**Limitations**
- Classical detection relies on fixed HSV ranges: low light, clipping in bright light and colour casts shift
  or hide colours; any background object of the same colour becomes a false positive (clutter).
- Shape labels only make sense for flat, man-made shapes.
- The centroid tracker can swap IDs when same-coloured objects cross.
- YOLO only knows the 80 COCO classes, runs ≈25 FPS on CPU, and its K-Means colour (raw RGB) changes with lighting.
- Accuracy was measured on synthetic scenes; the real-photo test measures stability only.

**Future work**
- Adaptive thresholds (Otsu on S, auto V_min), CLAHE only when the image is dark.
- Name YOLO colours in LAB after white balance; Kalman / SORT tracking.
- Fine-tune YOLO on custom objects; evaluate with mAP on a labelled real dataset.
- Export YOLO to ONNX/OpenVINO for faster CPU inference.
""")
