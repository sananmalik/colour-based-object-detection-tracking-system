"""
app_common.py
-------------
Shared pieces of the Streamlit app: project details, cached model loading,
the results panel, CSV export and the video / webcam loops used by several pages.
"""

from __future__ import annotations

import copy
import logging
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import classical_detection as cd
import colour_processing as cp
import ui_components as ui
from config import (CAMERA_INDEX, CAMERA_TIMEOUT_S, CLASS_NAME, COURSE, DEFAULT_MODEL, INSTRUCTOR,  # noqa: F401
                    PROJECT_TITLE, SUBTITLE, TEAM)
from counting import LineCounter, direction_names, line_points
from utils import (DRAW_COLOURS, FPSCounter, ThreadedCapture, bgr_to_rgb, image_to_png_bytes, read_frame,
                   resize_keep_aspect)

if TYPE_CHECKING:  # only for the type hints; the module itself is imported when needed
    from yolo_detection import YOLODetector

log = logging.getLogger(__name__)

# A frame-processing function: frame -> (annotated frame, detections)
Process = Callable[[np.ndarray], tuple[np.ndarray, list[dict]]]


# Project details (title, team, instructor) are in config.py; imported above so the pages can use them.

PAGES = ["Home", "Colour Spaces", "Enhancement", "Colour Detection", "YOLO Detection", "Comparison", "About"]


METHOD_COLOURS = {"RGB threshold": ui.SERIES[0], "HSV threshold": ui.SERIES[1],
                  "HSV + enhancement": ui.SERIES[2], "HSV improved": ui.SERIES[3],
                  "YOLO11n + K-Means": ui.SERIES[4], "YOLO11n fine-tuned": ui.SERIES[5]}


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
    ("YOLO11n object detection", "YOLO Detection", "Ultralytics"),
    ("YOLO11n fine-tuning (transfer learning)", "YOLO Detection", "Ultralytics"),
    ("ByteTrack multi-object tracking", "YOLO Detection", "Ultralytics"),
    ("ONNX Runtime inference", "YOLO Detection", "ONNX Runtime"),
]


@st.cache_resource(show_spinner="Exporting the model to ONNX (once)")
def _onnx_file(model_path: str, imgsz: int) -> str:
    """Path of the ONNX export of a model (exported once, then cached)."""
    from yolo_detection import export_onnx
    return str(export_onnx(model_path, imgsz))


@st.cache_resource(show_spinner="Loading the YOLO11n model")
def _load_yolo(model_path: str, imgsz: int) -> YOLODetector:
    """Load a YOLO model once per (model, size); Streamlit keeps it in memory."""
    from yolo_detection import YOLODetector
    return YOLODetector(model_path, imgsz=imgsz)


def get_yolo(imgsz: int, conf: float, model_path: str | None = None, naming: str = "hsv",
             use_onnx: bool = False) -> YOLODetector:
    """Cached detector; ONNX models are exported once per model and size (improvement 9)."""
    model_path = model_path or DEFAULT_MODEL
    if use_onnx:
        model_path = _onnx_file(model_path, imgsz)
    det = copy.copy(_load_yolo(model_path, imgsz))  # shallow copy: shares the weights, own settings
    det.conf, det.naming = conf, naming
    return det


@st.cache_data(show_spinner=False, max_entries=32)
def yolo_detect_cached(img: np.ndarray, imgsz: int, conf: float, model_path: str | None = None, naming: str = "hsv",
                       use_onnx: bool = False, k: int = 3) -> tuple[list[dict], float, dict[str, float]]:
    """YOLO + K-Means on one image, cached by the image and the settings.

    Changing an unrelated widget (a filter, a page element) re-runs the script,
    but the same image with the same settings is then read from the cache
    instead of running the network again.
    Returns (detections, total time in ms, time per stage in ms), all from the first run.
    """
    det = get_yolo(imgsz, conf, model_path, naming, use_onnx)
    stages = {}
    t0 = time.perf_counter()
    dets = det.detect(img, k=k, timings=stages)
    return dets, (time.perf_counter() - t0) * 1000, stages


def yolo_available() -> bool:
    """Return True if the ultralytics package can be imported."""
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


def download_png(img: np.ndarray, filename: str, key: str) -> None:
    """Show a download button for an image as PNG."""
    st.download_button("Download result (PNG)", image_to_png_bytes(img), file_name=filename,
                       mime="image/png", key=key)


def hue_strip(h_min: int, h_max: int, width: int = 360, height: int = 18) -> np.ndarray:
    """Hue bar with the selected range highlighted (helps when choosing H sliders)."""
    h = np.tile(np.linspace(0, 179, width).astype(np.uint8), (height, 1))
    strip = cv2.cvtColor(np.dstack([h, np.full_like(h, 255), np.full_like(h, 255)]), cv2.COLOR_HSV2BGR)
    sel = (h >= h_min) & (h <= h_max) if h_min <= h_max else (h >= h_min) | (h <= h_max)
    strip[~sel] = (strip[~sel] * 0.22).astype(np.uint8)
    return strip


def histogram_fig(img: np.ndarray, space: str, title: str) -> go.Figure:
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


def v_histogram_fig(before: np.ndarray, after: np.ndarray, title: str) -> go.Figure:
    """Brightness (V of HSV, or gray level) histogram before vs after an operation."""
    def v(img: np.ndarray) -> np.ndarray:
        """Brightness (V channel of HSV)."""
        return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    fig = go.Figure()
    for img, name, colour in [(before, "Before", ui.SERIES[0]), (after, "After", ui.SERIES[1])]:
        h = cp.compute_histograms(v(img))[0]
        fig.add_trace(go.Scatter(x=np.arange(256), y=h, mode="lines", name=name, line=dict(color=colour, width=2),
                                 hovertemplate=f"{name}: value %{{x}}<br>%{{y:,.0f}} pixels<extra></extra>"))
    ui.style_fig(fig, 280, title, "Brightness value", "Pixel count")
    fig.update_xaxes(range=[0, 255])
    return fig


def brightness_stats(img: np.ndarray) -> tuple:
    """Mean and standard deviation of brightness (the V channel for colour images)."""
    v = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    return float(v.mean()), float(v.std())


BOX_COL = "Box x1,y1,x2,y2"


def detection_rows(dets: list[dict], kind: str) -> list[dict]:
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


def results_panel(dets: list[dict], ms: float, kind: str, stages: dict[str, float] | None = None) -> None:
    """Right-hand results panel: metric cards, time per stage, per-colour counts and the detection table."""
    counts = cd.count_by_colour(dets)
    ui.metric_row([("Objects", len(dets), "", "after filtering"),
                   ("Colours", len(counts), "", "distinct colour labels")], 2)
    ui.metric_row([("Processing time", f"{ms:.1f}", "ms", "detection, per image"),
                   ("Throughput", f"{1000 / max(ms, 1e-3):.0f}", "FPS", "1000 / time")], 2)
    if stages:
        ui.stage_bar(stages, "Time per stage")
    if counts:
        ui.kv_card("Objects per colour",
                   [(f'{ui.swatch(DRAW_COLOURS.get(c, (200, 200, 200)))} {c}', n) for c, n in counts.items()])
    cols = ["#", "Label", "Colour", "Conf.", BOX_COL] + (["Palette"] if kind == "yolo" else [])
    ui.html_table(detection_rows(dets, kind), cols, numeric=("#",), scroll=True,
                  html_cols=("Colour", BOX_COL, "Palette"),
                  title="Detections", nowrap=True)
    if dets:  # improvement 19: export the table
        st.download_button("Download detections (CSV)", detections_csv(dets, kind), f"{kind}_detections.csv",
                           "text/csv", key=f"csv_{kind}")


def detection_records(dets: list[dict], kind: str, frame_no: int | None = None) -> list[dict]:
    """One plain dict per detection: label, colour, confidence, box (x1, y1, x2, y2), centroid, area."""
    rows = []
    for i, d in enumerate(dets, start=1):
        if kind == "classical":
            x, y, w, h = d["bbox"]
            x1, y1, x2, y2 = x, y, x + w, y + h
        else:
            x1, y1, x2, y2 = d["bbox"]
        row = {} if frame_no is None else {"frame": frame_no}
        row.update({"id": i, "track_id": d.get("track_id", ""), "label": d["label"], "colour": d.get("colour", ""),
                    "class": d.get("class_name", d.get("shape", "")),
                    "confidence": round(d["conf"], 4) if "conf" in d else "",
                    "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                    "centroid_x": int(d["centroid"][0]), "centroid_y": int(d["centroid"][1]),
                    "area_px": int(d.get("area", (x2 - x1) * (y2 - y1)))})
        rows.append(row)
    return rows


def detections_csv(dets: list[dict], kind: str) -> bytes:
    """CSV bytes of the detections of one image (download button)."""
    return pd.DataFrame(detection_records(dets, kind)).to_csv(index=False).encode()


def line_settings(prefix: str) -> tuple[str, float] | None:
    """Sidebar-free controls for the counting line. Returns (orientation, position) or None."""
    on = st.checkbox("Count objects crossing a line", key=f"{prefix}_line_on",
                     help="Needs tracking: every object keeps its ID, so a change of side can be detected.")
    if not on:
        return None
    c1, c2 = st.columns(2)
    orientation = c1.radio("Line", ["vertical", "horizontal"], horizontal=True, key=f"{prefix}_line_or")
    position = c2.slider("Line position (% of the frame)", 5, 95, 50, 5, key=f"{prefix}_line_pos") / 100
    return orientation, position


def run_video_loop(process: Process, path: str, prefix: str, max_frames: int, max_side: int,
                   line: tuple[str, float] | None = None) -> None:
    """Play a video through process(frame) -> (annotated frame, detections).

    Shows a live preview, then offers the processed video (MP4) and a per-frame
    detection table (CSV). line = (orientation, position) adds a LineCounter.
    """
    kind = "classical" if prefix == "classical" else "yolo"
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        log.warning("Video could not be opened: %s", path)
        st.error("The video could not be opened. Please upload an MP4, AVI, MOV or MKV file.")
        return
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
    holder, info, bar = st.empty(), st.empty(), st.progress(0.0)
    fpsc, writer, counter, n, rows = FPSCounter(), None, None, 0, []
    names = direction_names(line[0]) if line else None
    failed = False
    out_path = Path(tempfile.gettempdir()) / f"{prefix}_result_{int(time.time())}.mp4"
    try:
        while n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame = resize_keep_aspect(frame, max_side)
            try:
                out, dets = process(frame)
            except Exception as e:  # show the problem instead of a stack trace, keep what was processed
                log.exception("Processing failed at frame %d", n)
                st.error(f"Processing stopped at frame {n}: {e}")
                failed = True
                break
            rows += detection_records(dets, kind, frame_no=n)
            if line:
                if counter is None:
                    counter = LineCounter(*line_points(frame.shape, *line))
                counter.update(dets, n)
                counter.draw(out, names)
            out = ui.draw_fps(out, fpsc.tick())
            if writer is None:
                h, w = out.shape[:2]
                fps_out = cap.get(cv2.CAP_PROP_FPS) or 25  # keep the source speed
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
            writer.write(out)
            holder.image(bgr_to_rgb(out), width="stretch")
            n += 1
            bar.progress(min(n / min(total, max_frames), 1.0))
            info.caption(f"Frame {n} of {min(total, max_frames)}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if writer is None:
        if not failed:
            st.warning("The video has no readable frames.")
        return
    st.toast(f"Video processed: {n} frames.")
    log.info("Video processed: %d frames, %d detections", n, len(rows))
    if not rows:
        ui.note("No objects were detected in this video. Check the colour or model settings, or try another video.")
    if counter is not None:
        ui.metric_row([(names[0].capitalize(), counter.totals["forward"]),
                       (names[1].capitalize(), counter.totals["backward"])], 2)
        if counter.by_colour:
            ui.kv_card("Crossings per colour", [(c, f"{v['forward']} {names[0]}, {v['backward']} {names[1]}")
                                                for c, v in sorted(counter.by_colour.items())])
    if rows:  # objects per frame: shows when detection is stable and when objects are lost
        per_frame = pd.DataFrame(rows).groupby("frame").size().reindex(range(n), fill_value=0)
        fig = go.Figure(go.Scatter(x=per_frame.index, y=per_frame.values, mode="lines", line=dict(color="#00D4FF"),
                                   hovertemplate="frame %{x}<br>%{y} objects<extra></extra>"))
        if counter is not None:
            for e in counter.events:
                fig.add_vline(x=e["frame"], line_width=1, line_dash="dot", line_color="#9aa0a6")
        ui.style_fig(fig, 220, "Objects per frame" + (" (dotted lines: line crossings)" if counter else ""),
                     "frame", "objects", legend=False)
        ui.show_fig(fig)
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download processed video (MP4)", out_path.read_bytes(), file_name=f"{prefix}_result.mp4",
                       mime="video/mp4", key=f"{prefix}_dlvid")
    d2.download_button("Download detections per frame (CSV)", pd.DataFrame(rows).to_csv(index=False).encode(),
                       file_name=f"{prefix}_frames.csv", mime="text/csv", key=f"{prefix}_dlframes",
                       disabled=not rows)
    if counter is not None:
        ev_df = pd.DataFrame(counter.events, columns=["frame", "track_id", "colour", "label", "direction"])
        d3.download_button("Download line crossings (CSV)", ev_df.to_csv(index=False).encode(),
                           file_name=f"{prefix}_crossings.csv", mime="text/csv", key=f"{prefix}_dlcross")


def run_live_webcam(process: Process, prefix: str, max_side: int, line: tuple[str, float] | None = None) -> None:
    """Live webcam loop on the computer running Streamlit, with FPS overlay and LIVE status."""
    run = st.toggle("Start live webcam", key=f"{prefix}_live")
    if not run:
        st.caption("Reads camera 0 on the computer running this app. Switch off to stop.")
        return
    cap = ThreadedCapture(CAMERA_INDEX)  # improvement 11: frames are read in a background thread
    if not cap.isOpened():
        cap.release()
        log.warning("No camera found at index %d", CAMERA_INDEX)
        st.error("No camera was found on the computer running this app. Connect a webcam, or use a sample "
                 "image, an uploaded image or a video instead.")
        return
    ui.live_indicator()
    holder, fpsc, counter, n = st.empty(), FPSCounter(), None, 0
    try:
        while True:
            ok, frame = read_frame(cap)  # waits for the next frame, at most CAMERA_TIMEOUT_S seconds
            if not ok:
                if n == 0:
                    log.warning("Camera opened but sent no frames")
                    st.error(f"The camera sent no picture within {CAMERA_TIMEOUT_S:.0f} seconds. Close other "
                             "programs that use the camera and try again.")
                else:
                    st.warning("The camera stopped sending frames.")
                break
            frame = resize_keep_aspect(frame, max_side)
            try:
                out, dets = process(frame)
            except Exception as e:
                log.exception("Processing failed on a webcam frame")
                st.error(f"Processing stopped: {e}")
                break
            if line:
                if counter is None:
                    counter = LineCounter(*line_points(frame.shape, *line))
                counter.update(dets, n)
                counter.draw(out, direction_names(line[0]))
            holder.image(bgr_to_rgb(ui.draw_fps(out, fpsc.tick())), width="stretch")
            n += 1
            time.sleep(0.001)
    finally:
        cap.release()
