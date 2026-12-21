"""
Colour Spaces page: channels, histograms, equalization and from-scratch code.
"""

from __future__ import annotations

import streamlit as st

import colour_processing as cp
import ui_components as ui
from app_common import download_png, histogram_fig


def render(inp: dict) -> None:
    """Colour Spaces page: channels, histograms and from-scratch vs OpenCV."""
    img = inp["img"]
    input_caption = inp["caption"]
    input_title = inp["title"]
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
