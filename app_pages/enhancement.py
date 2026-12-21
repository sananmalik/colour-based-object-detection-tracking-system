"""
Enhancement page: gamma, stretching, CLAHE, white balance, filters, pseudo-colour.
"""

from __future__ import annotations

import cv2
import streamlit as st

import colour_processing as cp
import ui_components as ui
from app_common import brightness_stats, download_png, v_histogram_fig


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


def render(inp: dict) -> None:
    """Enhancement page: gamma, stretching, CLAHE, white balance, filters, pseudo-colour."""
    img = inp["img"]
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
