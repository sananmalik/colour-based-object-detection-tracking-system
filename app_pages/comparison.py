"""
Comparison page: both methods on the current image, lighting test and the saved evaluation.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import classical_detection as cd
import evaluation as ev
import ui_components as ui
from app_common import get_yolo, METHOD_COLOURS, yolo_available, yolo_detect_cached
from utils import OUTPUT_DIR


def f1_fig(acc: pd.DataFrame) -> go.Figure:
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


def counts_fig(acc: pd.DataFrame) -> go.Figure:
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


def fps_fig(fps: pd.DataFrame) -> go.Figure:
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


def robustness_fig(real: pd.DataFrame) -> go.Figure:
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


def tracking_fig(trk: pd.DataFrame) -> go.Figure:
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


def render(inp: dict) -> None:
    """Comparison page: current image, lighting test and the saved evaluation results."""
    img = inp["img"]
    ui.page_header("Comparison", "Classical DIP and YOLOv8 on the current image, under simulated lighting, and in "
                                 "the full evaluation.")
    tabs = st.tabs(["Current image", "Accuracy", "Error analysis", "Tracking, speed and real photos",
                    "Noise, counting and timing", "Limitations"])
    res = OUTPUT_DIR / "part3"
    have = (res / "accuracy.csv").exists()
    with tabs[0]:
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
            try:
                ydet = get_yolo(640, 0.35) if yolo_available() else None
            except Exception as e:  # e.g. yolov8n.pt missing and no internet to download it
                ydet = None
                st.error(f"YOLOv8 could not be loaded: {e}")
            if ydet is not None:
                with st.spinner("Running YOLOv8 detection"):
                    yd, y_ms, _ = yolo_detect_cached(img, 640, 0.35)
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
                    if ydet is not None:
                        r["YOLOv8n + K-Means"] = len(yolo_detect_cached(im, 640, 0.35)[0])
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

    with tabs[1]:
        ui.section_header("Accuracy on synthetic scenes", "Synthetic scenes with ground truth (3 runs x 40 images "
                                                          "per condition, mean and standard deviation) and robustness "
                                                          "on real photos. Generated by run_part3_demo.py.")
        if not have:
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

            def cell(c: str, m: str) -> str:
                """Table cell 'mean ± std', highlighted if it is the best of its row."""
                text = f"{f1.loc[c, m]:.2f}" + (f" \u00b1 {std.loc[c, m]:.2f}" if std is not None else "")
                return ui.best(text) if f1.loc[c, m] >= f1.loc[c, methods].max() - 1e-9 else text
            ui.html_table([{"Condition": c, **{m: cell(c, m) for m in methods}} for c in f1.index],
                          ["Condition"] + methods, numeric=tuple(methods), html_cols=tuple(methods),
                          title="F1 score by condition (mean \u00b1 std; best per condition highlighted)")
            md = res / "results_table.md"
            if md.exists():
                st.download_button("Download results tables (Markdown)", md.read_text(), "results_table.md",
                                   key="dl_md")

    with tabs[2]:
        if not have:
            ui.info_card("No saved evaluation", "Run <code>python run_part3_demo.py</code> once (about 10-15 minutes; "
                         "<code>--quick</code> takes about 2), then reload this page.")
        else:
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

    with tabs[3]:
        if not have:
            ui.info_card("No saved evaluation", "Run <code>python run_part3_demo.py</code> once (about 10-15 minutes; "
                         "<code>--quick</code> takes about 2), then reload this page.")
        else:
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
                if "mean_iou" in lab:
                    names["mean_iou"] = "Mean IoU"
                cols = list(names.values())
                ui.html_table([{"Method": r["method"], "Photos": int(r["photos"]), "Objects": int(r["objects"]),
                                **{n: f"{r[c]:.2f}" for c, n in names.items()}} for _, r in lab.iterrows()],
                              ["Method", "Photos", "Objects"] + cols, numeric=("Photos", "Objects", *cols),
                              title="Hand-labelled real photos (label more with annotate.py)")
            if (res / "real_confusion.csv").exists():
                rc = pd.read_csv(res / "real_confusion.csv")
                if len(rc):
                    with ui.card_container():
                        rc_method = st.selectbox("Method", list(dict.fromkeys(rc["method"])), key="rc_method")
                        t = rc[rc["method"] == rc_method].pivot_table(index="true", columns="predicted", values="count",
                                                                      aggfunc="sum", fill_value=0)
                        t = t[sorted(c for c in t.columns if c != "missed") + [c for c in t.columns if c == "missed"]]
                        ui.show_fig(ui.heatmap_fig(t, "Real photos: true vs predicted colour (counts; missed = not "
                                                      "found)", "Predicted colour", "True colour", height=340))

    with tabs[4]:
        if not have:
            ui.info_card("No saved evaluation", "Run <code>python run_part3_demo.py</code> once (about 10-15 minutes; "
                         "<code>--quick</code> takes about 2), then reload this page.")
        else:
            ui.section_header("Noise, counting and time per stage", "Which filter to use before detection, how well "
                                                                    "the line counter counts, and where the time goes.")
            if (res / "noise_filters.csv").exists():
                noise = pd.read_csv(res / "noise_filters.csv")
                n1, n2 = st.columns(2, gap="large")
                colours = {"No filter": "#9aa0a6", "Gaussian 5x5": "#00D4FF", "Median 5x5": "#f47230",
                           "Bilateral (d = 9)": "#00b894"}
                for col, (kind, part) in zip((n1, n2), noise.groupby("noise", sort=False)):
                    fig = go.Figure([go.Scatter(x=part[part["filter"] == f]["level"], y=part[part["filter"] == f]["f1"],
                                                mode="lines+markers", name=f, line=dict(color=c))
                                     for f, c in colours.items()])
                    ui.style_fig(fig, 300, f"{kind}: F1 with each filter before detection",
                                 "noise level", "F1")
                    with col, ui.card_container():
                        ui.show_fig(fig)
            s1, s2 = st.columns(2, gap="large")
            if (res / "line_counting.csv").exists():
                lc = pd.read_csv(res / "line_counting.csv")
                ui.html_table([{"Method": r["method"], "Line": r["line position"], "True": int(r["true crossings"]),
                                "Counted": int(r["counted"]), "Error %": f"{r['error %']:.0f}"}
                               for _, r in lc.iterrows()],
                              ["Method", "Line", "True", "Counted", "Error %"], numeric=("True", "Counted", "Error %"),
                              title="Line-crossing counter (true vs counted crossings)", target=s1, nowrap=True)
            if (res / "stage_timing.csv").exists():
                stg = pd.read_csv(res / "stage_timing.csv")
                ui.html_table([{"Pipeline": r["pipeline"], "Stage": r["stage"], "ms": f"{r['ms']:.2f}"}
                               for _, r in stg.iterrows()], ["Pipeline", "Stage", "ms"], numeric=("ms",),
                              title="Time per stage (ms per 640 x 480 image)", target=s2, nowrap=True)

    with tabs[5]:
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
