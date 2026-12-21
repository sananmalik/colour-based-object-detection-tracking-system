"""
ui_components.py
----------------
Reusable UI pieces for app.py, so the page code stays short and consistent.

  inject_css()                    load styles.py once per run
  hero(), page_header(), section_header()
  metric_card() / metric_row()    numbers in JetBrains Mono inside cards
  image_card()                    image inside a card with a caption line
  info_card(), kv_card(), note()  text cards
  html_table()                    styled table from a list of dicts
  pipeline_diagram()              boxes and arrows built with HTML
  card_container()                st.container that looks like a card
  style_fig()                     shared Plotly layout (dark, transparent)
  draw_boxes()                    clean bounding boxes and labels on an image
  draw_fps()                      FPS read-out drawn on a video frame
"""

from __future__ import annotations

import base64
import html
import itertools

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from styles import ACCENT, BORDER, CSS, MUTED, TEXT
from utils import DRAW_COLOURS

# Chart colours (validated for colour-blind separation on the dark surface)
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"]  # dark-mode palette slots 1-6
SEQ_SCALE = [[0.0, "#141A2A"], [0.5, "#1f5f9e"], [1.0, "#5fb0ff"]]           # one-hue sequential (heatmaps)
CHANNEL_COLOURS = {"R": "#eb6263", "G": "#0aac23", "B": "#338ced"}
NEUTRAL = "#C9CED8"
_ids = itertools.count()


# ---------------------------------------------------------------------------
# Page structure
# ---------------------------------------------------------------------------
def inject_css() -> None:
    """Insert the app's stylesheet (from styles.py) once per run."""
    st.markdown(CSS, unsafe_allow_html=True)


def _e(text: object) -> str:
    """Escape user-visible text for safe HTML."""
    return html.escape(str(text))


def hero(title: str, subtitle: str, meta: str) -> None:
    """Large title block used on the Home page."""
    st.markdown(f"""<div class="hero"><h1>{_e(title)}</h1>
    <div class="subtitle">{_e(subtitle)}</div><div class="meta">{_e(meta)}</div></div>""",
                unsafe_allow_html=True)


def context_bar(title: str, chips: list[tuple[str, str]]) -> None:
    """Slim bar at the top of every page except Home: project title left, input details right.

    chips: list of (label, value), e.g. [("Input", "Fruits (photo)"), ("Size", "512 x 480 px")].
    """
    items = "".join(f'<span class="chip"><span class="cl">{_e(k)}</span>{_e(v)}</span>' for k, v in chips)
    st.markdown(f'<div class="ctx"><div class="ctx-t">{_e(title)}</div><div class="ctx-c">{items}</div></div>',
                unsafe_allow_html=True)


def sidebar_footer(lines: list[str]) -> None:
    """Small text at the bottom of the sidebar (team and course)."""
    st.sidebar.markdown('<div class="sb-foot">' + "<br>".join(_e(t) for t in lines) + "</div>",
                        unsafe_allow_html=True)


STAGE_COLOURS = ["#00D4FF", "#257de0", "#00b894", "#f2a600", "#f47230", "#ee7fac", "#9aa0a6"]


def stage_bar(stages: dict[str, float], title: str = "Time per stage", target: DeltaGenerator | None = None) -> None:
    """One horizontal bar split into the pipeline stages (width = share of the time), with a legend.

    stages: {stage name: milliseconds}, in pipeline order.
    """
    total = sum(stages.values()) or 1e-9
    segs, rows = "", ""
    for i, (name, ms) in enumerate(stages.items()):
        col = STAGE_COLOURS[i % len(STAGE_COLOURS)]
        share = 100 * ms / total
        segs += f'<div class="seg" style="width:{share:.2f}%;background:{col}" title="{_e(name)}: {ms:.2f} ms"></div>'
        rows += (f'<div class="k"><span class="swatch" style="background:{col}"></span>{_e(name)}</div>'
                 f'<div class="v">{ms:.2f} ms</div><div class="v pct">{share:.0f}%</div>')
    (target or st).markdown(
        f'<div class="card"><h4>{_e(title)}</h4><div class="stagebar">{segs}</div>'
        f'<div class="kv kv3">{rows}<div class="k"><b>Total</b></div><div class="v"><b>{total:.2f} ms</b></div>'
        f'<div class="v pct"></div></div></div>', unsafe_allow_html=True)


def page_header(title: str, description: str) -> None:
    """Page title with a one-line description."""
    st.markdown(f'<div class="page-head"><h2>{_e(title)}</h2><p>{_e(description)}</p></div>',
                unsafe_allow_html=True)


def section_header(title: str, description: str | None = None) -> None:
    """Section title with an optional subtitle."""
    d = f"<p>{_e(description)}</p>" if description else ""
    st.markdown(f'<div class="section-head"><h3>{_e(title)}</h3>{d}</div>', unsafe_allow_html=True)


def sidebar_label(text: str) -> None:
    """Small uppercase label in the sidebar."""
    st.sidebar.markdown(f'<div class="sb-label">{_e(text)}</div>', unsafe_allow_html=True)


def card_container() -> DeltaGenerator:
    """A Streamlit container styled as a card (for charts and widgets)."""
    return st.container(key=f"card_{next(_ids)}")


def note(text: str) -> None:
    """Muted explanatory text."""
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------
def metric_card(label: str, value: object, unit: str = "", sub: str = "") -> str:
    """Return the HTML for one metric card."""
    u = f'<span class="unit">{_e(unit)}</span>' if unit else ""
    s = f'<div class="sub">{_e(sub)}</div>' if sub else ""
    return (f'<div class="card metric"><div class="label">{_e(label)}</div>'
            f'<div class="value">{_e(value)}{u}</div>{s}</div>')


def metric_row(items: list[tuple], columns: int | None = None) -> None:
    """items: list of (label, value, unit, sub). Renders them in equal columns."""
    cols = st.columns(columns or len(items))
    for col, item in zip(itertools.cycle(cols), items):
        label, value, *rest = item
        unit = rest[0] if len(rest) > 0 else ""
        sub = rest[1] if len(rest) > 1 else ""
        col.markdown(metric_card(label, value, unit, sub), unsafe_allow_html=True)


def to_data_uri(img: np.ndarray, quality: int = 90) -> str:
    """Encode a BGR / grayscale image as a JPEG data URI for HTML <img>."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def image_card(img: np.ndarray, title: str, side_text: str = "", description: str = "",
               target: DeltaGenerator | None = None) -> None:
    """Image (BGR or grayscale) inside a card with a caption line underneath."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    side = f'<span class="s">{_e(side_text)}</span>' if side_text else ""
    desc = f'<div class="desc">{_e(description)}</div>' if description else ""
    (target or st).markdown(
        f'<div class="card img-card"><img src="{to_data_uri(img)}" alt="{_e(title)}"/>'
        f'<div class="cap"><span class="t">{_e(title)}</span>{side}</div>{desc}</div>',
        unsafe_allow_html=True)


def info_card(title: str, body_html: str, target: DeltaGenerator | None = None) -> None:
    """Card with a title and a paragraph of HTML text."""
    (target or st).markdown(f'<div class="card"><h4>{_e(title)}</h4><p>{body_html}</p></div>',
                            unsafe_allow_html=True)


def swatch(bgr: tuple[int, int, int]) -> str:
    """HTML for a small square showing a colour."""
    b, g, r = [int(c) for c in bgr]
    return f'<span class="swatch" style="background: rgb({r},{g},{b});"></span>'


def kv_card(title: str, rows: list[tuple[str, object]], target: DeltaGenerator | None = None) -> None:
    """rows: list of (key_html, value_text)."""
    body = "".join(f'<div class="k">{k}</div><div class="v">{_e(v)}</div>' for k, v in rows)
    (target or st).markdown(f'<div class="card"><h4>{_e(title)}</h4><div class="kv">{body}</div></div>',
                            unsafe_allow_html=True)


def html_table(rows: list[dict], columns: list[str], numeric: tuple = (), html_cols: tuple = (),
               title: str | None = None, target: DeltaGenerator | None = None, scroll: bool = False,
               nowrap: bool = False) -> None:
    """Render a list of dicts as a styled table inside a card.

    scroll=True caps the height; nowrap=True keeps every cell on one line
    (the table scrolls sideways instead), for short values such as labels and numbers.
    """
    if not rows:
        return
    head = "".join(f'<th class="{"num" if c in numeric else ""}">{_e(c)}</th>' for c in columns)
    body = ""
    for r in rows:
        cells = ""
        for c in columns:
            v = r.get(c, "")
            text = v if c in html_cols else _e(v)
            cells += f'<td class="{"num" if c in numeric else ""}">{text}</td>'
        body += f"<tr>{cells}</tr>"
    t = f"<h4>{_e(title)}</h4>" if title else ""
    wrap = "tbl-wrap scroll" if scroll else "tbl-wrap"
    cls = "tbl nowrap" if nowrap else "tbl"
    (target or st).markdown(f'<div class="card">{t}<div class="{wrap}"><table class="{cls}"><thead><tr>{head}'
                            f'</tr></thead><tbody>{body}</tbody></table></div></div>', unsafe_allow_html=True)


def best(text: object) -> str:
    """Mark a table cell as the best value of its row (bold, accent colour). Use with html_cols."""
    return f'<span class="best">{_e(text)}</span>'


def pipeline_diagram(steps: list[tuple[str, str]]) -> None:
    """steps: list of (title, description). Drawn as boxes joined by arrows."""
    parts = []
    for i, (t, d) in enumerate(steps, start=1):
        parts.append(f'<div class="pipe-step"><div class="n">{i:02d}</div><div class="t">{_e(t)}</div>'
                     f'<div class="d">{_e(d)}</div></div>')
        if i < len(steps):
            parts.append('<div class="pipe-arrow">&#8594;</div>')
    st.markdown(f'<div class="card"><div class="pipeline">{"".join(parts)}</div></div>', unsafe_allow_html=True)


def live_indicator(target: DeltaGenerator | None = None) -> None:
    """Small 'live' status label for the webcam view."""
    (target or st).markdown('<span class="live"><span class="dot"></span>LIVE</span>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Plotly
# ---------------------------------------------------------------------------
def style_fig(fig: go.Figure, height: int = 320, title: str | None = None, x_title: str | None = None,
              y_title: str | None = None, legend: bool = True) -> go.Figure:
    """Apply the shared dark, transparent chart style."""
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=TEXT, size=12),
        title=None, meta={"card_title": title},
        margin=dict(l=10, r=10, t=16, b=10), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#141A2A", bordercolor=BORDER, font=dict(family="JetBrains Mono, monospace")),
        bargap=0.25, bargroupgap=0.06,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.12)",
                     linecolor="rgba(255,255,255,0.15)", title_text=x_title, title_font=dict(color=MUTED))
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.12)",
                     linecolor="rgba(255,255,255,0.15)", title_text=y_title, title_font=dict(color=MUTED))
    fig.update_traces(marker_line_width=0, selector=dict(type="bar"))
    return fig


def heatmap_fig(table: pd.DataFrame, title: str | None = None, x_title: str | None = None,
                y_title: str | None = None, height: int = 360, zmax: float = 1.0, fmt: str = ".2f") -> go.Figure:
    """Annotated heatmap of a DataFrame (rows x columns) on a single-hue sequential scale."""
    import plotly.graph_objects as go
    z = table.values.astype(float)
    xs, ys = [str(c) for c in table.columns], [str(i) for i in table.index]
    fig = go.Figure(go.Heatmap(z=z, x=xs, y=ys, colorscale=SEQ_SCALE, zmin=0, zmax=zmax, showscale=False,
                               hovertemplate="%{y}<br>%{x}<br>%{z:.2f}<extra></extra>", xgap=2, ygap=2))
    # value labels: dark text on light cells, light text on dark cells (readable on every cell)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            light_cell = z[i, j] / zmax > 0.6
            fig.add_annotation(x=x, y=y, text=format(z[i, j], fmt), showarrow=False,
                               font=dict(family="JetBrains Mono, monospace", size=11,
                                         color="#0B0F19" if light_cell else "#E6EDF7"))
    style_fig(fig, height, title, x_title, y_title, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="bottom")
    return fig


def before_after_slider(before: np.ndarray, after: np.ndarray, width: int = 860, label_before: str = "Before",
                        label_after: str = "After") -> None:
    """Improvement 16: before/after comparison slider that works OFFLINE.

    Two images are stacked; the 'before' image is clipped at the divider
    position (CSS clip-path). Dragging anywhere on the image or using the
    range control moves the divider. Everything is inline HTML and JavaScript,
    so no script is downloaded from the internet.
    """
    h, w = before.shape[:2]
    height = int(round(width * h / w))
    b, a = to_data_uri(before), to_data_uri(after)
    doc = f"""
<style>
  body {{ margin: 0; background: transparent; font-family: Inter, system-ui, sans-serif; }}
  .ba {{ position: relative; width: 100%; max-width: {width}px; aspect-ratio: {w} / {h}; margin: 0 auto;
         border-radius: 10px; overflow: hidden; cursor: ew-resize; user-select: none; touch-action: none; }}
  .ba img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block;
             pointer-events: none; }}
  .ba .top {{ clip-path: inset(0 50% 0 0); }}
  .ba .line {{ position: absolute; top: 0; bottom: 0; left: 50%; width: 2px; background: #ffffff;
               transform: translateX(-1px); box-shadow: 0 0 0 1px rgba(0,0,0,0.25); }}
  .ba .knob {{ position: absolute; top: 50%; left: 50%; width: 30px; height: 30px; margin: -15px 0 0 -15px;
               border-radius: 50%; background: #ffffff; border: 1px solid rgba(0,0,0,0.25); }}
  .ba .knob::before, .ba .knob::after {{ content: ""; position: absolute; top: 10px; border: 5px solid transparent; }}
  .ba .knob::before {{ left: 3px; border-right-color: #0B0F19; }}
  .ba .knob::after {{ right: 3px; border-left-color: #0B0F19; }}
  .ba .lab {{ position: absolute; top: 10px; padding: 3px 8px; border-radius: 6px; font-size: 12px;
              background: rgba(11,15,25,0.72); color: #E6EAF2; }}
  .ba .l1 {{ left: 10px; }} .ba .l2 {{ right: 10px; }}
</style>
<div class="ba" id="ba" role="slider" aria-label="Before and after divider" aria-valuemin="0"
     aria-valuemax="100" aria-valuenow="50" tabindex="0">
  <img src="{a}" alt="{html.escape(label_after)}"/>
  <img class="top" id="top" src="{b}" alt="{html.escape(label_before)}"/>
  <div class="line" id="line"></div><div class="knob" id="knob"></div>
  <span class="lab l1">{html.escape(label_before)}</span><span class="lab l2">{html.escape(label_after)}</span>
</div>
<script>
(() => {{
  const box = document.getElementById("ba"), upper = document.getElementById("top"),
        line = document.getElementById("line"), knob = document.getElementById("knob");
  let pos = 50, dragging = false;
  function set(p) {{
    pos = Math.max(0, Math.min(100, p));
    upper.style.clipPath = "inset(0 " + (100 - pos) + "% 0 0)";
    line.style.left = pos + "%"; knob.style.left = pos + "%";
    box.setAttribute("aria-valuenow", Math.round(pos));
  }}
  function fromEvent(e) {{ const r = box.getBoundingClientRect(); set(100 * (e.clientX - r.left) / r.width); }}
  box.addEventListener("pointerdown", e => {{ dragging = true; box.setPointerCapture(e.pointerId); fromEvent(e); }});
  box.addEventListener("pointermove", e => {{ if (dragging) fromEvent(e); }});
  box.addEventListener("pointerup", () => dragging = false);
  box.addEventListener("keydown", e => {{
    if (e.key === "ArrowLeft") set(pos - 2); if (e.key === "ArrowRight") set(pos + 2);
  }});
}})();
</script>"""
    if hasattr(st, "iframe"):  # Streamlit >= 1.52; components.v1.html is deprecated
        st.iframe(doc, height=height + 6)
    else:
        import streamlit.components.v1 as components
        components.html(doc, height=height + 6)


def show_fig(fig: go.Figure, target: DeltaGenerator | None = None) -> None:
    """Show a chart; its title (from style_fig) is drawn as an HTML heading above the figure."""
    meta = fig.layout.meta or {}
    title = meta.get("card_title") if isinstance(meta, dict) else None
    if title:
        (target or st).markdown(f'<div class="chart-title">{_e(title)}</div>', unsafe_allow_html=True)
    (target or st).plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Drawing on images
# ---------------------------------------------------------------------------
def _rounded_rect(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], colour: tuple,
                  thickness: int, r: int) -> None:
    """Rectangle with rounded corners; thickness < 0 fills it."""
    x1, y1 = p1
    x2, y2 = p2
    r = int(max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), colour, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), colour, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, colour, -1, cv2.LINE_AA)
        return
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), colour, thickness, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), colour, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), colour, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), colour, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, colour, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, colour, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, colour, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, colour, thickness, cv2.LINE_AA)


def _label_bg(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    """Label background: the box colour, darkened if it is too light for white text."""
    b, g, r = bgr
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum > 140:
        k = 140 / lum
        return (int(b * k), int(g * k), int(r * k))
    return bgr


def _overlaps(r: tuple, others: list[tuple]) -> bool:
    """True if rectangle r = (x1, y1, x2, y2) overlaps any rectangle in others."""
    return any(r[0] < o[2] and o[0] < r[2] and r[1] < o[3] and o[1] < r[3] for o in others)


def draw_boxes(img: np.ndarray, items: list[dict], centroids: bool = True) -> np.ndarray:
    """Draw clean detection boxes.

    items: list of dicts with box=(x1, y1, x2, y2), colour (name), label, conf (0-1 or None),
           optional centroid. The box uses the detected colour; the label sits on a filled
           background with white text; confidence is shown as a percentage.
    All boxes are drawn first and the labels second, so no box line crosses a label. Each label
    goes to the first free place: above the box, inside its top edge, below it, or another corner.
    """
    out = img.copy()
    h, w = out.shape[:2]
    scale = max(0.42, min(w, h) / 1100)
    thick = max(2, int(round(min(w, h) / 260)))
    font = cv2.FONT_HERSHEY_DUPLEX
    pad = 5
    for it in items:  # pass 1: boxes and centroids
        x1, y1, x2, y2 = [int(v) for v in it["box"]]
        col = DRAW_COLOURS.get(it.get("colour"), (255, 212, 0))
        _rounded_rect(out, (x1, y1), (x2, y2), col, thick, 6)
        if centroids and it.get("centroid"):
            cv2.circle(out, it["centroid"], thick + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, it["centroid"], thick + 2, col, 1, cv2.LINE_AA)
    placed = []
    for it in items:  # pass 2: labels
        x1, y1, x2, y2 = [int(v) for v in it["box"]]
        col = DRAW_COLOURS.get(it.get("colour"), (255, 212, 0))
        text = it["label"] + (f"  {it['conf'] * 100:.0f}%" if it.get("conf") is not None else "")
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        lw, lh = tw + 2 * pad, th + 2 * pad
        lx = min(max(x1, 0), max(w - lw - 1, 0))
        rx = min(max(x2 - lw, 0), max(w - lw - 1, 0))  # right-aligned with the box
        # above, inside the top edge, below, inside top-right, inside bottom-left
        candidates = [(lx, y1 - lh - 2), (lx, y1 + thick), (lx, y2 + 2), (rx, y1 + thick), (lx, y2 - lh - thick)]
        options = [(cx, cy, cx + lw, cy + lh) for cx, cy in candidates if 0 <= cy and cy + lh < h]
        rect = next((r for r in options if not _overlaps(r, placed)), options[0] if options else
                    (lx, max(y1, 0), lx + lw, max(y1, 0) + lh))
        placed.append(rect)
        _rounded_rect(out, rect[:2], rect[2:], _label_bg(col), -1, 5)
        cv2.putText(out, text, (rect[0] + pad, rect[3] - pad), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    """FPS read-out in the top-left corner of a video frame."""
    text = f"FPS {fps:5.1f}"
    scale = max(0.5, frame.shape[1] / 1100)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
    overlay = frame.copy()
    _rounded_rect(overlay, (10, 10), (10 + tw + 20, 10 + th + 18), (25, 15, 11), -1, 6)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, text, (20, 10 + th + 9), cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def classical_items(dets: list[dict]) -> list[dict]:
    """Convert classical detections (bbox = x, y, w, h) to draw_boxes items."""
    return [{"box": (d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]),
             "colour": d["colour"], "label": d["label"], "conf": None, "centroid": d["centroid"]} for d in dets]


def yolo_items(dets: list[dict]) -> list[dict]:
    """Convert YOLO detections (bbox = x1, y1, x2, y2) to draw_boxes items."""
    return [{"box": d["bbox"], "colour": d.get("colour"), "label": d["label"], "conf": d["conf"],
             "centroid": None} for d in dets]


ACCENT_COLOUR = ACCENT  # re-export for app.py
