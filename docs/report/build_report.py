"""
build_report.py
---------------
Builds Project_Report.pdf from project_report.md (print-ready A4).

Needs (only for building the report, not for the project itself):
    pip install markdown pypdf
    Node.js with Playwright and Chromium  (print_pdf.js)

Run from this folder:
    python build_report.py

Steps:
  1. Number chapters, sections, figures, tables and equations; replace [@fig:x] / [@tab:x].
  2. Render the body (chapters, references, appendices) with page numbers in the footer.
  3. Find on which page every heading, figure and table landed (text of the PDF).
  4. Render the front matter (title page, declaration, acknowledgement, abstract,
     contents, list of figures, list of tables) without page numbers.
  5. Join both into one PDF.
"""

from __future__ import annotations

import ast
import html
import re
import subprocess
from pathlib import Path

import markdown
from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = HERE / "project_report.md"
OUT = HERE / "Project_Report.pdf"
TMP = HERE / "_build"

TITLE = "Smart Colour-Based Object Detection and Tracking System"
SUBTITLE = "using Classical Digital Image Processing and Deep Learning"
TEAM = [("Naveed Ahmed", "2024-UAM-1844"), ("Muhammad Zeeshan", "2024-UAM-1806"), ("Sanan Malik", "2024-UAM-1822")]
COURSE = "Digital Image Processing"
CLASS = "CS 5A"
INSTRUCTOR = "Sir Sehryar Ahmad Khan"
DATE = "December 2026"
SHORT = "Colour-Based Object Detection and Tracking"

CSS = """
@page { size: A4; }
html { font-family: 'Liberation Serif', 'Times New Roman', serif; font-size: 11.5pt; color: #111; }
body { margin: 0; line-height: 1.38; text-align: justify; hyphens: auto; }
h1 { font-size: 17pt; margin: 20pt 0 10pt; padding-bottom: 4pt; border-bottom: 1.2pt solid #1f3b5c;
     color: #1f3b5c; text-align: left; break-after: avoid; }
h1.first { margin-top: 0; }
h1 .num { margin-right: 10pt; }
h2 { font-size: 13pt; margin: 13pt 0 5pt; color: #1f3b5c; text-align: left; break-after: avoid; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; text-align: left; break-after: avoid; }
p { margin: 0 0 6pt; orphans: 3; widows: 3; }
ul, ol { margin: 0 0 8pt; padding-left: 22pt; }
li { margin-bottom: 3pt; }
code { font-family: 'Liberation Mono', monospace; font-size: 9.5pt; }
pre { font-family: 'Liberation Mono', monospace; font-size: 8.3pt; line-height: 1.3; background: #f5f6f8;
      border: 0.6pt solid #c9ced6; padding: 6pt 8pt; white-space: pre-wrap; text-align: left;
      margin: 0 0 10pt; }
pre code { font-size: inherit; }
table { border-collapse: collapse; margin: 0 auto 10pt; font-size: 9.5pt; line-height: 1.3;
        text-align: left; break-inside: avoid; }
tr { break-inside: avoid; }
th { background: #1f3b5c; color: #fff; font-weight: bold; padding: 4pt 6pt; border: 0.6pt solid #1f3b5c; }
td { padding: 3.5pt 6pt; border: 0.6pt solid #b5bcc6; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f2f4f7; }
.pm { font-size: 9pt; } .pm td, .pm th { white-space: nowrap; padding: 3pt 4.5pt; }
.tcap { text-align: center; font-size: 10pt; margin: 8pt 0 4pt; break-after: avoid; }
figure { margin: 8pt 0 10pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 10pt; margin-top: 5pt; text-align: center; padding: 0 12pt; }
.cap-label { font-weight: bold; }
.eq { display: flex; align-items: center; margin: 6pt 0 10pt; font-style: italic; break-inside: avoid; }
.eq .t { flex: 1; text-align: center; }
.eq .n { width: 36pt; text-align: right; font-style: normal; }
.refs ol { padding-left: 26pt; }
.refs li { text-align: left; margin-bottom: 2pt; font-size: 10pt; }
.keywords { margin-top: 12pt; }
/* front matter */
@page cover { size: A4; margin: 0; }
.cover { page: cover; width: 210mm; height: 297mm; position: relative; overflow: hidden; break-after: page;
         font-family: 'Liberation Sans', 'Segoe UI', Arial, sans-serif; text-align: left;
         hyphens: none; color: #14263f; }
.cover .top { position: absolute; inset: 0 0 auto 0; height: 186mm; background: #14263f; color: #fff; }
.cover .bar { position: absolute; top: 17mm; left: 22mm; right: 22mm; display: flex; justify-content: space-between;
              font-size: 11pt; color: #c3cfdf; }
.cover svg { position: absolute; left: 0; top: 34mm; width: 210mm; height: 70mm; }
.cover .name { position: absolute; left: 22mm; right: 20mm; top: 119mm; }
.cover .title { font-size: 33pt; line-height: 1.16; font-weight: 700; letter-spacing: -0.3pt; }
.cover .subtitle { font-size: 14pt; margin-top: 8mm; color: #c3cfdf; }
.cover .hues { position: absolute; top: 186mm; left: 0; width: 100%; height: 3.5mm; display: flex; }
.cover .info { position: absolute; left: 22mm; right: 22mm; top: 206mm; display: flex; gap: 16mm; }
.cover .team { flex: 1.55; } .cover .to { flex: 1; }
.cover .label { font-size: 10.5pt; color: #5b6b80; margin-bottom: 3mm; }
.cover .row { display: flex; justify-content: space-between; align-items: baseline; padding: 3.1mm 0;
              border-bottom: 0.6pt solid #cfd7e2; font-size: 13pt; }
.cover .row:first-of-type { border-top: 0.6pt solid #cfd7e2; }
.cover .row b, .cover .who { font-weight: 700; }
.cover .row span { font-size: 12pt; color: #33455e; font-variant-numeric: tabular-nums; }
.cover .who { font-size: 14pt; line-height: 1.3; margin-bottom: 8mm; }
.cover .course { font-size: 12pt; line-height: 1.5; color: #33455e; }
.cover .date { position: absolute; left: 22mm; right: 22mm; bottom: 17mm; font-size: 11pt; color: #5b6b80; }
.front h1 { break-before: page; margin-top: 0; }
.front h1.same { break-before: auto; margin-top: 24pt; }
.sign { display: flex; justify-content: space-between; margin-top: 24mm; gap: 10mm; }
.sign div { flex: 1; text-align: center; border-top: 0.8pt solid #333; padding-top: 4pt; font-size: 11pt; }
.sign small { display: block; font-size: 9.5pt; color: #444; }
.toc { width: 100%; border: none; font-size: 11.5pt; margin: 0; }
.toc td { border: none; padding: 1.5pt 0; background: none !important; }
.toc td.pg { text-align: right; width: 30pt; }
.toc .l1 td { font-weight: bold; padding-top: 6pt; }
.toc.lst td { font-size: 9.5pt; padding: 1pt 0; }
.toc .l2 td.t { padding-left: 18pt; }
.toc .l3 td.t { padding-left: 40pt; font-size: 11pt; }
.toc td.t span.dots { }
"""

FOOTER = (
    '<div style="width:100%;font-family:Liberation Serif,serif;font-size:9pt;color:#555;'
    'padding:0 20mm 0 25mm;display:flex;justify-content:space-between;">'
    f'<span>{SHORT}</span><span class="pageNumber"></span></div>'
)


# ---------------------------------------------------------------------------
# 1. Pre-processing
# ---------------------------------------------------------------------------
def code_listing(file: str, name: str) -> str:
    """Source of a function or Class.method from a project file, as a fenced block."""
    src = (ROOT / file).read_text(encoding="utf-8")
    tree = ast.parse(src)
    parts = name.split(".")
    nodes = tree.body
    node = None
    for p in parts:
        node = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == p)
        nodes = node.body
    lines = src.splitlines()[node.lineno - 1:node.end_lineno]
    indent = min(len(ln) - len(ln.lstrip()) for ln in lines if ln.strip())
    body = "\n".join(ln[indent:] for ln in lines)
    return f"\n```python\n{body}\n```\n"


def print_copy(path: Path, max_side: int = 1800) -> Path:
    """Smaller JPEG copy of a figure for the PDF (about 200 dpi at full page width)."""
    from PIL import Image
    out = TMP / "img" / (path.stem + ".jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    im.save(out, quality=90, optimize=True)
    return out.resolve()


def preprocess(text: str):
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    figs, tabs = {}, {}
    for m in re.finditer(r"^FIG (\S+) \|", text, flags=re.M):
        figs[m.group(1)] = len(figs) + 1
    for m in re.finditer(r"^TAB (\S+) \|", text, flags=re.M):
        tabs[m.group(1)] = len(tabs) + 1

    def ref(m):
        kind, label = m.group(1), m.group(2)
        n = (figs if kind == "fig" else tabs)[f"{kind}:{label}"]
        return f"{'Figure' if kind == 'fig' else 'Table'} {n}"
    text = re.sub(r"\[@(fig|tab):([\w-]+)\]", ref, text)

    fig_list, tab_list = [], []

    def fig(m):
        label, path, width, cap = [s.strip() for s in m.group(1).split("|", 3)]
        n = figs[label]
        fig_list.append((n, cap))
        src = print_copy(HERE / path).as_uri()
        return (f'<figure><img src="{src}" style="width:{width}%">'
                f'<figcaption><span class="cap-label">Figure {n}.</span> {html.escape(cap)}</figcaption></figure>')
    text = re.sub(r"^FIG (.+)$", fig, text, flags=re.M)

    def tab(m):
        label, cap = [s.strip() for s in m.group(1).split("|", 1)]
        n = tabs[label]
        tab_list.append((n, cap))
        return f'<p class="tcap"><span class="cap-label">Table {n}.</span> {html.escape(cap)}</p>'
    text = re.sub(r"^TAB (.+)$", tab, text, flags=re.M)

    def eq(m):
        body, num = [s.strip() for s in m.group(1).rsplit("|", 1)]
        return f'<div class="eq"><span class="t">{html.escape(body)}</span><span class="n">({num})</span></div>'
    text = re.sub(r"^EQ (.+)$", eq, text, flags=re.M)

    text = re.sub(r"^CODE (\S+) \| (\S+)$", lambda m: code_listing(m.group(1), m.group(2)), text, flags=re.M)

    # number headings
    out, headings = [], []
    ch = sec = sub = 0
    app = 0
    for line in text.split("\n"):
        m = re.match(r"^(#{1,3}) (.+?)(?: \{\.(unnumbered|appendix)\})?$", line)
        if not m:
            out.append(line)
            continue
        level, title, flag = len(m.group(1)), m.group(2), m.group(3)
        if level == 1:
            if flag == "unnumbered":
                num, cls = "", "plain"
            elif flag == "appendix":
                app += 1
                num, cls = "", "appendix"
            else:
                ch += 1
                sec = sub = 0
                num, cls = str(ch), "chapter"
            headings.append((1, num, title, cls))
            label = f'<span class="num">{num}</span>' if num else ""
            out.append(f'<h1 class="{cls}">{label}{html.escape(title)}</h1>')
        elif level == 2:
            sec += 1
            sub = 0
            num = f"{ch}.{sec}"
            headings.append((2, num, title, ""))
            out.append(f"## {num} {title}")
        else:
            sub += 1
            num = f"{ch}.{sec}.{sub}"
            headings.append((3, num, title, ""))
            out.append(f"### {num} {title}")
    return "\n".join(out), headings, fig_list, tab_list


def to_html(md_text: str) -> str:
    # Python-Markdown needs a blank line before a list that follows a paragraph
    lines, fixed = md_text.split("\n"), []
    for line in lines:
        prev = fixed[-1] if fixed else ""
        if re.match(r"^(\d+\.|-) ", line) and prev.strip() and not re.match(r"^\s*(\d+\.|-) ", prev) \
                and not prev.startswith("|"):
            fixed.append("")
        fixed.append(line)
    return markdown.markdown("\n".join(fixed), extensions=["tables", "fenced_code", "sane_lists"])


def page(body: str) -> str:
    return f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>'


def print_pdf(html_text: str, name: str, footer: bool) -> Path:
    TMP.mkdir(exist_ok=True)
    h = TMP / f"{name}.html"
    h.write_text(html_text, encoding="utf-8")
    pdf = TMP / f"{name}.pdf"
    cmd = ["node", str(HERE / "print_pdf.js"), str(h), str(pdf)]
    if footer:
        f = TMP / "footer.html"
        f.write_text(FOOTER, encoding="utf-8")
        cmd.append(str(f))
    subprocess.run(cmd, check=True)
    return pdf


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u00ad", "")).strip().lower()


def find_pages(pdf: Path, needles: list[str]) -> list[int]:
    """First page (1-based) whose text contains each needle; searches forward from the last hit."""
    texts = [norm(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
    result, start = [], 0
    for n in needles:
        key = norm(n)
        hit = next((i for i in range(start, len(texts)) if key in texts[i]), None)
        if hit is None:
            hit = next((i for i in range(len(texts)) if key in texts[i]), start)
        result.append(hit + 1)
        start = hit
    return result


# ---------------------------------------------------------------------------
# 2. Front matter
# ---------------------------------------------------------------------------
def cover_art() -> str:
    """Drawing for the cover: objects found by colour, with box, centre point, label and motion trail."""
    def found(x: float, y: float, w: float, h: float, colour: str, label: str, shape: str,
              dark: bool = False) -> str:
        """One detected object (sizes in mm)."""
        tag = 4 + 1.95 * len(label)
        return (f'{shape}<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{colour}" '
                f'stroke-width="0.7"/>'
                f'<rect x="{x - 0.35}" y="{y - 6}" width="{tag}" height="6" fill="{colour}"/>'
                f'<text x="{x + 1.8}" y="{y - 1.8}" font-size="3.7" font-weight="700" '
                f'fill="{"#14263f" if dark else "#fff"}">{label}</text>'
                f'<circle cx="{x + w / 2}" cy="{y + h / 2}" r="0.9" fill="#fff"/>')

    trail = "".join(f'<circle cx="{22.5 + 5.6 * i}" cy="{57 - 2.6 * i + 0.09 * i * i}" r="{0.5 + 0.13 * i}" '
                    f'fill="#e5383b" opacity="{0.25 + 0.09 * i}"/>' for i in range(8))
    red, yellow, green, blue = "#e5383b", "#ffd23f", "#2fbf71", "#3d8bff"
    return ('<svg viewBox="0 0 210 70">' + trail
            + found(66, 18, 30, 30, red, "Red Circle", f'<circle cx="81" cy="33" r="12.5" fill="{red}"/>')
            + found(110, 34, 24, 24, yellow, "Yellow Square",
                    f'<rect x="112.5" y="36.5" width="19" height="19" fill="{yellow}"/>', True)
            + found(150, 14, 38, 34, blue, "Blue Triangle",
                    f'<path d="M169 17 L185 45 L153 45 Z" fill="{blue}"/>')
            + found(22, 14, 17, 17, green, "Green Circle",
                    f'<circle cx="30.5" cy="22.5" r="6.5" fill="{green}"/>', True)
            + "</svg>")


def title_page() -> str:
    """Cover page. The strip shows the eight hue ranges of config.py, each as wide as its real range."""
    hues = [("#e5383b", 10), ("#ff8c1a", 12), ("#ffd23f", 13), ("#2fbf71", 51), ("#23c4d8", 9), ("#3d8bff", 34),
            ("#9b5de5", 32), ("#f46fb0", 9), ("#e5383b", 10)]
    strip = "".join(f'<div style="flex:{w};background:{c}"></div>' for c, w in hues)
    rows = "".join(f'<div class="row"><b>{n}</b><span>{roll}</span></div>' for n, roll in TEAM)
    return f"""
<div class="cover">
  <div class="top">
    <div class="bar"><span>{COURSE}</span><span>Semester Project Report</span></div>
    {cover_art()}
    <div class="name"><div class="title">{TITLE}</div><div class="subtitle">{SUBTITLE}</div></div>
  </div>
  <div class="hues">{strip}</div>
  <div class="info">
    <div class="team"><div class="label">Submitted by</div>{rows}</div>
    <div class="to"><div class="label">Submitted to</div><div class="who">{INSTRUCTOR}</div>
      <div class="label">Course</div><div class="course">{COURSE}<br>Class {CLASS}</div></div>
  </div>
  <div class="date">{DATE}</div>
</div>"""


def declaration() -> str:
    signs = "".join(f"<div>{n}<small>{roll}</small></div>" for n, roll in TEAM)
    return f"""
<h1 class="plain">Declaration</h1>
<p>We hereby declare that this project report, <i>{TITLE} {SUBTITLE}</i>, and the software described in it
are our own work. We did this work for the course {COURSE} ({CLASS}) under the supervision of {INSTRUCTOR}.
Where we used ideas, methods, libraries, data or images from other sources, we say so in the text and in the list
of references.</p>
<div class="sign">{signs}</div>
<h1 class="plain same">Acknowledgement</h1>
<p>We thank our instructor, {INSTRUCTOR}, for teaching us digital image processing and for the guidance we received
throughout the semester. We also thank the developers of the open-source libraries we used: OpenCV, NumPy,
Matplotlib, Pandas, Streamlit, Plotly, Ultralytics YOLO11 and
PyTorch. The sample images come from the OpenCV and Ultralytics projects.</p>"""


def contents(headings, h_pages, fig_list, f_pages, tab_list, t_pages) -> str:
    rows = []
    for (level, num, title, cls), pg in zip(headings, h_pages):
        label = f"{num}&nbsp;&nbsp;{html.escape(title)}" if num else html.escape(title)
        if level == 3:
            continue
        rows.append(f'<tr class="l{level}"><td class="t">{label}</td><td class="pg">{pg}</td></tr>')
    toc = f'<h1 class="plain">Table of Contents</h1><table class="toc">{"".join(rows)}</table>'
    lof = "".join(f'<tr class="l2"><td class="t" style="padding-left:0">Figure {n}.&nbsp; {html.escape(c)}</td>'
                  f'<td class="pg">{p}</td></tr>' for (n, c), p in zip(fig_list, f_pages))
    lot = "".join(f'<tr class="l2"><td class="t" style="padding-left:0">Table {n}.&nbsp; {html.escape(c)}</td>'
                  f'<td class="pg">{p}</td></tr>' for (n, c), p in zip(tab_list, t_pages))
    return (toc + f'<h1 class="plain same">List of Figures</h1><table class="toc lst">{lof}</table>'
            + f'<h1 class="plain same">List of Tables</h1><table class="toc lst">{lot}</table>')


# ---------------------------------------------------------------------------
# 3. Build
# ---------------------------------------------------------------------------
def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    # the abstract goes into the front matter
    abstract_md, rest = re.split(r"^# Introduction$", text, maxsplit=1, flags=re.M)
    abstract_md = re.sub(r"<!--.*?-->", "", abstract_md, flags=re.S).replace("# Abstract {.unnumbered}", "")
    body_md, headings, fig_list, tab_list = preprocess("# Introduction" + rest)

    body_html = to_html(body_md)
    body_html = body_html.replace('<h1 class="chapter">', '<h1 class="chapter first">', 1)
    # tables of "mean ± std" values: keep each value on one line
    body_html = re.sub(r"<table>(?=(?:(?!</table>).)*±)", '<table class="pm">', body_html, flags=re.S)
    # references: own class for hanging layout
    body_html = re.sub(r'(<h1 class="plain">References</h1>\s*)(<ol>.*?</ol>)',
                       r'\1<div class="refs">\2</div>', body_html, flags=re.S)
    body_pdf = print_pdf(page(body_html), "body", footer=True)

    h_needles = [f"{num} {t}" if num and lvl > 1 else t for lvl, num, t, _ in headings]
    h_pages = find_pages(body_pdf, h_needles)
    f_pages = find_pages(body_pdf, [f"Figure {n}. {c[:30]}" for n, c in fig_list])
    t_pages = find_pages(body_pdf, [f"Table {n}. {c[:30]}" for n, c in tab_list])

    front = (title_page() + declaration()
             + '<h1 class="plain">Abstract</h1>' + to_html(abstract_md.strip())
             + contents(headings, h_pages, fig_list, f_pages, tab_list, t_pages))
    front_html = page(f'<div class="front">{front}</div>').replace(
        '<div class="front">\n<div class="cover">', '<div class="front"><div class="cover">')
    front_pdf = print_pdf(front_html, "front", footer=False)

    w = PdfWriter()
    for f in (front_pdf, body_pdf):
        for p in PdfReader(str(f)).pages:
            w.add_page(p)
    w.add_metadata({"/Title": f"{TITLE} - Project Report", "/Author": ", ".join(n for n, _ in TEAM)})
    with open(OUT, "wb") as fh:
        w.write(fh)
    n_front = len(PdfReader(str(front_pdf)).pages)
    n_body = len(PdfReader(str(body_pdf)).pages)
    print(f"{OUT.name}: {n_front} front-matter pages + {n_body} numbered pages")


if __name__ == "__main__":
    main()
