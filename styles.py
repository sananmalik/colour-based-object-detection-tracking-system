"""
styles.py
---------
All custom CSS for the Streamlit app, in one place.

Design rules
  - Dark theme (colours match .streamlit/config.toml).
  - One accent colour (#00D4FF), used sparingly: active navigation item,
    buttons, slider handles. Everything else is neutral grey / white.
  - Inter for text, JetBrains Mono for numbers.
  - Cards: translucent background, thin border, 16 px radius, small lift on hover.
  - 24 px rhythm between sections.
"""

ACCENT = "#00D4FF"
BG = "#0B0F19"
SURFACE = "#141A2A"
TEXT = "#E6EAF2"
MUTED = "#8B93A7"
BORDER = "rgba(255,255,255,0.08)"
CARD_BG = "rgba(255,255,255,0.04)"
FONT_URL = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
            "&family=JetBrains+Mono:wght@400;500;600&display=swap")

CSS = f"""
<style>
@import url('{FONT_URL}');

/* ---------- base ---------- */
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {{
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
}}
.stApp {{ background: {BG}; color: {TEXT}; }}
.block-container {{ padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1480px; }}
h1, h2, h3, h4 {{ font-family: 'Inter', sans-serif; letter-spacing: -0.01em; color: {TEXT}; }}
p, li {{ line-height: 1.6; }}
code {{ font-family: 'JetBrains Mono', monospace; }}

/* ---------- hide Streamlit chrome (keep the sidebar toggle) ---------- */
/* hide the menu and toolbar actions, but NOT the toolbar itself:
   the button that re-opens a collapsed sidebar lives inside it */
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stDecoration"],
[data-testid="stAppDeployButton"], .stDeployButton {{ display: none !important; }}
[data-testid="stExpandSidebarButton"] {{ color: {TEXT}; }}
header[data-testid="stHeader"] {{ background: transparent; height: 2.2rem; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
.sb-title {{ font-size: 1.02rem; font-weight: 700; color: {TEXT}; line-height: 1.3; margin: 0 0 2px 0; }}
.sb-sub {{ font-size: .78rem; color: {MUTED}; margin-bottom: 18px; }}
.sb-label {{ font-size: .70rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
             color: {MUTED}; margin: 18px 0 6px 2px; }}

/* navigation: radio rendered as plain text items */
.st-key-nav, .st-key-nav .stRadio {{ width: 100%; }}
.st-key-nav div[role="radiogroup"] {{ gap: 2px; width: 100%; }}
.st-key-nav div[role="radiogroup"] > div {{ width: 100%; margin: 0; }}
.st-key-nav label[data-testid="stRadioOption"] {{
  display: flex; width: 100%; margin: 0; padding: 9px 12px; border-radius: 8px;
  border-left: 3px solid transparent; cursor: pointer; transition: background .15s ease;
}}
.st-key-nav label[data-testid="stRadioOption"]:hover {{ background: rgba(255,255,255,0.05); }}
/* the radio circle is the first div inside the option's content wrapper */
.st-key-nav label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
.st-key-nav label[data-testid="stRadioOption"] p {{ font-size: .93rem; font-weight: 500; color: {MUTED}; margin: 0; }}
.st-key-nav label[data-testid="stRadioOption"]:has(input:checked) {{
  background: rgba(0,212,255,0.08); border-left-color: {ACCENT};
}}
.st-key-nav label[data-testid="stRadioOption"]:has(input:checked) p {{ color: {TEXT}; font-weight: 600; }}

/* expanders (parameter groups) */
[data-testid="stExpander"] details {{
  background: {CARD_BG}; border: 1px solid {BORDER} !important; border-radius: 12px;
}}
[data-testid="stExpander"] summary p {{ font-weight: 600; font-size: .9rem; }}

/* ---------- header ---------- */
.hero {{ padding: 6px 0 20px 0; border-bottom: 1px solid {BORDER}; margin-bottom: 24px; }}
.hero h1 {{ font-size: 1.85rem; font-weight: 700; margin: 0; padding: 0; line-height: 1.25; }}
.hero .subtitle {{ font-size: 1.0rem; color: #B7BED0; margin-top: 6px; }}
.hero .meta {{ font-size: .85rem; color: {MUTED}; margin-top: 8px; }}

/* slim context bar on every page except Home */
.ctx {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
        padding: 0 0 14px 0; margin-bottom: 18px; border-bottom: 1px solid {BORDER}; }}
.ctx-t {{ font-size: .86rem; font-weight: 600; color: #B7BED0; }}
.ctx-c {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.chip {{ font-size: .78rem; color: {TEXT}; background: {CARD_BG}; border: 1px solid {BORDER};
         border-radius: 999px; padding: 3px 11px; white-space: nowrap; }}
.chip .cl {{ color: {MUTED}; margin-right: 6px; }}
.sb-foot {{ font-size: .74rem; color: {MUTED}; line-height: 1.6; margin-top: 26px; padding-top: 12px;
            border-top: 1px solid {BORDER}; }}

.page-head {{ margin: 0 0 20px 0; }}
.page-head h2 {{ font-size: 1.45rem; font-weight: 700; margin: 0; padding: 0; }}
.page-head p {{ color: {MUTED}; margin: 4px 0 0 0; font-size: .95rem; }}

.section-head {{ margin: 28px 0 12px 0; }}
.section-head h3 {{ font-size: 1.08rem; font-weight: 600; margin: 0; padding: 0; }}
.section-head p {{ color: {MUTED}; margin: 3px 0 0 0; font-size: .88rem; }}

/* ---------- cards ---------- */
.card {{
  background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 16px; padding: 20px;
  box-shadow: 0 1px 2px rgba(0,0,0,.25), 0 8px 24px rgba(0,0,0,.18);
  transition: transform .18s ease, border-color .18s ease; margin-bottom: 16px;
}}
.card:hover {{ transform: translateY(-2px); border-color: rgba(255,255,255,0.14); }}
.card h4 {{ font-size: .95rem; font-weight: 600; margin: 0 0 6px 0; padding: 0; }}
.card p {{ color: #B7BED0; font-size: .9rem; margin: 0; }}

/* containers created with ui_components.card_container() look like cards too */
div[class*="st-key-card"] {{
  background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 16px; padding: 16px 18px 10px 18px;
  box-shadow: 0 1px 2px rgba(0,0,0,.25), 0 8px 24px rgba(0,0,0,.18);
}}

/* image card */
.img-card {{ padding: 10px; }}
.img-card img {{ width: 100% !important; height: auto; object-fit: contain !important;
                border-radius: 10px; display: block; }}
.img-card .cap {{ display: flex; justify-content: space-between; gap: 8px; align-items: baseline;
                  padding: 10px 4px 2px 4px; }}
.img-card .cap .t {{ font-size: .85rem; font-weight: 600; color: {TEXT}; }}
.img-card .cap .s {{ font-size: .78rem; color: {MUTED}; text-align: right; }}
.img-card .desc {{ font-size: .8rem; color: {MUTED}; padding: 4px 4px 2px 4px; line-height: 1.45; }}

/* metric card */
.metric {{ padding: 16px 18px; min-height: 104px; }}
.metric .label {{ font-size: .74rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
                  color: {MUTED}; }}
.metric .value {{ font-family: 'JetBrains Mono', monospace; font-size: 1.75rem; font-weight: 600;
                  color: {TEXT}; margin-top: 6px; line-height: 1.15; }}
.metric .value .unit {{ font-size: .95rem; color: {MUTED}; margin-left: 4px; font-weight: 500; }}
.metric .sub {{ font-size: .78rem; color: {MUTED}; margin-top: 6px; }}

/* key-value list inside a card */
.kv {{ display: grid; grid-template-columns: 1fr auto; row-gap: 8px; column-gap: 16px; font-size: .9rem; }}
.kv .k {{ color: #B7BED0; display: flex; align-items: center; gap: 8px; }}
.kv .v {{ font-family: 'JetBrains Mono', monospace; color: {TEXT}; text-align: right; }}
.swatch {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px;
           border: 1px solid rgba(255,255,255,0.25); vertical-align: middle; }}

/* tables */
.tbl-wrap {{ overflow-x: auto; }}
.tbl-wrap.scroll {{ overflow-y: auto; max-height: 420px; }}
.chart-title {{ font-weight: 600; font-size: .95rem; color: {TEXT}; margin: 2px 0 2px 0; }}
table.tbl {{ width: 100%; border-collapse: collapse; font-size: .84rem; }}
table.tbl th {{ text-align: left; font-weight: 600; color: {MUTED}; font-size: .72rem; letter-spacing: .06em;
                text-transform: uppercase; padding: 8px 8px; border-bottom: 1px solid {BORDER}; white-space: nowrap; }}
table.tbl td {{ padding: 8px 8px; border-bottom: 1px solid rgba(255,255,255,0.05); color: {TEXT}; }}
table.tbl td.num {{ font-family: 'JetBrains Mono', monospace; text-align: right; }}
table.tbl th.num {{ text-align: right; }}
table.tbl .pal {{ white-space: nowrap; display: inline-block; }}
table.tbl .mono {{ font-family: 'JetBrains Mono', monospace; font-size: .8rem; white-space: nowrap; }}
table.tbl tr:last-child td {{ border-bottom: none; }}
table.tbl.nowrap td {{ white-space: nowrap; }}
.best {{ color: {ACCENT}; font-weight: 700; }}

/* stage timing bar */
.stagebar {{ display: flex; height: 14px; border-radius: 7px; overflow: hidden; margin: 8px 0 14px 0;
             background: rgba(255,255,255,0.06); }}
.stagebar .seg {{ height: 100%; min-width: 2px; }}
.stagebar .seg + .seg {{ border-left: 2px solid {BG}; }}
.kv.kv3 {{ grid-template-columns: 1fr auto 3.2em; font-size: .84rem; row-gap: 6px; }}
.kv .pct {{ color: {MUTED}; }}
table.tbl tr:hover td {{ background: rgba(255,255,255,0.025); }}

/* pipeline diagram */
.pipeline {{ display: flex; align-items: stretch; gap: 0; flex-wrap: wrap; row-gap: 14px; }}
.pipe-step {{ flex: 1 1 130px; background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 12px;
              padding: 14px 12px; min-width: 120px; }}
.pipe-step .n {{ font-family: 'JetBrains Mono', monospace; font-size: .72rem; color: {ACCENT}; }}
.pipe-step .t {{ font-weight: 600; font-size: .92rem; margin-top: 4px; }}
.pipe-step .d {{ color: {MUTED}; font-size: .78rem; margin-top: 4px; line-height: 1.4; }}
.pipe-arrow {{ flex: 0 0 26px; display: flex; align-items: center; justify-content: center;
               color: {MUTED}; font-size: 1.1rem; }}

/* notes */
.note {{ border-left: 3px solid rgba(255,255,255,0.18); padding: 8px 14px; color: #B7BED0;
         font-size: .88rem; margin: 4px 0 12px 0; background: rgba(255,255,255,0.02); border-radius: 0 8px 8px 0; }}

/* live status */
.live {{ display: inline-flex; align-items: center; gap: 6px; font-size: .75rem; font-weight: 700;
         letter-spacing: .08em; color: #22C55E; border: 1px solid rgba(34,197,94,.45);
         background: rgba(34,197,94,.10); padding: 3px 10px; border-radius: 999px; }}
.live .dot {{ width: 7px; height: 7px; border-radius: 50%; background: #22C55E; }}

/* ---------- widgets ---------- */
.stButton > button, .stDownloadButton > button {{
  background: {ACCENT}; color: #04121A; border: none; border-radius: 10px;
  font-weight: 700; padding: .55rem 1.1rem; transition: filter .15s ease, transform .15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{ filter: brightness(1.08); color: #04121A;
  transform: translateY(-1px); }}
.stButton > button:focus, .stDownloadButton > button:focus {{ color: #04121A; box-shadow: none; }}
.stButton > button p, .stDownloadButton > button p {{ font-weight: 700; }}

[data-testid="stPlotlyChart"] {{ background: transparent; }}

/* tabs: plain text labels, accent underline on the active tab */
.stTabs [data-baseweb="tab-list"] {{ gap: 22px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding: 8px 2px; background: transparent; }}
.stTabs [data-baseweb="tab"] p {{ font-size: .92rem; font-weight: 500; color: {MUTED}; }}
.stTabs [aria-selected="true"] p {{ color: {TEXT}; font-weight: 600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {ACCENT}; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 18px; }}

/* segmented control (view switcher) */
[data-testid="stButtonGroup"] button {{ border-radius: 8px; }}
[data-testid="stFileUploaderDropzone"] {{ background: rgba(255,255,255,0.03); border-radius: 10px; }}

/* ---------- responsive (1366x768 laptops / projectors) ---------- */
@media (max-width: 1440px) {{
  .hero h1 {{ font-size: 1.55rem; }}
  .metric .value {{ font-size: 1.45rem; }}
  .block-container {{ padding-left: 2rem; padding-right: 2rem; }}
}}
</style>
"""
