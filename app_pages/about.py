"""
About page: team, course, technologies and the list of algorithms.
"""

from __future__ import annotations

import streamlit as st

import ui_components as ui
from app_common import ALGORITHMS
from config import CLASS_NAME, COURSE, INSTRUCTOR, TEAM


def render(inp: dict) -> None:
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
