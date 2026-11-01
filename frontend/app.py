"""DepthRoom dashboard for depth estimation and object detection."""

import base64
import io
import os
import time
from typing import Any

import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
ANALYZE_URL = f"{BACKEND_URL}/api/analyze"

GRID_HEIGHT, GRID_WIDTH = 120, 160
OUTPUT_WIDTH, OUTPUT_HEIGHT = 960, 720
COLOR_PALETTE = ["#5b4bdb", "#008f88", "#395b8a", "#8b6fbd", "#287a78", "#7567c8"]
DEPTH_COLORS = ["#202044", "#5b4bdb", "#008f88", "#5b8c85", "#a9c8c0"]

DEMO_DETECTIONS = [
    {"label": "sofa", "confidence": 0.93, "box": [0.08, 0.52, 0.42, 0.90]},
    {"label": "table", "confidence": 0.88, "box": [0.46, 0.60, 0.66, 0.82]},
    {"label": "lamp", "confidence": 0.81, "box": [0.74, 0.22, 0.84, 0.60]},
    {"label": "tv", "confidence": 0.76, "box": [0.10, 0.20, 0.36, 0.44]},
    {"label": "plant", "confidence": 0.58, "box": [0.88, 0.45, 0.97, 0.90]},
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Sora:wght@500;600;700&display=swap');

:root {
    --navy: #202044;
    --muted: #667085;
    --teal: #008f88;
    --purple: #5b4bdb;
    --surface: #ffffff;
    --background: #fafaff;
}

.stApp {
    background: #f7f8fc;
    color: var(--navy);
    font-family: "Manrope", sans-serif;
}

.block-container {
    max-width: 1240px;
    padding: 1.5rem 1.5rem 3rem;
}

h1, h2, h3, p, label { font-family: "Manrope", sans-serif; }
h1, h2, h3 { color: var(--navy); font-family: "Sora", sans-serif; }

[data-testid="stHeader"], #MainMenu, footer { visibility: hidden; }
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p { color: var(--navy); }

.brand {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 1.5rem;
}

.brand-mark {
    width: 48px;
    height: 48px;
    display: grid;
    place-items: center;
    border-radius: 15px;
    color: var(--purple);
    background: white;
    box-shadow: 0 12px 30px rgba(108, 92, 231, .18);
    font-size: 24px;
}

.brand-title {
    margin: 0;
    color: var(--navy);
    font-family: "Sora", sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -.04em;
}
.brand-subtitle { margin: 0; color: var(--navy); font-size: .85rem; }

.pipeline {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 5px;
}

.pipeline-step {
    padding: 7px 13px;
    border: 1px solid #e8e7f2;
    border-radius: 999px;
    color: var(--navy);
    font-size: .78rem;
    white-space: nowrap;
}

.pipeline-step.active {
    border-color: #7edbd5;
    color: var(--teal);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border: 0 !important;
    border-radius: 24px !important;
    background: var(--surface);
    box-shadow: 0 16px 38px rgba(32, 32, 68, .08);
}
[data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 1.15rem 1.25rem 1rem;
}

.panel-header {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: .75rem;
}

.panel-title { color: var(--navy); font-weight: 700; }
.panel-meta { color: var(--teal); font-size: .8rem; font-weight: 700; }
.panel-caption { color: var(--muted); font-size: .8rem; }
.control-label { color: var(--muted); font-size: .78rem; font-weight: 600; }

.metric-card {
    padding: 1rem 1.15rem;
    border-radius: 20px;
    background: var(--surface);
    box-shadow: 0 12px 30px rgba(32, 32, 68, .07);
}

.metric-label { color: var(--navy); font-size: .82rem; }
.metric-value { color: var(--navy); font-family: "Sora", sans-serif; font-size: 1.7rem; font-weight: 700; }
.metric-unit { font-size: .9rem; font-weight: 500; }

.segment-card {
    padding: 1rem 1.2rem;
    border-radius: 22px;
    background: white;
    box-shadow: 0 12px 30px rgba(32, 32, 68, .07);
}

.segment-title { color: var(--navy); font-weight: 700; }
.segment-list { margin-top: .75rem; color: var(--muted); font-size: .85rem; }

div[data-testid="stFileUploaderDropzone"] {
    min-height: 40px;
    border: 1px solid #f1dfe9;
    border-radius: 999px;
    background: #ffffff;
}

div[data-testid="stFileUploaderDropzone"] > div { padding: .2rem .8rem; }
div[data-testid="stFileUploaderDropzone"] small { display: none; }
div[data-testid="stFileUploaderDropzone"] button {
    padding: .25rem .7rem;
    border: 0;
    border-radius: 999px;
    color: var(--navy);
    background: #f1efff;
}
div[data-testid="stFileUploaderDropzone"] span { color: var(--muted); }

div[data-testid="stButton"] > button {
    border: 0;
    border-radius: 999px;
    font-weight: 700;
    color: var(--navy);
    background: white;
    box-shadow: 0 10px 24px rgba(32, 32, 68, .08);
}

div[data-testid="stButton"] > button:hover { border-color: #d9d5ff; color: var(--purple); }
div[data-testid="stSlider"] label { color: var(--navy); }
div[data-testid="stSlider"] [role="slider"] {
    background: var(--purple);
    border-color: var(--purple);
}
div[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child {
    background: #e7e8f0;
}
div[data-testid="stSlider"] [data-baseweb="slider"] > div:nth-child(2) {
    background: var(--purple);
}
[data-baseweb="select"] > div {
    border-color: #e5e7ef;
    border-radius: 10px;
    color: var(--navy);
    background: white;
}
[data-baseweb="select"] input { color: var(--navy); }
</style>
"""


def demo_depth() -> np.ndarray:
    """Create a small deterministic depth map for the offline preview state."""
    vertical, horizontal = np.mgrid[0:GRID_HEIGHT, 0:GRID_WIDTH]
    vertical = vertical / (GRID_HEIGHT - 1)
    horizontal = horizontal / (GRID_WIDTH - 1)
    depth = 0.25 + 0.55 * (1 - vertical) + 0.02 * np.sin(horizontal * 2 * np.pi)

    for detection in DEMO_DETECTIONS:
        x0, y0, x1, y1 = detection["box"]
        mask = (horizontal > x0) & (horizontal < x1) & (vertical > y0) & (vertical < y1)
        depth[mask] -= 0.14
    return np.clip(depth, 0, 1)


def default_result() -> dict[str, Any]:
    """Return the preview data shown before a panorama is uploaded."""
    return {
        "depth": demo_depth(),
        "detections": DEMO_DETECTIONS,
        "segments": ["Left wall", "Floor", "Sofa area", "Table area", "TV wall", "Window"],
        "source": "demo",
        "error": None,
    }



def run_analysis(uploaded_file: Any) -> dict[str, Any]:
    """Send an image to YOLO and keep the existing dashboard data shape."""
    try:
        response = requests.post(
            ANALYZE_URL,
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "image/jpeg",
                )
            },
            timeout=180,
        )
        response.raise_for_status()
        payload = response.json()
        return {
            "depth": demo_depth(),
            "detections": payload["detections"],
            "segments": ["Uploaded image"],
            "annotated_image": payload["annotated_image"],
            "source": "backend",
            "error": None,
        }
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        return {
            **default_result(),
            "error": str(exc),
        }


def render_detection_text(detections: list[dict[str, Any]]) -> None:
    """Show the object labels returned by YOLO beside the annotated image."""
    if not detections:
        st.caption("No objects detected.")
        return
    labels = " · ".join(
        f"{detection['label'].title()} ({detection['confidence'] * 100:.1f}%)"
        for detection in detections
    )
    st.markdown(f'<div class="panel-caption">{labels}</div>', unsafe_allow_html=True)


def run_with_progress(uploaded_file: Any) -> dict[str, Any]:
    """Show general client-side processing stages while YOLO is running."""
    with st.status("AI is analyzing the image...", expanded=True) as progress:
        progress.write("Preparing the uploaded image")
        time.sleep(0.15)
        progress.write("Scanning visual patterns")
        time.sleep(0.15)
        progress.write("Checking likely objects and locations")
        result = run_analysis(uploaded_file)
        if result["error"]:
            progress.update(
                label="Image analysis could not be completed",
                state="error",
                expanded=False,
            )
        else:
            progress.update(
                label="Object detection complete",
                state="complete",
                expanded=False,
            )
    return result


def colorize(depth: np.ndarray) -> np.ndarray:
    """Convert normalized depth values into the dashboard's warm color ramp."""
    ramp = np.array(
        [[int(color[index:index + 2], 16) for index in (1, 3, 5)] for color in DEPTH_COLORS],
        dtype=float,
    )
    positions = np.linspace(0, 1, len(ramp))
    channels = [np.interp(depth, positions, ramp[:, channel]) for channel in range(3)]
    return np.stack(channels, axis=-1).astype(np.uint8)


def render_depth_image(
    depth: np.ndarray,
    detections: list[dict[str, Any]],
    confidence: float,
    view_mode: str,
    original: Image.Image | None,
) -> Image.Image:
    """Render the colorized depth map and draw confidence-filtered detections."""
    image = Image.fromarray(colorize(1 - depth)).resize(
        (OUTPUT_WIDTH, OUTPUT_HEIGHT),
        Image.Resampling.BILINEAR,
    )
    if view_mode == "Overlay" and original is not None:
        image = Image.blend(
            original.convert("RGB").resize((OUTPUT_WIDTH, OUTPUT_HEIGHT)),
            image,
            0.45,
        )

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    visible = filter_detections(detections, confidence)
    for index, detection in enumerate(visible):
        x0, y0, x1, y1 = detection["box"]
        box = [x0 * OUTPUT_WIDTH, y0 * OUTPUT_HEIGHT, x1 * OUTPUT_WIDTH, y1 * OUTPUT_HEIGHT]
        color = COLOR_PALETTE[index % len(COLOR_PALETTE)]
        draw.rectangle(box, outline=color, width=4)
        label = f"{detection['label']} {detection['confidence'] * 100:.0f}%"
        text_y = max(box[1] - 22, 0)
        text_width = draw.textlength(label, font=font)
        draw.rectangle([box[0], text_y, box[0] + text_width + 12, text_y + 20], fill=color)
        draw.text((box[0] + 6, text_y + 4), label, fill="white", font=font)
    return image


def filter_detections(
    detections: list[dict[str, Any]], confidence: float
) -> list[dict[str, Any]]:
    """Keep only detections that meet the confidence threshold."""
    return [detection for detection in detections if detection["confidence"] >= confidence]


def create_point_cloud(
    depth: np.ndarray,
    detections: list[dict[str, Any]],
    confidence: float,
    color_by: str,
    point_size: int,
) -> go.Figure:
    """Build the interactive 3D point cloud and label visible detections."""
    height, width = depth.shape
    horizontal, vertical = np.meshgrid(
        np.linspace(0, 1, width),
        np.linspace(0, 1, height),
    )
    x = (horizontal - 0.5) * 3.4
    y = (0.5 - vertical) * 2.6
    z = -depth * 2.6
    point_color = depth if color_by == "Depth" else vertical

    figure = go.Figure(
        go.Scatter3d(
            x=x.ravel(),
            y=y.ravel(),
            z=z.ravel(),
            mode="markers",
            marker={
                "size": point_size,
                "color": point_color.ravel(),
                "colorscale": [[0, "#e76f51"], [0.5, "#00a69a"], [1, "#6c5ce7"]],
                "opacity": 0.9,
            },
            hoverinfo="skip",
            name="Depth points",
        )
    )

    for index, detection in enumerate(filter_detections(detections, confidence)):
        x0, y0, x1, y1 = detection["box"]
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        row = min(int(center_y * (height - 1)), height - 1)
        column = min(int(center_x * (width - 1)), width - 1)
        figure.add_trace(
            go.Scatter3d(
                x=[(center_x - 0.5) * 3.4],
                y=[(0.5 - center_y) * 2.6],
                z=[-depth[row, column] * 2.6],
                mode="markers+text",
                text=[detection["label"]],
                textposition="top center",
                marker={"size": 10, "color": COLOR_PALETTE[index % len(COLOR_PALETTE)]},
                name=detection["label"],
            )
        )

    hidden_axis = {"visible": False}
    figure.update_layout(
        height=475,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        scene={
            "xaxis": hidden_axis,
            "yaxis": hidden_axis,
            "zaxis": hidden_axis,
            "bgcolor": "rgba(0,0,0,0)",
            "aspectmode": "manual",
            "aspectratio": {"x": 1.3, "y": 1, "z": 0.9},
        },
    )
    return figure


def metric_card(label: str, value: str, unit: str = "") -> None:
    """Render one of the compact summary cards beneath the main panels."""
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value} <span class="metric-unit">{unit}</span></div></div>',
        unsafe_allow_html=True,
    )


def reset_dashboard() -> None:
    """Clear the current upload and restore the initial preview state."""
    st.session_state.result = default_result()
    st.session_state.original = None


st.set_page_config(page_title="DepthRoom", page_icon="◎", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

if "result" not in st.session_state:
    st.session_state.result = default_result()
    st.session_state.original = None

header, actions = st.columns([1.8, 1], vertical_alignment="center")
with header:
    st.markdown(
        '<div class="brand"><div class="brand-mark">◎</div><div>'
        '<div class="brand-title">DepthRoom</div>'
        '<div class="brand-subtitle">Panorama → depth → objects → 3D</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="pipeline"><span class="pipeline-step active">1 Upload</span>'
        '<span class="pipeline-step active">2 Split</span>'
        '<span class="pipeline-step">3 ZoeDepth</span>'
        '<span class="pipeline-step">4 YOLO</span>'
        '<span class="pipeline-step">5 Point cloud</span></div>',
        unsafe_allow_html=True,
    )

with actions:
    upload_column, reset_column = st.columns([2, 1])
    with upload_column:
        upload = st.file_uploader(
            "Upload panorama",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
    with reset_column:
        if st.button("Reset", use_container_width=True):
            reset_dashboard()
            st.rerun()

if upload is not None and st.session_state.get("uploaded_name") != upload.name:
    st.session_state.result = run_with_progress(upload)
    st.session_state.original = Image.open(io.BytesIO(upload.getvalue()))
    st.session_state.uploaded_name = upload.name

result = st.session_state.result
depth = result["depth"]
detections = result["detections"]

if result["error"]:
    st.warning(f"Backend unavailable; showing preview data. {result['error']}")
elif result["source"] == "backend":
    st.success("Analysis received from the FastAPI backend.")

left_panel, right_panel = st.columns(2, gap="large")
with left_panel:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-header"><span class="panel-title">'
            'Depth map · YOLO detection</span><span class="panel-meta">Upload · Detect</span></div>',
            unsafe_allow_html=True,
        )
        confidence = st.slider("Confidence threshold", 0.0, 1.0, 0.6, 0.01)
        view_mode = st.selectbox("Depth view", ["Depth", "Overlay"], label_visibility="collapsed")
        visible_detections = filter_detections(detections, confidence)
        if result.get("annotated_image"):
            st.image(
                base64.b64decode(result["annotated_image"]),
                use_container_width=True,
            )
            render_detection_text(visible_detections)
        else:
            st.image(
                render_depth_image(
                    depth,
                    detections,
                    confidence,
                    view_mode,
                    st.session_state.original,
                ),
                use_container_width=True,
            )
        st.markdown(
            f'<div class="panel-caption">Objects {len(visible_detections)}'
            f' &nbsp;&nbsp; Image workflow'
            f' &nbsp;&nbsp; {result["segments"][0] if result["segments"] else "Not available"}</div>',
            unsafe_allow_html=True,
        )

with right_panel:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-header"><span class="panel-title">'
            'Interactive 3D point cloud</span><span class="panel-meta">Drag · Scroll</span></div>',
            unsafe_allow_html=True,
        )
        color_by = st.selectbox("Point cloud color", ["Depth", "Height"], label_visibility="collapsed")
        point_size = st.slider("Point size", 1, 10, 4)
        st.plotly_chart(
            create_point_cloud(depth, DEMO_DETECTIONS, confidence, color_by, point_size),
            use_container_width=True,
            config={"displaylogo": False, "displayModeBar": False},
        )
        st.markdown(
            f'<div class="panel-caption">Points {depth.size:,}'
            f' &nbsp;&nbsp; Color {color_by}</div>',
            unsafe_allow_html=True,
        )

average_confidence = (
    np.mean([detection["confidence"] for detection in visible_detections]) * 100
    if visible_detections
    else 0
)
st.write("")
metric_columns = st.columns(4, gap="medium")
with metric_columns[0]:
    metric_card("Room segments", str(len(result["segments"])), "parts")
with metric_columns[1]:
    metric_card("Detected objects", str(len(visible_detections)), "classes")
with metric_columns[2]:
    metric_card("Average confidence", f"{average_confidence:.0f}", "%")
with metric_columns[3]:
    metric_card("Point cloud", f"{depth.size / 1000:.1f}", "k pts")

st.write("")
st.markdown(
    '<div class="segment-card"><span class="segment-title">Panorama segments</span>'
    '<span style="float:right;color:#008f88;font-size:.8rem;font-weight:700;">Click to inspect</span>',
    unsafe_allow_html=True,
)
segment_text = " · ".join(result["segments"]) if result["segments"] else "No segments returned by the backend."
st.markdown(f'<div class="segment-list">{segment_text}</div></div>', unsafe_allow_html=True)
st.caption("DepthRoom · connect your ZoeDepth and YOLO endpoints to replace the preview data")
