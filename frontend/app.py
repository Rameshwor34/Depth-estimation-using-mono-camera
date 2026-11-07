"""DepthRoom dashboard for depth estimation and object detection."""

import base64
import io
import os
from typing import Any

import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
PANORAMA_ANALYZE_URL = f"{BACKEND_URL}/api/panorama/analyze"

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
        "projected_faces": [],
        "projection_error": None,
    }


def run_panorama_analysis(uploaded_file: Any, room_height_m: float) -> dict[str, Any]:
    """Request six projected views with real YOLO and metric-depth outputs."""
    try:
        response = requests.post(
            PANORAMA_ANALYZE_URL,
            data={"room_height_m": room_height_m},
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "image/jpeg",
                )
            },
            timeout=900,
        )
        response.raise_for_status()
        payload = response.json()
        faces = payload["faces"]
        if len(faces) != 6:
            raise ValueError("The backend did not analyze all six panorama views.")
        first_face = faces[0]
        return {
            **default_result(),
            "detections": first_face["detections"],
            "annotated_image": first_face["annotated_image_base64"],
            "projected_faces": faces,
            "point_cloud_preview": payload["point_cloud_preview"],
            "point_cloud_filename": payload["point_cloud_filename"],
            "point_cloud_url": payload["point_cloud_url"],
            "point_cloud_points": payload["point_cloud_points"],
            "surface_mesh_preview": payload["surface_mesh_preview"],
            "surface_mesh_filename": payload["surface_mesh_filename"],
            "surface_mesh_url": payload["surface_mesh_url"],
            "surface_mesh_vertices": payload["surface_mesh_vertices"],
            "surface_mesh_triangles": payload["surface_mesh_triangles"],
            "room_layout_diagnostics": payload["room_layout_diagnostics"],
            "segments": [],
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


def run_with_progress(uploaded_file: Any, room_height_m: float) -> dict[str, Any]:
    """Show client-side stages while the six views are processed by both models."""
    with st.status("AI is analyzing the panorama...", expanded=True) as progress:
        progress.write("Preparing the uploaded image")
        progress.write("Projecting the panorama into six views")
        progress.write("Running YOLO detections and metric depth on each view")
        result = run_panorama_analysis(uploaded_file, room_height_m)
        if result["error"]:
            progress.update(
                label="Image analysis could not be completed",
                state="error",
                expanded=False,
            )
        else:
            progress.update(
                label="Six-view panorama analysis complete",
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
            "camera": {
                # Reconstruction coordinates use +Y as world up.
                "up": {"x": 0, "y": 1, "z": 0},
                "eye": {"x": 1.6, "y": 1.1, "z": 1.6},
            },
            "aspectmode": "manual",
            "aspectratio": {"x": 1.3, "y": 1, "z": 0.9},
        },
    )
    return figure


def create_reconstructed_point_cloud(
    preview: dict[str, Any],
    color_by: str,
    point_size: int,
) -> go.Figure:
    """Display the sampled XYZ points produced from the six metric depth maps."""
    if color_by == "RGB":
        marker_color: Any = preview["colors"]
        marker_options = {"size": point_size, "color": marker_color, "opacity": 0.9}
    else:
        marker_color = preview["depth"] if color_by == "Depth" else preview["y"]
        marker_options = {
            "size": point_size,
            "color": marker_color,
            "colorscale": [[0, "#263e8a"], [0.5, "#22a6a1"], [1, "#f4d35e"]],
            "showscale": True,
            "colorbar": {"title": color_by},
            "opacity": 0.9,
        }

    figure = go.Figure(
        go.Scatter3d(
            x=preview["x"],
            y=preview["y"],
            z=preview["z"],
            mode="markers",
            marker=marker_options,
            hoverinfo="skip",
            name="Reconstructed room points",
        )
    )
    figure.update_layout(
        height=475,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        scene={
            "xaxis": {"title": "X (m)", "backgroundcolor": "rgba(0,0,0,0)"},
            "yaxis": {"title": "Y (m)", "backgroundcolor": "rgba(0,0,0,0)"},
            "zaxis": {"title": "Z (m)", "backgroundcolor": "rgba(0,0,0,0)"},
            # The point-cloud basis uses +Y as world up; Plotly otherwise uses +Z.
            "camera": {
                "up": {"x": 0, "y": 1, "z": 0},
                "eye": {"x": 1.6, "y": 1.1, "z": 1.6},
            },
            "aspectmode": "data",
        },
    )
    return figure


def create_surface_mesh(preview: dict[str, Any], color_by: str) -> go.Figure:
    """Render an indexed sample of the depth-derived room surface."""
    options: dict[str, Any] = {
        "x": preview["x"],
        "y": preview["y"],
        "z": preview["z"],
        "i": preview["i"],
        "j": preview["j"],
        "k": preview["k"],
        "flatshading": False,
        "opacity": 1.0,
        "hoverinfo": "skip",
        "name": "Reconstructed room surface",
    }
    if color_by == "RGB":
        options["vertexcolor"] = preview["colors"]
    else:
        scalar = (
            np.sqrt(
                np.square(preview["x"])
                + np.square(preview["y"])
                + np.square(preview["z"])
            )
            if color_by == "Depth"
            else preview["y"]
        )
        options["intensity"] = scalar
        options["intensitymode"] = "vertex"
        options["colorscale"] = [
            [0, "#263e8a"],
            [0.5, "#22a6a1"],
            [1, "#f4d35e"],
        ]
        options["showscale"] = True
        options["colorbar"] = {"title": color_by}

    figure = go.Figure(go.Mesh3d(**options))
    figure.update_layout(
        height=475,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        scene={
            "xaxis": {"title": "X (m)"},
            "yaxis": {"title": "Y (m)"},
            "zaxis": {"title": "Z (m)"},
            "camera": {
                "up": {"x": 0, "y": 1, "z": 0},
                "eye": {"x": 1.6, "y": 1.1, "z": 1.6},
            },
            "aspectmode": "data",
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
    st.session_state.uploaded_name = None
    st.session_state.uploaded_room_height_m = None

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
        '<span class="pipeline-step">3 Depth Anything V2</span>'
        '<span class="pipeline-step">4 YOLO</span>'
        '<span class="pipeline-step">5 Surface mesh</span></div>',
        unsafe_allow_html=True,
    )
    room_height_m = st.slider(
        "Room height prior (m)",
        min_value=2.0,
        max_value=5.0,
        value=2.6,
        step=0.1,
        help="Used to constrain floor and ceiling geometry. Changing it reruns the panorama analysis.",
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
        if st.button("Reset", width="stretch"):
            reset_dashboard()
            st.rerun()

if upload is not None and (
    st.session_state.get("uploaded_name") != upload.name
    or st.session_state.get("uploaded_room_height_m") != room_height_m
):
    st.session_state.result = run_with_progress(upload, room_height_m)
    st.session_state.original = Image.open(io.BytesIO(upload.getvalue()))
    st.session_state.uploaded_name = upload.name
    st.session_state.uploaded_room_height_m = room_height_m

result = st.session_state.result
depth = result["depth"]
detections = result["detections"]

if result["error"]:
    st.warning(f"Object analysis unavailable; showing depth preview data. {result['error']}")
elif result["source"] == "backend":
    st.success("Analysis received from the FastAPI backend.")
    layout = result.get("room_layout_diagnostics", {})
    capped = sum(layout.get("far_depth_pixels_capped", {}).values())
    capped_faces = [
        f"{face}: {count:,}"
        for face, count in layout.get("far_depth_pixels_capped", {}).items()
        if count
    ]
    room_height_text = (
        f"Room height prior {layout['room_height_prior_m']:.1f} m "
        f"(seam-aligned model estimate {layout.get('raw_up_down_height_m', 0):.2f} m, "
        f"global scale {layout.get('global_room_scale', 1.0):.2f}); "
        if layout.get("room_height_prior_m") is not None
        else ""
    )
    capped_face_text = f" ({', '.join(capped_faces)})" if capped_faces else ""
    st.caption(
        f"{room_height_text}far-depth correction limited {capped:,} samples"
        f"{capped_face_text}. Floor/ceiling ray snapping is disabled to preserve scene geometry."
    )
    face_diagnostics = layout.get("face_diagnostics", {})
    if face_diagnostics.get("directory"):
        st.caption(f"Per-face diagnostic files saved locally: `{face_diagnostics['directory']}`")
    wall_fit = layout.get("wall_plane_diagnostics", {})
    with st.expander("Wall-plane fit diagnostics", expanded=False):
        st.caption(
            f"{wall_fit.get('status', 'not available')}; "
            f"{wall_fit.get('sampled_points', 0):,} room-interior samples; "
            f"{wall_fit.get('detection_samples_excluded', 0):,} samples inside detected-object boxes excluded."
        )
        candidates = wall_fit.get("candidate_walls", [])
        if candidates:
            st.dataframe(
                [
                    {
                        "Candidate": index + 1,
                        "Normal (X,Y,Z)": candidate["normal_xyz"],
                        "Offset (m)": candidate["offset_m"],
                        "Inliers": candidate["inliers"],
                        "Support": f"{candidate['support_fraction']:.1%}",
                        "Median residual (m)": candidate["median_residual_m"],
                    }
                    for index, candidate in enumerate(candidates)
                ],
                hide_index=True,
                width="stretch",
            )
left_panel, right_panel = st.columns(2, gap="large")
with left_panel:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-header"><span class="panel-title">'
            'Panorama image view</span><span class="panel-meta">Source · Projection · Depth</span></div>',
            unsafe_allow_html=True,
        )
        confidence = st.slider("Confidence threshold", 0.0, 1.0, 0.6, 0.01)
        front_face = next(
            (
                face
                for face in result.get("projected_faces", [])
                if face.get("direction") == "front"
            ),
            None,
        )
        image_view_options = (
            ["Source panorama", "Front detections", "Front depth"]
            if front_face
            else ["Depth", "Overlay"]
        )
        image_view = st.selectbox(
            "Image view",
            image_view_options,
            label_visibility="collapsed",
        )
        visible_detections = filter_detections(detections, confidence)
        if image_view == "Source panorama" and st.session_state.original is not None:
            st.image(st.session_state.original, width="stretch")
            st.caption(
                "Uploaded 360° equirectangular panorama. The square front view is one "
                "of the six perspective projections used for analysis."
            )
        elif image_view == "Front depth" and front_face:
            st.image(
                base64.b64decode(front_face["depth_image_base64"]),
                caption=(
                    f"Front perspective depth · {front_face['min_depth_m']:.2f}–"
                    f"{front_face['max_depth_m']:.2f} m"
                ),
                width="stretch",
            )
        elif result.get("annotated_image") and image_view in ("Front detections", "Depth"):
            st.image(
                base64.b64decode(result["annotated_image"]),
                caption="Front-facing 90° perspective projection with object detections.",
                width="stretch",
            )
            if image_view == "Front detections":
                render_detection_text(visible_detections)
        else:
            st.image(
                render_depth_image(
                    depth,
                    detections,
                    confidence,
                    image_view,
                    st.session_state.original,
                ),
                width="stretch",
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
            'Reconstructed room surface</span><span class="panel-meta">Drag · Scroll</span></div>',
            unsafe_allow_html=True,
        )
        mesh_preview = result.get("surface_mesh_preview")
        representation = st.selectbox(
            "3D representation",
            ["Surface", "Points"] if mesh_preview else ["Points"],
            label_visibility="collapsed",
        )
        color_by = st.selectbox("Surface color", ["RGB", "Depth", "Height"], label_visibility="collapsed")
        point_size = st.slider("Point size", 1, 10, 2)
        point_cloud_preview = result.get("point_cloud_preview")
        if representation == "Surface" and mesh_preview:
            reconstruction_figure = create_surface_mesh(mesh_preview, color_by)
        elif point_cloud_preview:
            reconstruction_figure = create_reconstructed_point_cloud(
                point_cloud_preview,
                color_by,
                point_size,
            )
        else:
            reconstruction_figure = create_point_cloud(
                depth,
                DEMO_DETECTIONS,
                confidence,
                color_by,
                point_size,
            )
        st.plotly_chart(
            reconstruction_figure,
            width="stretch",
            config={"displaylogo": False, "displayModeBar": False},
        )
        point_count = result.get("point_cloud_points", depth.size)
        st.markdown(
            f'<div class="panel-caption">{point_count:,} points'
            f' &nbsp;&nbsp; Color {color_by}</div>',
            unsafe_allow_html=True,
        )
        if result.get("point_cloud_url"):
            st.link_button(
                "Download colored point cloud (.PLY)",
                f"{BACKEND_URL}{result['point_cloud_url']}",
                width="stretch",
            )
        if result.get("surface_mesh_url"):
            st.link_button(
                "Download surface mesh (.PLY)",
                f"{BACKEND_URL}{result['surface_mesh_url']}",
                width="stretch",
            )

average_confidence = (
    np.mean([detection["confidence"] for detection in visible_detections]) * 100
    if visible_detections
    else 0
)
st.write("")
metric_columns = st.columns(4, gap="medium")
with metric_columns[0]:
    metric_card(
        "Surface triangles",
        f"{result['surface_mesh_triangles']:,}"
        if result.get("surface_mesh_triangles")
        else "Not generated",
        "faces" if result.get("surface_mesh_triangles") else "",
    )
with metric_columns[1]:
    metric_card("Detected objects", str(len(visible_detections)), "classes")
with metric_columns[2]:
    metric_card("Average confidence", f"{average_confidence:.0f}", "%")
with metric_columns[3]:
    point_count = result.get("point_cloud_points", depth.size)
    metric_card("Point cloud", f"{point_count / 1000:.1f}", "k pts")

st.write("")
st.markdown(
    '<div class="segment-card"><span class="segment-title">Room segmentation</span>'
    '<span style="float:right;color:#667085;font-size:.8rem;font-weight:700;">Not implemented yet</span>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="segment-list">The mesh connects neighboring depth samples and skips '
    'large depth jumps. It is an open surface, not a watertight solid; room segmentation '
    'is a future step.</div></div>',
    unsafe_allow_html=True,
)

if result.get("projected_faces"):
    st.write("")
    st.markdown("### Six analyzed panorama views")
    st.caption("Each tile shows the YOLO boxes above and its metric-depth preview below.")
    faces = result["projected_faces"]
    for row_start in range(0, len(faces), 3):
        face_columns = st.columns(3, gap="medium")
        for column, face in zip(face_columns, faces[row_start:row_start + 3]):
            with column:
                st.image(
                    base64.b64decode(face["annotated_image_base64"]),
                    caption=(
                        f"{face['direction'].title()} · {len(face['detections'])} detections · "
                        f"{face['width']}×{face['height']}"
                    ),
                    width="stretch",
                )
                st.image(
                    base64.b64decode(face["depth_image_base64"]),
                    caption=(
                        f"Metric-depth preview · {face['min_depth_m']:.2f}–"
                        f"{face['max_depth_m']:.2f} m"
                    ),
                    width="stretch",
                )
st.caption("DepthRoom · the colored surface and points come from the uploaded panorama. This depth-derived mesh is not a watertight solid.")
