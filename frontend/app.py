"""DepthRoom dashboard for depth estimation and object detection."""

import base64
import hashlib
import io
import os
from typing import Any

import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
# The textured 3D viewer runs in the user's browser, which cannot resolve the
# Docker service name "backend"; it needs the published address.
BACKEND_PUBLIC_URL = os.getenv(
    "BACKEND_PUBLIC_URL",
    "http://localhost:8000" if "//backend:" in BACKEND_URL else BACKEND_URL,
).rstrip("/")
PANORAMA_ANALYZE_URL = f"{BACKEND_URL}/api/panorama/analyze"

HIFI_DEFAULT_CAMERA = "Inside · look front (+Z)"

CAMERA_PRESETS = {
    "Free rotate": {
        "eye": {"x": 1.6, "y": 1.1, "z": 1.6},
        "up": {"x": 0, "y": 1, "z": 0},
    },
    # The model is a room seen from inside; outside views show wall backs.
    HIFI_DEFAULT_CAMERA: {
        "eye": {"x": 0, "y": 0, "z": -0.05},
        "up": {"x": 0, "y": 1, "z": 0},
    },
    "Inside · look back (−Z)": {
        "eye": {"x": 0, "y": 0, "z": 0.05},
        "up": {"x": 0, "y": 1, "z": 0},
    },
    "Inside · look right (+X)": {
        "eye": {"x": -0.05, "y": 0, "z": 0},
        "up": {"x": 0, "y": 1, "z": 0},
    },
    "Inside · look left (−X)": {
        "eye": {"x": 0.05, "y": 0, "z": 0},
        "up": {"x": 0, "y": 1, "z": 0},
    },
    "Dollhouse (top-down)": {
        "eye": {"x": 0, "y": 2.4, "z": 0.01},
        "up": {"x": 0, "y": 0, "z": -1},
    },
    "Front (+Z)": {
        "eye": {"x": 0, "y": 0.15, "z": 2.2},
        "up": {"x": 0, "y": 1, "z": 0},
    },
    "Back (−Z)": {
        "eye": {"x": 0, "y": 0.15, "z": -2.2},
        "up": {"x": 0, "y": 1, "z": 0},
    },
    "Right (+X)": {
        "eye": {"x": 2.2, "y": 0.15, "z": 0},
        "up": {"x": 0, "y": 1, "z": 0},
    },
    "Left (−X)": {
        "eye": {"x": -2.2, "y": 0.15, "z": 0},
        "up": {"x": 0, "y": 1, "z": 0},
    },
    "Top (+Y)": {
        "eye": {"x": 0, "y": 2.2, "z": 0},
        "up": {"x": 0, "y": 0, "z": -1},
    },
    "Bottom (−Y)": {
        "eye": {"x": 0, "y": -2.2, "z": 0},
        "up": {"x": 0, "y": 0, "z": 1},
    },
}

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


def run_panorama_analysis(uploaded_file: Any, room_height_m: float, scene_mode: str = "room") -> dict[str, Any]:
    """Request six projected views with real YOLO and metric-depth outputs."""
    try:
        response = requests.post(
            PANORAMA_ANALYZE_URL,
            data={"room_height_m": room_height_m, "scene_mode": scene_mode},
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
        if not isinstance(payload, dict):
            raise ValueError("Backend response must be a JSON object.")
        faces = payload["faces"]
        if len(faces) != 6:
            raise ValueError("The backend did not analyze all six panorama views.")
        required_outputs = (
            "point_cloud_preview",
            "point_cloud_filename",
            "point_cloud_url",
            "point_cloud_points",
            "surface_mesh_preview",
            "surface_mesh_filename",
            "surface_mesh_url",
            "diagnostics_url",
            "surface_mesh_triangles",
        )
        missing_outputs = [name for name in required_outputs if payload.get(name) is None]
        if missing_outputs:
            raise ValueError(
                "The backend response is missing reconstruction output: "
                + ", ".join(missing_outputs)
            )
        front_face = next(
            (face for face in faces if face.get("direction") == "front"),
            None,
        )
        if front_face is None:
            raise ValueError("The backend response did not include a front-facing view.")
        return {
            "source": "backend",
            "error": None,
            "detections": front_face["detections"],
            "annotated_image": front_face["annotated_image_base64"],
            "projected_faces": faces,
            "point_cloud_preview": payload["point_cloud_preview"],
            "point_cloud_filename": payload["point_cloud_filename"],
            "point_cloud_url": payload["point_cloud_url"],
            "point_cloud_points": payload["point_cloud_points"],
            "surface_mesh_preview": payload["surface_mesh_preview"],
            "surface_mesh_filename": payload["surface_mesh_filename"],
            "surface_mesh_url": payload["surface_mesh_url"],
            "diagnostics_url": payload["diagnostics_url"],
            "surface_mesh_vertices": payload["surface_mesh_vertices"],
            "surface_mesh_triangles": payload["surface_mesh_triangles"],
            "room_layout_diagnostics": payload["room_layout_diagnostics"],
            "textured_mesh_url": payload.get("textured_mesh_url"),
            "hifi_stats": payload.get("hifi_stats"),
        }
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        return {"source": "error", "error": str(exc)}



def render_detection_text(detections: list[dict[str, Any]]) -> None:
    """Show the object labels returned by YOLO beside the annotated image."""
    if not detections:
        st.caption("No objects were detected in this view.")
        return
    labels = " · ".join(
        f"{detection['label'].title()} ({detection['confidence'] * 100:.1f}%)"
        for detection in detections
    )
    st.markdown(f'<div class="panel-caption">{labels}</div>', unsafe_allow_html=True)


def run_analysis_with_spinner(uploaded_file: Any, room_height_m: float, scene_mode: str = "room") -> dict[str, Any]:
    """Show an honest wait state while the backend performs inference."""
    with st.spinner("Waiting for the backend to analyze the panorama…"):
        return run_panorama_analysis(uploaded_file, room_height_m, scene_mode)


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


def create_surface_mesh(
    preview: dict[str, Any], color_by: str, hide_above_y: float | None = None
) -> go.Figure:
    """Render an indexed sample of the depth-derived room surface."""
    i, j, k = preview["i"], preview["j"], preview["k"]
    if hide_above_y is not None:
        y = np.asarray(preview["y"])
        triangles = np.stack((i, j, k), axis=1)
        triangles = triangles[y[triangles].max(axis=1) < hide_above_y]
        i, j, k = triangles.T.tolist()
    options: dict[str, Any] = {
        "x": preview["x"],
        "y": preview["y"],
        "z": preview["z"],
        "i": i,
        "j": j,
        "k": k,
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


def apply_camera_view(figure: go.Figure, view_name: str, data_revision: str) -> go.Figure:
    """Apply a camera preset while preserving manual orbit on ordinary reruns."""
    base_camera = CAMERA_PRESETS.get(view_name, CAMERA_PRESETS["Free rotate"])
    figure.update_layout(
        scene={
            "camera": base_camera,
            "dragmode": "orbit",
            # Changing the preset resets to its defined angle. Other reruns keep
            # the user's manually rotated camera as long as the data is unchanged.
            "uirevision": f"{data_revision}:{view_name}",
        }
    )
    return figure


def textured_viewer_src(
    mesh_url: str,
    representation: str,
    color_by: str,
    camera_view: str,
    hide_above_y: float | None,
    point_size: int = 2,
) -> str:
    """Viewer URL; every widget value lives in the hash so changing one does not reload the mesh."""
    from urllib.parse import urlencode

    params = {
        "src": f"{BACKEND_PUBLIC_URL}{mesh_url}",
        "fmt": "glb",
        "mode": representation,
        "color": color_by,
        "preset": camera_view,
        "hide": "" if hide_above_y is None else f"{hide_above_y:.3f}",
        "size": str(point_size),
    }
    return f"{BACKEND_PUBLIC_URL}/viewer/#{urlencode(params)}"


def metric_card(label: str, value: str, unit: str = "") -> None:
    """Render one of the compact summary cards beneath the main panels."""
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value} <span class="metric-unit">{unit}</span></div></div>',
        unsafe_allow_html=True,
    )


def reset_dashboard() -> None:
    """Clear the uploaded panorama, analysis result, and associated display state."""
    st.session_state.result = None
    st.session_state.original = None
    st.session_state.uploaded_signature = None
    st.session_state.uploaded_room_height_m = None
    st.session_state.upload_widget_version += 1


st.set_page_config(page_title="DepthRoom", page_icon="◎", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

if "result" not in st.session_state or (
    isinstance(st.session_state.result, dict)
    and st.session_state.result.get("source") == "demo"
):
    st.session_state.result = None
for state_key, initial_value in (
    ("original", None),
    ("uploaded_signature", None),
    ("uploaded_room_height_m", None),
    ("upload_widget_version", 0),
):
    if state_key not in st.session_state:
        st.session_state[state_key] = initial_value

header, actions = st.columns([1.8, 1], vertical_alignment="center")
with header:
    st.markdown(
        '<div class="brand"><div class="brand-mark">◎</div><div>'
        '<div class="brand-title">DepthRoom</div>'
        '<div class="brand-subtitle">Panorama → depth → objects → 3D</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    room_height_m = st.slider(
        "Assumed room height (m)",
        min_value=2.0,
        max_value=5.0,
        value=2.6,
        step=0.1,
        help="Used as a scale prior. The room height is not measured from the panorama.",
    )

with actions:
    upload_column, reset_column = st.columns([2, 1])
    with upload_column:
        upload = st.file_uploader(
            "Upload panorama",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key=f"panorama_upload_{st.session_state.upload_widget_version}",
        )
    with reset_column:
        if st.button("Reset", width="stretch"):
            reset_dashboard()
            st.rerun()

if upload is None:
    st.session_state.result = None
    st.session_state.original = None
    st.session_state.uploaded_signature = None
    st.session_state.uploaded_room_height_m = None
    st.info("Upload a 360° panorama to start.")
    st.stop()

uploaded_bytes = upload.getvalue()
upload_signature = hashlib.sha256(uploaded_bytes).hexdigest()
if (
    st.session_state.get("uploaded_signature") != upload_signature
    or st.session_state.get("uploaded_room_height_m") != room_height_m
    or st.session_state.get("uploaded_scene_mode") != st.session_state.get("scene_mode", "room")
):
    st.session_state.result = None
    try:
        with Image.open(io.BytesIO(uploaded_bytes)) as preview:
            st.session_state.original = ImageOps.exif_transpose(preview).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.session_state.original = None
        st.error("Could not open this panorama. Upload a valid JPEG or PNG.")
        st.stop()
    st.session_state.uploaded_signature = upload_signature
    st.session_state.uploaded_room_height_m = room_height_m
    st.session_state.uploaded_scene_mode = st.session_state.get("scene_mode", "room")
    st.session_state.result = run_analysis_with_spinner(upload, room_height_m, st.session_state.get("scene_mode", "room"))

result = st.session_state.result
if result.get("error"):
    st.error(f"Backend analysis failed: {result['error']}")
    st.image(st.session_state.original, caption="Uploaded panorama", width="stretch")
    if st.button("Retry analysis", key="retry_panorama_analysis"):
        st.session_state.uploaded_signature = None
        st.rerun()
    st.stop()

st.success("Backend panorama analysis completed.")
layout = result.get("room_layout_diagnostics", {})
diagnostic_lines = []
if "room_height_prior_m" in layout:
    diagnostic_lines.append(f"Room-height assumption: {layout['room_height_prior_m']:.2f} m")
if "raw_up_down_height_m" in layout:
    diagnostic_lines.append(
        f"Up/down depth-derived estimate before the assumption: {layout['raw_up_down_height_m']:.2f} m"
    )
far_depth_caps = layout.get("far_depth_pixels_capped", {})
far_depth_cap_count = sum(far_depth_caps.values())
if far_depth_cap_count:
    diagnostic_lines.append(
        f"Far-depth samples limited: {far_depth_cap_count:,}"
    )
face_diagnostics = layout.get("face_diagnostics", {})
if face_diagnostics.get("directory"):
    diagnostic_lines.append(f"Backend diagnostic folder: {face_diagnostics['directory']}")
wall_fit = layout.get("wall_plane_diagnostics", {})
if wall_fit:
    if wall_fit.get("status"):
        diagnostic_lines.append(f"Wall-plane fit: {wall_fit['status']}")
    if "candidate_walls" in wall_fit:
        diagnostic_lines.append(
            f"Wall-plane candidates: {len(wall_fit['candidate_walls'])}"
        )
if diagnostic_lines:
    with st.expander("Processing details", expanded=False):
        for line in diagnostic_lines:
            st.caption(line)
left_panel, right_panel = st.columns(2, gap="large")
with left_panel:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-header"><span class="panel-title">'
            'Panorama image view</span><span class="panel-meta">Source · Projection · Depth</span></div>',
            unsafe_allow_html=True,
        )
        detections = result["detections"]
        front_face = next(
            (
                face
                for face in result.get("projected_faces", [])
                if face.get("direction") == "front"
            ),
            None,
        )
        image_view = st.selectbox(
            "Image view",
            ["Source panorama", "Front detections", "Front depth"],
            label_visibility="collapsed",
        )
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
                    f"Front-view depth estimate · {front_face['min_depth_m']:.2f}–"
                    f"{front_face['max_depth_m']:.2f} m"
                ),
                width="stretch",
            )
        elif image_view == "Front detections":
            st.image(
                base64.b64decode(result["annotated_image"]),
                caption="Front-facing 90° perspective projection with object detections.",
                width="stretch",
            )
            render_detection_text(detections)
        else:
            st.image(
                base64.b64decode(front_face["depth_image_base64"]),
                caption=(
                    f"Front-view depth estimate · {front_face['min_depth_m']:.2f}–"
                    f"{front_face['max_depth_m']:.2f} m"
                ),
                width="stretch",
            )
with right_panel:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-header"><span class="panel-title">'
            'Reconstructed room surface</span><span class="panel-meta">Drag to orbit · Shift-drag to pan · Wheel to zoom</span></div>',
            unsafe_allow_html=True,
        )
        mesh_preview = result.get("surface_mesh_preview")
        representation = st.selectbox(
            "3D representation",
            ["Surface", "Points"] if mesh_preview else ["Points"],
            label_visibility="collapsed",
        )
        color_by = st.selectbox("Color by", ["RGB", "Depth", "Height"], label_visibility="collapsed")
        textured_mesh_url = result.get("textured_mesh_url")
        camera_default = HIFI_DEFAULT_CAMERA if textured_mesh_url else "Free rotate"
        camera_view = st.selectbox(
            "Camera view",
            list(CAMERA_PRESETS),
            index=list(CAMERA_PRESETS).index(camera_default),
            key="reconstruction_camera_view",
            help="Choose an axis-aligned view or Free rotate. Drag inside the model to rotate it.",
        )
        point_cloud_preview = result.get("point_cloud_preview")
        ceiling_y = layout.get("ceiling_y_m")
        hifi_ceiling = (result.get("hifi_stats") or {}).get("ceiling_y_m")
        inside = camera_view.startswith("Inside")
        active_ceiling = hifi_ceiling if textured_mesh_url else ceiling_y
        hide_ceiling = st.checkbox(
            "Hide ceiling (see into the room from above)",
            value=not inside,
            key="ceiling_cutaway_inside" if inside else "ceiling_cutaway_outside",
            disabled=active_ceiling is None,
        )
        hide_above_y = float(ceiling_y) - 0.25 if hide_ceiling and ceiling_y is not None else None
        if textured_mesh_url:
            # HiFi: textured GLB in a three.js viewer, same panel position and size.
            point_size = st.slider("Point size", 1, 10, 2) if representation == "Points" else 2
            components.iframe(
                textured_viewer_src(
                    textured_mesh_url,
                    representation,
                    color_by,
                    camera_view,
                    float(hifi_ceiling) - 0.25 if hide_ceiling and hifi_ceiling is not None else None,
                    point_size,
                ),
                height=475,
            )
        else:
            if representation == "Points":
                point_size = st.slider("Point size", 1, 10, 2)
                if hide_above_y is not None:
                    keep = [index for index, y in enumerate(point_cloud_preview["y"]) if y < hide_above_y]
                    point_cloud_preview = {
                        key: [values[index] for index in keep]
                        for key, values in point_cloud_preview.items()
                    }
                reconstruction_figure = create_reconstructed_point_cloud(
                    point_cloud_preview,
                    color_by,
                    point_size,
                )
            else:
                reconstruction_figure = create_surface_mesh(mesh_preview, color_by, hide_above_y)
            camera_revision = (
                f"{st.session_state.get('uploaded_signature', '')}:"
                f"{st.session_state.get('uploaded_room_height_m', room_height_m)}"
            )
            reconstruction_figure = apply_camera_view(
                reconstruction_figure,
                camera_view,
                camera_revision,
            )
            st.plotly_chart(
                reconstruction_figure,
                width="stretch",
                config={
                    "displaylogo": False,
                    "displayModeBar": True,
                    "scrollZoom": True,
                    "doubleClick": "reset",
                    "modeBarButtonsToAdd": [
                        "orbitRotation",
                        "tableRotation",
                        "resetCameraDefault3d",
                        "resetCameraLastSave3d",
                    ],
                },
            )
        point_count = result["point_cloud_points"]
        st.markdown(
            f'<div class="panel-caption">{point_count:,} points · Color by {color_by}</div>',
            unsafe_allow_html=True,
        )
        if result.get("point_cloud_url"):
            st.link_button(
                "Download colored point cloud (.PLY)",
                f"{BACKEND_PUBLIC_URL}{result['point_cloud_url']}",
                width="stretch",
            )
        if result.get("surface_mesh_url"):
            st.link_button(
                "Download surface mesh (.PLY)",
                f"{BACKEND_PUBLIC_URL}{result['surface_mesh_url']}",
                width="stretch",
            )
        if result.get("diagnostics_url"):
            st.link_button(
                "Download depth and diagnostics (.ZIP)",
                f"{BACKEND_PUBLIC_URL}{result['diagnostics_url']}",
                width="stretch",
            )
            st.caption(
                "Includes six raw and room-constrained float32 depth maps, plus a JSON manifest."
            )

metrics = []
if result.get("surface_mesh_triangles") is not None:
    metrics.append(("Surface mesh", f"{result['surface_mesh_triangles']:,}", "triangles"))
metrics.append(("Front-view detections", str(len(detections)), "objects"))
if detections:
    mean_confidence = float(np.mean([item["confidence"] for item in detections])) * 100
    metrics.append(("Mean front-view confidence", f"{mean_confidence:.1f}", "%"))
st.write("")
metric_columns = st.columns(len(metrics), gap="medium")
for column, (label, value, unit) in zip(metric_columns, metrics):
    with column:
        metric_card(label, value, unit)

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
                        f"Predicted depth · {face['min_depth_m']:.2f}–"
                        f"{face['max_depth_m']:.2f} m"
                    ),
                    width="stretch",
                )
if result.get("surface_mesh_triangles"):
    st.caption("The displayed surface is depth-derived and is not a watertight solid.")




