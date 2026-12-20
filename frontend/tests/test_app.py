import base64
import io
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import requests
from PIL import Image
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
DIRECTIONS = ("front", "right", "back", "left", "up", "down")


def _png_bytes(color):
    image = Image.new("RGB", (16, 16), color=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _encoded_png():
    return base64.b64encode(_png_bytes((80, 120, 160))).decode("ascii")


def _successful_payload():
    encoded_image = _encoded_png()

    faces = [
        {
            "direction": direction,
            "detections": (
                [{"label": "chair", "confidence": 0.9}]
                if direction == "front"
                else []
            ),
            "annotated_image_base64": encoded_image,
            "depth_image_base64": encoded_image,
            "min_depth_m": 0.5,
            "max_depth_m": 5.0,
            "width": 16,
            "height": 16,
        }
        for direction in DIRECTIONS
    ]

    return {
        "faces": faces,
        "point_cloud_preview": {
            "x": [-1.0, 1.0, 0.0],
            "y": [0.0, 1.0, 0.5],
            "z": [1.0, 1.0, -1.0],
            "depth": [1.0, 1.4, 1.7],
            "colors": [
                "rgb(255,0,0)",
                "rgb(0,255,0)",
                "rgb(0,0,255)",
            ],
        },
        "point_cloud_filename": "room.ply",
        "point_cloud_url": "/downloads/room.ply",
        "point_cloud_points": 3,
        "surface_mesh_preview": {
            "x": [-1.0, 1.0, 0.0],
            "y": [0.0, 1.0, 0.5],
            "z": [1.0, 1.0, -1.0],
            "i": [0],
            "j": [1],
            "k": [2],
            "colors": [
                "rgb(255,0,0)",
                "rgb(0,255,0)",
                "rgb(0,0,255)",
            ],
        },
        "surface_mesh_filename": "room_mesh.ply",
        "surface_mesh_url": "/downloads/room_mesh.ply",
        "diagnostics_url": "/api/diagnostics/0123456789abcdef0123456789abcdef",
        "surface_mesh_vertices": 3,
        "surface_mesh_triangles": 1,
        "room_layout_diagnostics": {},
    }


def _mock_successful_post(*args, **kwargs):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = _successful_payload()
    return response


def _assert_no_app_exceptions(app):
    assert not app.exception, [
        exception.message for exception in app.exception
    ]


def test_initial_dashboard_shows_upload_guidance():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()

    _assert_no_app_exceptions(app)

    assert len(app.slider) == 1
    assert app.slider[0].value == 2.6
    assert app.slider[0].min == 2.0
    assert app.slider[0].max == 5.0

    assert len(app.file_uploader) == 1
    assert app.file_uploader[0].key == "panorama_upload_0"

    assert len(app.info) == 1
    assert app.info[0].value.startswith("Upload a 360")
    assert app.info[0].value.endswith("panorama to start.")

    assert len(app.button) == 1
    assert app.button[0].label == "Reset"
    assert not app.button[0].disabled


def test_upload_cache_invalidation_and_reset():
    post_calls = []

    def mocked_post(*args, **kwargs):
        post_calls.append((args, kwargs))
        return _mock_successful_post(*args, **kwargs)

    first_image = _png_bytes((255, 0, 0))
    second_image = _png_bytes((0, 255, 0))

    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _assert_no_app_exceptions(app)

    with patch("requests.post", side_effect=mocked_post):
        app.file_uploader[0].upload(
            "first.png",
            first_image,
            "image/png",
        ).run()

        _assert_no_app_exceptions(app)
        assert len(post_calls) == 1
        assert len(app.success) == 1
        assert app.success[0].value == "Backend panorama analysis completed."
        assert app.session_state["result"]["diagnostics_url"] == (
            "/api/diagnostics/0123456789abcdef0123456789abcdef"
        )

        first_args, first_kwargs = post_calls[0]
        assert first_args[0].endswith("/api/panorama/analyze")
        assert first_kwargs["data"] == {"room_height_m": 2.6, "scene_mode": "room"}
        assert first_kwargs["timeout"] == 900

        uploaded_file = first_kwargs["files"]["file"]
        assert uploaded_file[0] == "first.png"
        assert uploaded_file[1] == first_image
        assert uploaded_file[2] == "image/png"

        assert app.session_state["uploaded_room_height_m"] == 2.6
        assert app.session_state["uploaded_signature"]

        # Changing the assumed room height must trigger a fresh analysis.
        app.slider[0].set_value(3.1).run()

        _assert_no_app_exceptions(app)
        assert len(post_calls) == 2
        assert post_calls[1][1]["data"] == {"room_height_m": 3.1, "scene_mode": "room"}
        assert app.session_state["uploaded_room_height_m"] == 3.1

        # Replacing the uploaded panorama must trigger another analysis.
        app.file_uploader[0].upload(
            "second.png",
            second_image,
            "image/png",
        ).run()

        _assert_no_app_exceptions(app)
        assert len(post_calls) == 3

        second_upload = post_calls[2][1]["files"]["file"]
        assert second_upload[0] == "second.png"
        assert second_upload[1] == second_image
        assert post_calls[2][1]["data"] == {"room_height_m": 3.1, "scene_mode": "room"}

        # Reset clears cached analysis and changes the uploader widget key.
        app.button[0].click().run()

        _assert_no_app_exceptions(app)
        assert len(post_calls) == 3

        assert app.session_state["result"] is None
        assert app.session_state["original"] is None
        assert app.session_state["uploaded_signature"] is None
        assert app.session_state["uploaded_room_height_m"] is None
        assert app.session_state["upload_widget_version"] == 1

        assert app.file_uploader[0].key == "panorama_upload_1"
        assert len(app.info) == 1
        assert app.info[0].value.startswith("Upload a 360")


def test_backend_connection_failure_is_displayed_without_app_exception():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _assert_no_app_exceptions(app)

    with patch(
        "requests.post",
        side_effect=requests.ConnectionError("synthetic backend unavailable"),
    ) as mocked_post:
        app.file_uploader[0].upload(
            "unavailable.png",
            _png_bytes((40, 80, 120)),
            "image/png",
        ).run()

    _assert_no_app_exceptions(app)

    assert mocked_post.call_count == 1
    assert len(app.error) == 1
    assert "synthetic backend unavailable" in app.error[0].value
    assert app.session_state["result"]["source"] == "error"


def test_textured_viewer_replaces_plotly_inside_the_same_panel():
    def mocked_post(*args, **kwargs):
        response = _mock_successful_post(*args, **kwargs)
        payload = _successful_payload()
        payload["textured_mesh_url"] = "/api/mesh/room_high.glb"
        payload["hifi_stats"] = {"ceiling_y_m": 1.2}
        response.json.return_value = payload
        return response

    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    with patch("requests.post", side_effect=mocked_post):
        app.file_uploader[0].upload("room.png", _png_bytes((1, 2, 3)), "image/png").run()
    _assert_no_app_exceptions(app)
    iframes = app.get("iframe")
    assert len(iframes) == 1
    src = iframes[0].proto.src
    assert "/viewer/#" in src and "room_high.glb" in src
    initial = parse_qs(urlsplit(src).fragment, keep_blank_values=True)
    assert initial["preset"] == ["Inside · look front (+Z)"]
    assert initial["hide"] == [""]
    assert len(app.get("plotly_chart")) == 0
    # the visible widgets are the same as for the standard renderer
    assert [s.label for s in app.selectbox][-3:] == ["3D representation", "Color by", "Camera view"]
    assert app.checkbox[0].label.startswith("Hide ceiling")
    assert app.checkbox[0].value is False

    # The explicit exterior mode retains the useful cutaway default.
    next(box for box in app.selectbox if box.label == "Camera view").select("Free rotate").run()
    _assert_no_app_exceptions(app)
    assert app.checkbox[0].value is True
    exterior = parse_qs(urlsplit(app.get("iframe")[0].proto.src).fragment, keep_blank_values=True)
    assert exterior["preset"] == ["Free rotate"]
    assert exterior["hide"] == ["0.950"]

def test_download_urls_use_browser_reachable_origin(monkeypatch):
    monkeypatch.setenv("BACKEND_URL", "http://backend:8000")
    monkeypatch.setenv("BACKEND_PUBLIC_URL", "http://localhost:8900")
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    with patch("requests.post", side_effect=_mock_successful_post) as post:
        app.file_uploader[0].upload("room.png", _png_bytes((1, 2, 3)), "image/png").run()
    _assert_no_app_exceptions(app)
    assert post.call_args.args[0] == "http://backend:8000/api/panorama/analyze"
    links = {x.proto.url for x in app.get("link_button")}
    assert "http://localhost:8900/downloads/room.ply" in links
    assert "http://localhost:8900/downloads/room_mesh.ply" in links
    assert "http://localhost:8900/api/diagnostics/0123456789abcdef0123456789abcdef" in links
    assert all(not x.startswith("http://backend:8000") for x in links)
