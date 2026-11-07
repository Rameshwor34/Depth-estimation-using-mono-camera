"""Focused API tests for image upload and YOLO result contracts."""

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.api import routes

client = TestClient(app)


def _image_bytes() -> BytesIO:
    """Build a tiny valid PNG fixture without committing binary test data."""
    image = Image.new("RGB", (4, 4), color=(100, 150, 200))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_analyze_returns_annotated_image_and_detections(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "detect_image",
        lambda image: ("encoded-image", [{"label": "person", "confidence": 0.9, "box": [1, 2, 3, 4]}]),
    )
    response = client.post(
        "/api/analyze",
        files={"file": ("sample.png", _image_bytes(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["annotated_image"] == "encoded-image"
    assert response.json()["detections"][0]["label"] == "person"


def test_rejects_unsupported_upload_type() -> None:
    response = client.post(
        "/api/analyze",
        files={"file": ("sample.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_panorama_analyze_builds_room_mesh_and_point_cloud(monkeypatch, tmp_path) -> None:
    from tests.test_room_shell import _box_depths

    def fake_models(views):
        depths = _box_depths(size=views["front"].width, noise=0.01)
        faces = [
            routes.PanoramaAnalysisFace(
                direction=direction,
                width=view.width,
                height=view.height,
                annotated_image_base64="",
                depth_image_base64="",
                detections=[],
                min_depth_m=float(depths[direction].min()),
                max_depth_m=float(depths[direction].max()),
            )
            for direction, view in views.items()
        ]
        return faces, depths

    monkeypatch.setattr(routes, "_analyze_views", fake_models)
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)
    panorama = BytesIO()
    Image.new("RGB", (720, 360), color=(180, 170, 160)).save(panorama, format="PNG")
    panorama.seek(0)
    response = client.post(
        "/api/panorama/analyze",
        files={"file": ("room.png", panorama, "image/png")},
        data={"room_height_m": "2.6"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["surface_mesh_triangles"] > 10000
    assert body["point_cloud_points"] > 10000
    shell = body["room_layout_diagnostics"]["room_shell"]
    assert {plane["label"] for plane in shell["planes"]} == {"floor", "ceiling", "wall"}
    assert (tmp_path / body["surface_mesh_filename"]).is_file()
    assert (tmp_path / body["point_cloud_filename"]).is_file()
