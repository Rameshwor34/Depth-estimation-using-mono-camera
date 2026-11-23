"""Focused API tests for image upload and YOLO result contracts."""

import asyncio
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.datastructures import Headers, UploadFile

from app.core.exceptions import InvalidUploadError
from app.main import app
from app.api import routes

client = TestClient(app)


def _image_bytes(image_format: str = "PNG") -> BytesIO:
    """Build a tiny valid image fixture without committing binary test data."""
    image = Image.new("RGB", (4, 4), color=(100, 150, 200))
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    buffer.seek(0)
    return buffer


def _mock_detection(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "detect_image",
        lambda image: (
            "encoded-image",
            [{"label": "person", "confidence": 0.9, "box": [1, 2, 3, 4]}],
        ),
    )


def _isolate_upload_storage(monkeypatch, tmp_path):
    """Keep successful upload tests out of the repository data directory."""
    uploads_dir = tmp_path / "uploads"
    outputs_dir = tmp_path / "outputs_2d"
    uploads_dir.mkdir()
    outputs_dir.mkdir()
    monkeypatch.setattr(routes, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(routes, "OUTPUTS_2D_DIR", outputs_dir)
    return uploads_dir, outputs_dir


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_analyze_returns_annotated_image_and_detections(monkeypatch, tmp_path) -> None:
    _mock_detection(monkeypatch)
    uploads_dir, outputs_dir = _isolate_upload_storage(monkeypatch, tmp_path)
    image_data = _image_bytes().getvalue()
    response = client.post(
        "/api/analyze",
        files={"file": ("sample.png", image_data, "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["annotated_image"] == "encoded-image"
    assert response.json()["detections"][0]["label"] == "person"
    assert (uploads_dir / "sample.png").read_bytes() == image_data
    assert (outputs_dir / "sample_annotated.jpg").is_file()


def test_rejects_unsupported_upload_type() -> None:
    response = client.post(
        "/api/analyze",
        files={"file": ("sample.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_rejects_empty_upload() -> None:
    response = client.post(
        "/api/analyze",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert response.status_code == 400


def test_rejects_upload_over_configured_limit(monkeypatch) -> None:
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 32)
    response = client.post(
        "/api/analyze",
        files={"file": ("large.png", b"x" * 33, "image/png")},
    )
    assert response.status_code == 413
    assert "byte limit" in response.json()["detail"]


def test_accepts_upload_exactly_at_configured_limit(monkeypatch, tmp_path) -> None:
    _mock_detection(monkeypatch)
    _isolate_upload_storage(monkeypatch, tmp_path)
    image = _image_bytes()
    data = image.getvalue()
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", len(data))

    response = client.post(
        "/api/analyze",
        files={"file": ("boundary.png", data, "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["annotated_image"] == "encoded-image"


def test_rejects_invalid_image_bytes() -> None:
    response = client.post(
        "/api/analyze",
        files={"file": ("invalid.png", b"not a real image", "image/png")},
    )
    assert response.status_code == 400


def test_rejects_mismatched_image_mime_type() -> None:
    response = client.post(
        "/api/analyze",
        files={"file": ("mismatch.jpg", _image_bytes(), "image/jpeg")},
    )
    assert response.status_code == 400
    assert "does not match" in response.json()["detail"]


def test_rejects_truncated_png() -> None:
    data = _image_bytes().getvalue()
    truncated = data[: len(data) // 2]

    response = client.post(
        "/api/analyze",
        files={"file": ("truncated.png", truncated, "image/png")},
    )
    assert response.status_code == 400


@pytest.mark.parametrize(
    ("image_format", "content_type", "filename"),
    [
        ("PNG", "image/png", "valid.png"),
        ("JPEG", "image/jpeg", "valid.jpg"),
    ],
)
def test_accepts_valid_supported_image_formats(
    monkeypatch,
    tmp_path,
    image_format: str,
    content_type: str,
    filename: str,
) -> None:
    _mock_detection(monkeypatch)
    _isolate_upload_storage(monkeypatch, tmp_path)
    response = client.post(
        "/api/analyze",
        files={
            "file": (
                filename,
                _image_bytes(image_format),
                content_type,
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["annotated_image"] == "encoded-image"


@pytest.mark.parametrize(
    ("endpoint", "form_data"),
    [
        ("/api/analyze", None),
        ("/api/panorama/project", None),
        ("/api/panorama/analyze", {"room_height_m": "2.6"}),
    ],
)
def test_all_upload_endpoints_reject_oversized_files(
    monkeypatch, endpoint: str, form_data: dict | None
) -> None:
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 32)
    response = client.post(
        endpoint,
        files={"file": ("large.png", b"x" * 33, "image/png")},
        data=form_data,
    )
    assert response.status_code == 413


@pytest.mark.parametrize(
    ("endpoint", "form_data"),
    [
        ("/api/analyze", None),
        ("/api/panorama/project", None),
        ("/api/panorama/analyze", {"room_height_m": "2.6"}),
    ],
)
def test_all_upload_endpoints_reject_malformed_images(
    endpoint: str, form_data: dict | None
) -> None:
    response = client.post(
        endpoint,
        files={"file": ("invalid.png", b"not an image", "image/png")},
        data=form_data,
    )
    assert response.status_code == 400


def test_invalid_image_is_not_persisted(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(routes, "UPLOADS_DIR", tmp_path)
    response = client.post(
        "/api/analyze",
        files={"file": ("invalid.png", b"not an image", "image/png")},
    )
    assert response.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_panorama_analyze_builds_room_mesh_and_point_cloud(monkeypatch, tmp_path) -> None:
    from test_room_shell import _box_depths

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

def test_rejects_decompression_bomb_warning(monkeypatch) -> None:
    image_data = _image_bytes().getvalue()
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)

    with pytest.raises(InvalidUploadError):
        routes._decode_uploaded_image(image_data, "image/png")


def test_upload_is_closed_when_mime_validation_fails() -> None:
    stream = BytesIO(b"not-an-image")
    upload = UploadFile(
        file=stream,
        filename="invalid.txt",
        headers=Headers({"content-type": "text/plain"}),
    )

    with pytest.raises(InvalidUploadError):
        asyncio.run(routes._read_upload(upload))

    assert stream.closed
