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
