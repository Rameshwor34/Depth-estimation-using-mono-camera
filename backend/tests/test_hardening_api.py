import base64
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from app.api import routes
from app.main import app
from app.core.exceptions import InvalidUploadError


def image_bytes(color="red", fmt="PNG", **kwargs):
    stream = io.BytesIO()
    Image.new("RGB", (16, 8), color).save(stream, format=fmt, **kwargs)
    return stream.getvalue()


def test_jpeg_orientation_is_applied():
    exif = Image.Exif()
    exif[274] = 6
    assert routes._decode_uploaded_image(image_bytes(fmt="JPEG", exif=exif), "image/jpeg").size == (8, 16)


def test_animation_is_rejected():
    data = image_bytes(save_all=True, append_images=[Image.new("RGB", (16, 8), "blue")], duration=100)
    with pytest.raises(InvalidUploadError, match="Animated"):
        routes._decode_uploaded_image(data, "image/png")


def test_bad_declared_length():
    r = TestClient(app).post("/api/analyze", headers={"Content-Length": "-1"}, content=b"")
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid Content-Length."


def test_same_filename_keeps_both_input_output_pairs(tmp_path, monkeypatch):
    uploads, outputs = tmp_path / "uploads", tmp_path / "out"
    uploads.mkdir()
    outputs.mkdir()
    monkeypatch.setattr(routes, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(routes, "OUTPUTS_2D_DIR", outputs)
    def detect(image):
        stream = io.BytesIO()
        image.save(stream, format="JPEG")
        return base64.b64encode(stream.getvalue()).decode("ascii"), []
    monkeypatch.setattr(routes, "detect_image", detect)
    payloads = [image_bytes("red"), image_bytes("blue")]
    for data in payloads:
        r = TestClient(app).post("/api/analyze", files={"file": ("room.png", data, "image/png")})
        assert r.status_code == 200, r.text
        assert r.json()["filename"] == "room.png"
    assert {path.read_bytes() for path in uploads.iterdir()} == set(payloads)
    assert len(list(outputs.glob("*_annotated.jpg"))) == 2


def test_streamed_body_excess_returns_413():
    from fastapi import FastAPI, File, UploadFile
    from app.middleware import RequestBodyLimitMiddleware

    api = FastAPI()
    api.add_middleware(RequestBodyLimitMiddleware, max_bytes=128)

    @api.post("/api/analyze")
    async def receive(file: UploadFile = File(...)):
        return {"called": True}

    boundary = "synthetic-test"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.png\"\r\n\r\n".encode()
        + b"0" * 140
        + f"\r\n--{boundary}--\r\n".encode()
    )
    result = TestClient(api).post(
        "/api/analyze",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        content=(body[i:i + 64] for i in range(0, len(body), 64)),
    )
    assert result.status_code == 413
    assert result.json()["detail"] == "Request body exceeds the 128 byte limit."


def test_download_does_not_follow_indirection(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)
    (tmp_path / "sample.ply").write_bytes(b"ply\n")
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "sample.ply" or original(self))
    assert TestClient(app).get("/api/pointcloud/sample.ply").status_code == 404


def test_request_cap_precedes_model_and_multipart_parsing():
    from app.core.config import MAX_REQUEST_BODY_BYTES
    result = TestClient(app).post(
        "/api/analyze", content=b"", headers={"Content-Length": str(MAX_REQUEST_BODY_BYTES + 1)}
    )
    assert result.status_code == 413


def test_declared_format_is_checked_before_inference(monkeypatch):
    def unexpected(*args):
        pytest.fail("A mismatched MIME type reached inference")
    monkeypatch.setattr(routes, "detect_image", unexpected)
    result = TestClient(app).post(
        "/api/analyze", files={"file": ("sample.jpg", image_bytes(), "image/jpeg")}
    )
    assert result.status_code == 400


def test_storage_is_prepared_by_lifespan(monkeypatch):
    from app import main

    if not hasattr(main, "lifespan"):
        pytest.skip("Lifecycle behavior applies to the personal and FuseAI root APIs")
    called = []
    monkeypatch.setattr(main, "ensure_storage_directories", lambda: called.append(True))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert called == [True]



@pytest.mark.parametrize("error_type, expected_status", [
    (RuntimeError, 500),
    (OSError, 500),
    (ValueError, 400),
])
def test_projection_error_status_distinguishes_server_failures(monkeypatch, error_type, expected_status):
    def fail(_image):
        raise error_type("synthetic projection failure")

    monkeypatch.setattr(routes, "project_equirectangular", fail)
    result = TestClient(app).post(
        "/api/panorama/project", files={"file": ("room.png", image_bytes(), "image/png")}
    )
    assert result.status_code == expected_status
    if expected_status == 500:
        assert result.json() == {"detail": "Panorama projection failed."}
    else:
        assert "synthetic projection failure" in result.json()["detail"]
