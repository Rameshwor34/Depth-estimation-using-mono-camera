"""Focused API tests for image upload and YOLO result contracts."""

import asyncio
from concurrent.futures import CancelledError
from io import BytesIO
import json
import zipfile
from pathlib import Path
from threading import Event

import httpx
import numpy as np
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


def test_health_stays_responsive_during_reconstruction(monkeypatch, tmp_path) -> None:
    release = Event()
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)
    monkeypatch.setattr(routes, "project_equirectangular", lambda image: {"front": image})
    monkeypatch.setattr(routes, "_analyze_views", lambda views: ([], {}))
    monkeypatch.setattr(
        routes, "constrain_depth_maps_to_room",
        lambda depths, **kwargs: (depths, {"vertical_depth_scale_factors": {}}),
    )
    monkeypatch.setattr(routes, "save_face_diagnostics", lambda *args, **kwargs: {})
    monkeypatch.setattr(routes, "diagnose_vertical_wall_planes", lambda *args: {})

    async def exercise():
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()

        def slow_reconstruction(*args, **kwargs):
            loop.call_soon_threadsafe(entered.set)
            release.wait(timeout=5)
            raise RuntimeError("Stop after exercising reconstruction scheduling")

        monkeypatch.setattr(routes, "reconstruct_room_surfaces", slow_reconstruction)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as async_client:
            analysis = asyncio.create_task(async_client.post(
                "/api/panorama/analyze",
                files={"file": ("panorama.png", _image_bytes(), "image/png")},
            ))
            try:
                await asyncio.wait_for(entered.wait(), timeout=2)
                health = await asyncio.wait_for(async_client.get("/health"), timeout=2)
                assert health.status_code == 200
                assert not analysis.done(), "Health must finish before reconstruction"
            finally:
                release.set()
                result = await analysis
            assert result.status_code == 500

    asyncio.run(exercise())


def test_invalid_scene_mode_is_rejected_before_reading_upload(monkeypatch) -> None:
    async def unexpected_read(file):
        pytest.fail("Invalid scene modes must be rejected before reading the upload")

    monkeypatch.setattr(routes, "_read_upload", unexpected_read)
    response = client.post(
        "/api/panorama/analyze",
        files={"file": ("panorama.png", _image_bytes(), "image/png")},
        data={"scene_mode": "invalid"},
    )
    assert response.status_code == 422
    assert "scene_mode" in response.json()["detail"]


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



def test_invalid_detection_result_preserves_existing_artifacts(
    monkeypatch, tmp_path
) -> None:
    uploads_dir, outputs_dir = _isolate_upload_storage(monkeypatch, tmp_path)

    original_payload = b"previous valid annotated image"
    existing_output = outputs_dir / "invalid_detection_annotated.jpg"
    existing_output.write_bytes(original_payload)

    monkeypatch.setattr(
        routes,
        "detect_image",
        lambda image: (
            "encoded-image",
            [{"label": "person", "confidence": 1.5, "box": [1, 2, 3, 4]}],
        ),
    )

    response = client.post(
        "/api/analyze",
        files={"file": ("invalid_detection.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert "YOLO processing failed" in response.json()["detail"]
    assert existing_output.read_bytes() == original_payload
    assert list(uploads_dir.iterdir()) == []
    assert list(outputs_dir.iterdir()) == [existing_output]


def test_yolo_failure_does_not_leave_partial_upload_artifacts(
    monkeypatch, tmp_path
) -> None:
    uploads_dir, outputs_dir = _isolate_upload_storage(monkeypatch, tmp_path)

    def fail_detection(image):
        raise FileNotFoundError(
            r"Model checkpoint was not found at C:\private\weights\yolov8n.pt"
        )

    monkeypatch.setattr(routes, "detect_image", fail_detection)

    response = client.post(
        "/api/analyze",
        files={"file": ("failure.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "YOLO processing failed."
    assert "C:\\private\\weights" not in response.text
    assert list(uploads_dir.iterdir()) == []
    assert list(outputs_dir.iterdir()) == []

def test_annotated_output_write_failure_removes_new_upload(
    monkeypatch, tmp_path
) -> None:
    _mock_detection(monkeypatch)
    uploads_dir, outputs_dir = _isolate_upload_storage(monkeypatch, tmp_path)

    original_write_bytes = Path.write_bytes

    def fail_annotated_output(path, data):
        if path.parent == outputs_dir:
            raise OSError("Simulated annotated-output disk-write failure")
        return original_write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", fail_annotated_output)

    response = client.post(
        "/api/analyze",
        files={"file": ("output_failure.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert "YOLO processing failed" in response.json()["detail"]
    assert list(uploads_dir.iterdir()) == []
    assert list(outputs_dir.iterdir()) == []


def test_annotated_output_failure_preserves_preexisting_upload(
    monkeypatch, tmp_path
) -> None:
    _mock_detection(monkeypatch)
    uploads_dir, outputs_dir = _isolate_upload_storage(monkeypatch, tmp_path)

    original_payload = b"pre-existing upload must remain unchanged"
    existing_upload = uploads_dir / "existing.png"
    existing_upload.write_bytes(original_payload)

    original_write_bytes = Path.write_bytes

    def fail_annotated_output(path, data):
        if path.parent == outputs_dir:
            raise OSError("Simulated annotated-output disk-write failure")
        return original_write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", fail_annotated_output)

    response = client.post(
        "/api/analyze",
        files={"file": ("existing.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert "YOLO processing failed" in response.json()["detail"]
    assert existing_upload.read_bytes() == original_payload
    assert list(uploads_dir.iterdir()) == [existing_upload]
    assert list(outputs_dir.iterdir()) == []


def test_partial_annotated_output_write_is_cleaned_up(
    monkeypatch, tmp_path
) -> None:
    _mock_detection(monkeypatch)
    uploads_dir, outputs_dir = _isolate_upload_storage(monkeypatch, tmp_path)

    original_write_bytes = Path.write_bytes

    def partially_write_annotated_output(path, data):
        if path.parent == outputs_dir:
            original_write_bytes(path, b"partial annotated output")
            raise OSError("Simulated interrupted annotated-output write")
        return original_write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", partially_write_annotated_output)

    response = client.post(
        "/api/analyze",
        files={"file": ("partial_output.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert "YOLO processing failed" in response.json()["detail"]
    assert list(uploads_dir.iterdir()) == []
    assert list(outputs_dir.iterdir()) == []


def test_partial_annotated_output_write_preserves_existing_output(
    monkeypatch, tmp_path
) -> None:
    _mock_detection(monkeypatch)
    uploads_dir, outputs_dir = _isolate_upload_storage(monkeypatch, tmp_path)

    original_payload = b"previous valid annotated image"
    existing_output = outputs_dir / "preserve_output_annotated.jpg"
    existing_output.write_bytes(original_payload)

    original_write_bytes = Path.write_bytes

    def partially_write_annotated_output(path, data):
        if path.parent == outputs_dir and path != existing_output:
            original_write_bytes(path, b"partial replacement")
            raise OSError("Simulated interrupted annotated-output replacement")
        return original_write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", partially_write_annotated_output)

    response = client.post(
        "/api/analyze",
        files={"file": ("preserve_output.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert "YOLO processing failed" in response.json()["detail"]
    assert existing_output.read_bytes() == original_payload
    assert list(outputs_dir.iterdir()) == [existing_output]
    assert list(uploads_dir.iterdir()) == []


def test_partial_upload_write_is_cleaned_up(
    monkeypatch, tmp_path
) -> None:
    _mock_detection(monkeypatch)
    uploads_dir, outputs_dir = _isolate_upload_storage(monkeypatch, tmp_path)

    original_write_bytes = Path.write_bytes

    def partially_write_upload(path, data):
        if path.parent == uploads_dir:
            original_write_bytes(path, b"partial uploaded image")
            raise OSError("Simulated interrupted upload write")
        return original_write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", partially_write_upload)

    response = client.post(
        "/api/analyze",
        files={"file": ("partial_upload.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert "YOLO processing failed" in response.json()["detail"]
    assert list(uploads_dir.iterdir()) == []
    assert list(outputs_dir.iterdir()) == []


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



def test_panorama_face_serialization_failure_returns_400(monkeypatch) -> None:
    class FailingView:
        width = 64
        height = 64

        def save(self, output, format, quality):
            raise OSError("Simulated JPEG serialization failure")

    monkeypatch.setattr(
        routes,
        "project_equirectangular",
        lambda image: {"front": FailingView()},
    )

    response = client.post(
        "/api/panorama/project",
        files={"file": ("serialization_failure.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Panorama projection failed."


def test_panorama_projection_os_error_does_not_expose_filesystem_path(
    monkeypatch,
) -> None:
    def fail_projection(image):
        raise OSError(r"Could not read C:\private\uploads\secret.jpg")

    monkeypatch.setattr(routes, "project_equirectangular", fail_projection)
    response = client.post(
        "/api/panorama/project",
        files={"file": ("projection_failure.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Panorama projection failed."
    assert "C:\\private\\uploads" not in response.text


def test_unexpected_projection_exception_returns_server_error(monkeypatch) -> None:
    def fail_projection(image):
        raise TypeError("Simulated unexpected projection failure")

    monkeypatch.setattr(routes, "project_equirectangular", fail_projection)

    test_client = TestClient(app, raise_server_exceptions=False)
    response = test_client.post(
        "/api/panorama/project",
        files={"file": ("unexpected_failure.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Panorama projection failed."


def test_panorama_projection_failure_returns_400(monkeypatch) -> None:
    def fail_projection(image):
        raise ValueError("Simulated panorama projection failure")

    monkeypatch.setattr(routes, "project_equirectangular", fail_projection)

    response = client.post(
        "/api/panorama/project",
        files={"file": ("projection_failure.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Panorama projection failed: Simulated panorama projection failure"
    )


def test_panorama_model_failure_returns_500_without_reconstruction_artifacts(
    monkeypatch, tmp_path
) -> None:
    def fail_models(views):
        raise FileNotFoundError(
            r"Depth checkpoint was not found at C:\private\weights\depth.pth"
        )

    monkeypatch.setattr(routes, "_analyze_views", fail_models)
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)

    panorama = BytesIO()
    Image.new("RGB", (720, 360), color=(180, 170, 160)).save(
        panorama, format="PNG"
    )
    panorama.seek(0)

    response = client.post(
        "/api/panorama/analyze",
        files={"file": ("failed_room.png", panorama, "image/png")},
        data={"room_height_m": "2.6"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Panorama analysis failed."
    assert "C:\\private\\weights" not in response.text
    assert list(tmp_path.iterdir()) == []


def test_reconstruction_failure_removes_published_face_diagnostics(
    monkeypatch, tmp_path
) -> None:
    def publish_fake_diagnostics(
        views, raw_depth_maps, used_depth_maps, output_dir, *, stride=3
    ):
        output_dir.mkdir(parents=True)
        (output_dir / "partial-marker.txt").write_text(
            "diagnostics published", encoding="utf-8"
        )
        return {"directory": str(output_dir), "faces": {}}

    def fail_reconstruction(*args, **kwargs):
        raise RuntimeError("Simulated reconstruction failure")

    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)
    monkeypatch.setattr(
        routes, "save_face_diagnostics", publish_fake_diagnostics
    )
    monkeypatch.setattr(
        routes, "reconstruct_room_surfaces", fail_reconstruction
    )
    monkeypatch.setattr(
        routes,
        "_analyze_views",
        lambda views: (
            [],
            {
                direction: np.full(
                    (view.height, view.width), 2.0, dtype=np.float32
                )
                for direction, view in views.items()
            },
        ),
    )

    panorama = BytesIO()
    Image.new("RGB", (720, 360), color=(180, 170, 160)).save(
        panorama, format="PNG"
    )
    panorama.seek(0)

    response = client.post(
        "/api/panorama/analyze",
        files={"file": ("reconstruction_failure.png", panorama, "image/png")},
        data={"room_height_m": "2.6"},
    )

    assert response.status_code == 500
    assert "Panorama analysis failed" in response.json()["detail"]
    assert list(tmp_path.rglob("*")) == []


def test_mesh_write_failure_removes_all_panorama_artifacts(
    monkeypatch, tmp_path
) -> None:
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

    def publish_fake_diagnostics(
        views, raw_depth_maps, used_depth_maps, output_dir, *, stride=3
    ):
        output_dir.mkdir(parents=True)
        (output_dir / "diagnostics-marker.txt").write_text(
            "published", encoding="utf-8"
        )
        return {"directory": str(output_dir), "faces": {}}

    def fail_mesh_write(points, colors, triangles, output_path):
        output_path.write_bytes(b"partial mesh")
        raise OSError("Simulated mesh disk-write failure")

    monkeypatch.setattr(routes, "_analyze_views", fake_models)
    monkeypatch.setattr(
        routes, "save_face_diagnostics", publish_fake_diagnostics
    )
    monkeypatch.setattr(routes, "save_mesh_ply", fail_mesh_write)
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)

    panorama = BytesIO()
    Image.new("RGB", (720, 360), color=(180, 170, 160)).save(
        panorama, format="PNG"
    )
    panorama.seek(0)

    response = client.post(
        "/api/panorama/analyze",
        files={"file": ("mesh_write_failure.png", panorama, "image/png")},
        data={"room_height_m": "2.6"},
    )

    assert response.status_code == 500
    assert "Panorama analysis failed" in response.json()["detail"]
    assert list(tmp_path.rglob("*")) == []


def test_panorama_cancellation_removes_all_partial_artifacts(
    monkeypatch, tmp_path
) -> None:
    directions = ("front", "right", "back", "left", "up", "down")

    def fake_models(views):
        depths = {
            direction: np.full((view.height, view.width), 2.0, dtype=np.float32)
            for direction, view in views.items()
        }
        faces = [
            routes.PanoramaAnalysisFace(
                direction=direction,
                width=view.width,
                height=view.height,
                annotated_image_base64="",
                depth_image_base64="",
                detections=[],
                min_depth_m=2.0,
                max_depth_m=2.0,
            )
            for direction, view in views.items()
        ]
        return faces, depths

    def fake_constraints(depths, **kwargs):
        return depths, {
            "vertical_depth_scale_factors": {
                direction: 1.0 for direction in directions
            }
        }

    def publish_fake_diagnostics(
        views, raw_depth_maps, used_depth_maps, output_dir, *, stride=3
    ):
        output_dir.mkdir(parents=True)
        (output_dir / "diagnostics-marker.txt").write_text(
            "published", encoding="utf-8"
        )
        return {"directory": str(output_dir), "faces": {}}

    points = np.zeros((3, 3), dtype=np.float32)
    colors = np.zeros((3, 3), dtype=np.uint8)
    triangles = np.array([[0, 1, 2]], dtype=np.int32)
    fake_reconstruction = {
        "mesh": (points, colors, triangles, 0),
        "point_cloud": (points, colors, points.copy()),
        "preview_mesh": (points, colors, triangles, 0),
        "diagnostics": {},
    }

    def cancel_during_mesh_write(points, colors, triangles, output_path):
        output_path.write_bytes(b"partial mesh")
        raise asyncio.CancelledError()

    monkeypatch.setattr(routes, "_analyze_views", fake_models)
    monkeypatch.setattr(routes, "constrain_depth_maps_to_room", fake_constraints)
    monkeypatch.setattr(routes, "save_face_diagnostics", publish_fake_diagnostics)
    monkeypatch.setattr(routes, "diagnose_vertical_wall_planes", lambda *args: {})
    monkeypatch.setattr(
        routes,
        "reconstruct_room_surfaces",
        lambda *args, **kwargs: fake_reconstruction,
    )
    monkeypatch.setattr(routes, "save_mesh_ply", cancel_during_mesh_write)
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)

    panorama = BytesIO()
    Image.new("RGB", (720, 360), color=(180, 170, 160)).save(
        panorama, format="PNG"
    )
    panorama.seek(0)

    with pytest.raises((asyncio.CancelledError, CancelledError)):
        client.post(
            "/api/panorama/analyze",
            files={"file": ("cancelled_room.png", panorama, "image/png")},
            data={"room_height_m": "2.6"},
        )

    assert list(tmp_path.rglob("*")) == []


def test_diagnostics_archive_failure_removes_all_panorama_artifacts(
    monkeypatch, tmp_path
) -> None:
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

    def fail_archive(diagnostic_dir, archive_path, *args, **kwargs):
        archive_path.write_bytes(b"partial archive")
        raise OSError("Simulated diagnostics archive failure")

    monkeypatch.setattr(routes, "_analyze_views", fake_models)
    monkeypatch.setattr(routes, "_write_depth_diagnostics_archive", fail_archive)
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)
    panorama = BytesIO()
    Image.new("RGB", (720, 360), color=(180, 170, 160)).save(panorama, format="PNG")
    panorama.seek(0)

    response = client.post(
        "/api/panorama/analyze",
        files={"file": ("archive_failure.png", panorama, "image/png")},
        data={"room_height_m": "2.6"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Panorama analysis failed."
    assert list(tmp_path.rglob("*")) == []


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

    captured_depth_maps = {}

    def capture_raw_depth_maps(views):
        faces, depths = fake_models(views)
        captured_depth_maps["raw"] = {
            key: value.copy() for key, value in depths.items()
        }
        return faces, depths
    original_constrain = routes.constrain_depth_maps_to_room
    original_reconstruct = routes.reconstruct_room_surfaces

    def capture_constrained_depth_maps(depth_maps, **kwargs):
        corrected, diagnostics = original_constrain(depth_maps, **kwargs)
        captured_depth_maps["constrained"] = {
            direction: depth.copy()
            for direction, depth in corrected.items()
        }
        return corrected, diagnostics

    def capture_reconstruction_inputs(
        views,
        depth_maps,
        detections_by_direction,
        **kwargs,
    ):
        captured_depth_maps["reconstruction"] = {
            direction: depth.copy()
            for direction, depth in depth_maps.items()
        }
        return original_reconstruct(
            views,
            depth_maps,
            detections_by_direction,
            **kwargs,
        )

    monkeypatch.setattr(routes, "_analyze_views", capture_raw_depth_maps)
    monkeypatch.setattr(
        routes,
        "constrain_depth_maps_to_room",
        capture_constrained_depth_maps,
    )
    monkeypatch.setattr(
        routes,
        "reconstruct_room_surfaces",
        capture_reconstruction_inputs,
    )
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
    directions = {"front", "right", "back", "left", "up", "down"}
    factors = body["depth_scale_factors"]
    diagnostics = body["room_layout_diagnostics"]

    assert set(factors) == directions
    assert set(diagnostics["vertical_depth_scale_factors"]) == directions
    assert factors == diagnostics["vertical_depth_scale_factors"]
    assert all(np.isfinite(value) and value > 0 for value in factors.values())

    assert set(captured_depth_maps) == {"raw", "constrained", "reconstruction"}
    assert set(captured_depth_maps["constrained"]) == directions
    assert set(captured_depth_maps["reconstruction"]) == directions

    for direction in directions:
        np.testing.assert_array_equal(
            captured_depth_maps["reconstruction"][direction],
            captured_depth_maps["constrained"][direction],
            err_msg=f"{direction} depth map changed before reconstruction",
        )

    assert {plane["label"] for plane in shell["planes"]} == {"floor", "ceiling", "wall"}
    assert (tmp_path / body["surface_mesh_filename"]).is_file()
    assert (tmp_path / body["point_cloud_filename"]).is_file()
    diagnostics_url = body["diagnostics_url"]
    artifact_id = diagnostics_url.rsplit("/", 1)[-1]
    archive_response = client.get(diagnostics_url)
    assert archive_response.status_code == 200
    assert archive_response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(BytesIO(archive_response.content)) as archive:
        expected_members = {
            f"{direction}_depth_{suffix}_m.npy"
            for direction in directions
            for suffix in ("raw", "used")
        } | {"manifest.json"}
        assert set(archive.namelist()) == expected_members
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["directions"] == [
            "front", "right", "back", "left", "up", "down"
        ]
        assert manifest["room_height_prior_m"] == 2.6
        assert manifest["faces"]["front"] == {"width": 512, "height": 512}
        assert str(tmp_path) not in archive.read("manifest.json").decode()
        for direction in directions:
            raw = np.load(BytesIO(archive.read(f"{direction}_depth_raw_m.npy")))
            used = np.load(BytesIO(archive.read(f"{direction}_depth_used_m.npy")))
            assert raw.dtype == np.float32
            assert used.dtype == np.float32
            np.testing.assert_array_equal(raw, captured_depth_maps["raw"][direction])
            np.testing.assert_array_equal(used, captured_depth_maps["constrained"][direction])
    assert (tmp_path / f"{artifact_id}_depth_diagnostics.zip").is_file()


@pytest.mark.parametrize(
    "filename",
    [
        "..\\\\outside.ply",
        "nested\\\\outside.ply",
        "invalid.txt",
        "cloud.ply.exe",
    ],
)
def test_pointcloud_download_rejects_invalid_filenames(
    monkeypatch, tmp_path, filename
) -> None:
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)

    response = client.get(f"/api/pointcloud/{filename}")

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid point-cloud filename."


@pytest.mark.parametrize(
    "path",
    [
        "/api/pointcloud/../outside.ply",
        "/api/pointcloud/nested/outside.ply",
    ],
)
def test_pointcloud_download_rejects_multi_segment_paths(path) -> None:
    response = client.get(path)

    assert response.status_code == 404


def test_pointcloud_download_returns_404_for_missing_file(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)

    response = client.get("/api/pointcloud/missing.ply")

    assert response.status_code == 404
    assert response.json()["detail"] == "Point-cloud file was not found."


def test_pointcloud_download_returns_ply_file(
    monkeypatch, tmp_path
) -> None:
    filename = "room_surface_mesh.ply"
    payload = b"ply\nformat ascii 1.0\nelement vertex 0\nend_header\n"
    (tmp_path / filename).write_bytes(payload)
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)

    response = client.get(f"/api/pointcloud/{filename}")

    assert response.status_code == 200
    assert response.content == payload
    assert response.headers["content-type"] == "application/octet-stream"
    assert filename in response.headers["content-disposition"]


@pytest.mark.parametrize("artifact_id", ["g" * 32, "A" * 32, "short"])
def test_diagnostics_download_rejects_invalid_ids(artifact_id):
    response = client.get(f"/api/diagnostics/{artifact_id}")
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid diagnostics identifier."


def test_diagnostics_download_returns_404_for_missing_archive(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)
    response = client.get(f"/api/diagnostics/{'a' * 32}")
    assert response.status_code == 404


def test_diagnostics_archive_preserves_nan_depth_values(tmp_path):
    diagnostic_dir = tmp_path / "face_diagnostics"
    diagnostic_dir.mkdir()
    views = {}
    maps = {}
    for direction in ("front", "right", "back", "left", "up", "down"):
        views[direction] = Image.new("RGB", (2, 2))
        values = np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float32)
        np.save(diagnostic_dir / f"{direction}_depth_raw_m.npy", values)
        np.save(diagnostic_dir / f"{direction}_depth_used_m.npy", values)
        maps[direction] = 1.0
    archive_path = tmp_path / "depth.zip"
    routes._write_depth_diagnostics_archive(
        diagnostic_dir, archive_path, views, 2.6, maps, {}
    )
    with zipfile.ZipFile(archive_path) as archive:
        restored = np.load(BytesIO(archive.read("front_depth_raw_m.npy")))
    assert np.isnan(restored[0, 1])
    assert restored.dtype == np.float32


@pytest.mark.parametrize(
    "room_height",
    ["1.9", "5.1", "not-a-number"],
)
def test_panorama_analyze_rejects_invalid_room_height_before_processing(
    monkeypatch, tmp_path, room_height
) -> None:
    def unexpected_model_call(views):
        raise AssertionError("Panorama processing must not start for invalid input")

    monkeypatch.setattr(routes, "_analyze_views", unexpected_model_call)
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)

    panorama = BytesIO()
    Image.new("RGB", (720, 360), color=(180, 170, 160)).save(
        panorama, format="PNG"
    )
    panorama.seek(0)

    response = client.post(
        "/api/panorama/analyze",
        files={"file": ("invalid_height.png", panorama, "image/png")},
        data={"room_height_m": room_height},
    )

    assert response.status_code == 422
    assert response.json()["detail"]
    assert list(tmp_path.iterdir()) == []

def test_rejects_decompression_bomb_warning(monkeypatch) -> None:
    image_data = _image_bytes().getvalue()
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)

    with pytest.raises(InvalidUploadError):
        routes._decode_uploaded_image(image_data, "image/png")


def test_analyze_stream_read_failure_returns_500_and_leaves_no_artifacts(
    monkeypatch, tmp_path
) -> None:
    uploads_dir, outputs_dir = _isolate_upload_storage(monkeypatch, tmp_path)

    async def fail_upload_read(file):
        raise OSError("Simulated upload stream read failure")

    monkeypatch.setattr(routes, "_read_upload", fail_upload_read)

    response = client.post(
        "/api/analyze",
        files={"file": ("endpoint_read_failure.png", b"valid-looking-upload", "image/png")},
    )

    assert response.status_code == 500
    assert "YOLO processing failed" in response.json()["detail"]
    assert list(uploads_dir.iterdir()) == []
    assert list(outputs_dir.iterdir()) == []


def test_upload_is_closed_when_stream_read_fails() -> None:
    class FailingReadStream(BytesIO):
        def read(self, size=-1):
            raise OSError("Simulated upload stream read failure")

    stream = FailingReadStream(b"valid-looking-upload")
    upload = UploadFile(
        file=stream,
        filename="read_failure.png",
        headers=Headers({"content-type": "image/png"}),
    )

    with pytest.raises(OSError, match="Simulated upload stream read failure"):
        asyncio.run(routes._read_upload(upload))

    assert stream.closed
    assert upload.file.closed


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

def test_unexpected_image_analysis_exception_returns_sanitized_500(
    monkeypatch, tmp_path
) -> None:
    uploads_dir, outputs_dir = _isolate_upload_storage(monkeypatch, tmp_path)

    def fail_detection(image):
        raise TypeError("Simulated unexpected detection failure")

    monkeypatch.setattr(routes, "detect_image", fail_detection)

    test_client = TestClient(app, raise_server_exceptions=False)
    response = test_client.post(
        "/api/analyze",
        files={"file": ("unexpected_detection.png", _image_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "YOLO processing failed."
    assert list(uploads_dir.iterdir()) == []
    assert list(outputs_dir.iterdir()) == []


def test_unexpected_panorama_analysis_exception_returns_sanitized_500(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)

    def fail_projection(image):
        raise TypeError("Simulated unexpected panorama failure")

    monkeypatch.setattr(routes, "project_equirectangular", fail_projection)

    panorama = BytesIO()
    Image.new("RGB", (720, 360), color=(180, 170, 160)).save(
        panorama, format="PNG"
    )
    panorama.seek(0)

    test_client = TestClient(app, raise_server_exceptions=False)
    response = test_client.post(
        "/api/panorama/analyze",
        files={"file": ("unexpected_panorama.png", panorama, "image/png")},
        data={"room_height_m": "2.6"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Panorama analysis failed."
    assert list(tmp_path.iterdir()) == []
