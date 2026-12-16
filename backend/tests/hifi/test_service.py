import io
import zipfile

import numpy as np
import pytest

from app.hifi.service import analyse


def fake_depth(img):
    h, w = img.shape[:2]
    return np.full((h, w), 2.5, np.float32)


def test_service_fills_every_response_field(tmp_path):
    rng = np.random.default_rng(0)
    rgb = (rng.random((256, 512, 3)) * 255).astype(np.uint8)
    created = []
    out = analyse(rgb, "room.jpg", tmp_path, 2.6, "room", "high", created, depth_fn=fake_depth, detector=None)
    assert len(out["faces"]) == 6
    assert out["faces"][0]["width"] == 163            # min(ceil(512/π), 2048), not a fixed 512
    assert out["textured_mesh_url"].startswith("/api/mesh/") and out["textured_mesh_url"].endswith(".glb")
    assert out["point_cloud_points"] > 1000 and out["surface_mesh_triangles"] > 1000
    assert len(out["surface_mesh_preview"]["i"]) > 100
    assert out["room_layout_diagnostics"]["ceiling_y_m"] is not None
    room = out["hifi_stats"]["room"]
    assert room["applied"] and abs(room["scale"] * room["raw_up_down_height_m"] - 2.6) < 1e-6
    zips = [p for p in created if p.suffix == ".zip"]
    with zipfile.ZipFile(zips[0]) as zf:
        names = zf.namelist()
    assert "manifest.json" in names and "front_depth_room_constrained_m.npy" in names


def test_api_uses_hifi_path_when_quality_high(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from PIL import Image

    import app.api.routes as routes
    from app.main import app

    monkeypatch.setenv("DEPTHROOM_QUALITY", "high")
    monkeypatch.setattr(routes, "OUTPUTS_3D_DIR", tmp_path)
    real = routes.hifi_service.analyse
    monkeypatch.setattr(routes.hifi_service, "analyse",
                        lambda *a, **k: real(*a, **k, depth_fn=fake_depth, detector=None))
    buf = io.BytesIO()
    Image.fromarray(np.full((256, 512, 3), 120, np.uint8)).save(buf, format="JPEG")
    r = TestClient(app).post("/api/panorama/analyze", files={"file": ("p.jpg", buf.getvalue(), "image/jpeg")},
                             data={"room_height_m": "2.6", "scene_mode": "room"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["quality"] == "high" and body["textured_mesh_url"]
    assert {f["direction"] for f in body["faces"]} == {"front", "right", "back", "left", "up", "down"}
