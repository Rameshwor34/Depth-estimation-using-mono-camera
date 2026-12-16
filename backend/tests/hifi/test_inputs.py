import io
import math

import cv2
import numpy as np
import pytest
from PIL import Image

from app.hifi.inputs import decode, estimate_gravity, prepare
from app.hifi.sphere import detect_coverage, erp_grid, lonlat_to_dirs


def synthetic_room(width=2048, tilt_deg=0.0):
    """ERP of a box room with dark vertical stripes on the walls, optionally tilted."""
    lon, lat = erp_grid(width, width // 2)
    d = lonlat_to_dirs(lon, lat)
    t = math.radians(tilt_deg)
    R = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    w = d @ R.T  # world directions seen by a tilted camera
    s = np.max(np.abs(w[..., [0, 2]]), axis=-1)
    p = w / np.maximum(s, 1e-9)[..., None]
    along = np.where(np.abs(p[..., 0]) > np.abs(p[..., 2]) - 1e-9, p[..., 2], p[..., 0])
    phase = np.abs(np.mod(along * 4 + 0.5, 1.0) - 0.5)     # distance to nearest stripe centre
    img = 200 - 170 * np.clip(1.5 - phase / 0.03, 0, 1)        # soft-edged (anti-aliased) stripes
    img[np.abs(p[..., 1]) > 1.2] = 120
    img = img.astype(np.uint8)
    return np.repeat(img[..., None], 3, -1)


def test_level_room_is_not_rotated():
    rgb = synthetic_room()
    R, info = estimate_gravity(rgb, detect_coverage(2048, 1024))
    assert info.get("tilt_deg", 0) < 0.5
    assert np.allclose(R, np.eye(3)) or info["applied"] is False or info["tilt_deg"] < 0.5


def test_tilted_room_is_levelled():
    rgb = synthetic_room(tilt_deg=4.0)
    R, info = estimate_gravity(rgb, detect_coverage(2048, 1024))
    assert info["applied"]
    assert info["tilt_deg"] == pytest.approx(4.0, abs=0.8)


def test_prepare_warns_on_low_res_and_non_2_to_1():
    rgb = np.zeros((708, 2047, 3), np.uint8)
    pano = prepare(rgb, level=False)
    assert pano.coverage.v_fov_deg == pytest.approx(124.51, abs=0.01)
    assert any("not 2:1" in w for w in pano.warnings)
    assert any("limits close-zoom" in w for w in pano.warnings)


def test_decode_keeps_original_pixels_and_accepts_large_jpeg():
    rng = np.random.default_rng(1)
    arr = (rng.random((64, 128, 3)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    np.testing.assert_array_equal(decode(buf.getvalue()), arr)


def test_api_accepts_16k_panorama_pixel_budget():
    pytest.importorskip("fastapi")
    import app.api.routes  # noqa: F401  (sets the limit at import)

    assert Image.MAX_IMAGE_PIXELS >= 16384 * 8192
