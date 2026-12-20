import math

import cv2
import numpy as np
import pytest

from app.hifi.projection import (
    analysis_face_size, cube_view, look_view, project_cube, render_view, sample_erp, view_to_erp,
)
from app.hifi.sphere import (
    detect_coverage, dirs_to_lonlat, erp_grid, lonlat_to_dirs, planar_to_radial, radial_to_planar,
)


def lonlat_image(w, h, coverage=None):
    lon, lat = erp_grid(w, h, coverage)
    return np.stack((lon, lat), -1).astype(np.float32)


def test_face_size_follows_source():
    assert analysis_face_size(2047) == 652
    assert analysis_face_size(8192) == 2048  # capped for analysis
    assert analysis_face_size(512) == 163


def test_coverage_detects_non_2_to_1():
    cov = detect_coverage(2047, 708)
    assert cov.v_fov_deg == pytest.approx(124.514, abs=1e-3)
    assert not cov.is_full
    assert detect_coverage(8192, 4096).is_full
    assert detect_coverage(8192, 4095).is_full


def test_lonlat_dirs_round_trip():
    lon, lat = erp_grid(64, 32)
    back_lon, back_lat = dirs_to_lonlat(lonlat_to_dirs(lon, lat))
    np.testing.assert_allclose(back_lon, lon, atol=1e-12)
    np.testing.assert_allclose(back_lat, lat, atol=1e-12)


@pytest.mark.parametrize("w,h", [(256, 128), (2047, 708)])
def test_sampling_returns_pixel_centre_coordinates(w, h):
    cov = detect_coverage(w, h)
    src = lonlat_image(w, h, cov)
    lon, lat = erp_grid(w, h, cov)
    sampled, observed = sample_erp(src, cov, lonlat_to_dirs(lon, lat), cv2.INTER_LINEAR)
    assert observed.all()
    np.testing.assert_allclose(sampled[..., 1], lat, atol=1e-5)
    inner = slice(2, -2)
    np.testing.assert_allclose(sampled[:, inner, 0], lon[:, inner], atol=1e-5)


def test_cube_face_centre_and_wrap():
    cov = detect_coverage(512, 256)
    src = lonlat_image(512, 256)
    faces = project_cube(src, cov, size=65, interpolation=cv2.INTER_LINEAR)
    centre = 32
    assert faces["front"][0][centre, centre, 0] == pytest.approx(0, abs=0.01)
    assert faces["right"][0][centre, centre, 0] == pytest.approx(math.pi / 2, abs=0.01)
    assert faces["up"][0][centre, centre, 1] == pytest.approx(math.pi / 2, abs=0.02)
    assert faces["down"][0][centre, centre, 1] == pytest.approx(-math.pi / 2, abs=0.02)
    # back face straddles the ±180° seam: a periodic signal must stay continuous there
    lon, _ = erp_grid(512, 256)
    periodic = np.stack((np.sin(lon), np.cos(lon)), -1).astype(np.float32)
    back = project_cube(periodic, cov, size=65, interpolation=cv2.INTER_LINEAR)["back"][0]
    assert back[centre, centre, 1] == pytest.approx(-1, abs=1e-3)
    assert np.abs(np.diff(back[centre, :, 0])).max() < 0.06


def test_zenith_does_not_blend_nadir():
    cov = detect_coverage(256, 128)
    src = np.zeros((128, 256, 3), np.uint8)
    src[:64] = 255  # upper hemisphere white, lower black
    img, _ = render_view(src, cov, cube_view("up", 33), cv2.INTER_LINEAR)
    assert img.min() > 250


def test_partial_coverage_masks_poles():
    cov = detect_coverage(2047, 708)
    src = np.full((708, 2047, 3), 200, np.uint8)
    img, observed = render_view(src, cov, cube_view("down", 64))
    assert not observed[32, 32]          # nadir not captured
    img, observed = render_view(src, cov, cube_view("front", 64))
    assert observed[32, 32]


def test_seam_continuity_between_adjacent_faces():
    """The last column of front and the first column of right look along almost the same rays."""
    cov = detect_coverage(1024, 512)
    src = lonlat_image(1024, 512)
    faces = project_cube(src, cov, size=128, interpolation=cv2.INTER_LINEAR)
    a = faces["front"][0][:, -1, :]
    b = faces["right"][0][:, 0, :]
    assert np.max(np.abs(a - b)) < 2 * (math.pi / 2) / 128 + 1e-3


@pytest.mark.parametrize("fov", [90.0, 105.0])
def test_radial_conversion_round_trip(fov):
    rng = np.random.default_rng(0)
    z = rng.uniform(0.5, 10, (31, 31))
    r = planar_to_radial(z, fov)
    assert r[15, 15] == pytest.approx(z[15, 15])
    assert np.all(r >= z - 1e-12)
    np.testing.assert_allclose(radial_to_planar(r, fov), z, rtol=1e-12)
    t = math.tan(math.radians(fov) / 2)
    x = (2 * 0.5 / 31 - 1) * t
    assert r[0, 0] == pytest.approx(z[0, 0] * math.sqrt(1 + 2 * x * x))


def test_view_to_erp_inverts_render():
    cov = detect_coverage(360, 180)
    src = lonlat_image(360, 180)[..., 1].copy()
    view = look_view(30, 10, 100, 96)
    rendered, _ = render_view(src, cov, view, cv2.INTER_LINEAR)
    back, seen = view_to_erp(rendered, view, 360, 180)
    lon, lat = erp_grid(360, 180)
    ok = seen & np.isfinite(back)
    assert ok.sum() > 1000
    assert np.nanmax(np.abs(back[ok] - lat[ok])) < 0.02


def test_precomputed_coordinates_support_multiple_fields():
    from app.hifi.projection import look_view, sample_projected, view_to_erp
    from app.hifi.sphere import erp_grid, lonlat_to_dirs

    view = look_view(175, 32, 105, 64)
    coords = view.project(lonlat_to_dirs(*erp_grid(128, 64)))
    originals = [a.copy() for a in coords]
    for field in np.random.default_rng(7).random((2, 64, 64)):
        sampled, seen = sample_projected(field, view, *coords)
        expected, mask = view_to_erp(field, view, 128, 64)
        np.testing.assert_array_equal(sampled, expected)
        np.testing.assert_array_equal(seen, mask)
    for before, after in zip(originals, coords):
        np.testing.assert_array_equal(before, after)
