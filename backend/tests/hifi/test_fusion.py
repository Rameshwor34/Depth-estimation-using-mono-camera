import math

import numpy as np
import pytest

from app.hifi.fusion import fuse, poisson_merge, tangent_layout
from app.hifi.projection import View
from app.hifi.sphere import detect_coverage, erp_grid, lonlat_to_dirs


def box_room_range(dirs, half=(3.0, 1.5, 4.0), centre=(0.3, -0.1, 0.2)):
    """Radial distance from the camera to the walls of an axis-aligned box room."""
    c = np.asarray(centre); h = np.asarray(half)
    with np.errstate(divide="ignore"):
        t = np.where(dirs > 0, (c + h) / dirs, (c - h) / dirs)
    t = np.where(np.isfinite(t) & (t > 0), t, np.inf)
    return t.min(-1)


def make_depth_fn(corrupt=None, field=None):
    """Perspective 'model': exact planar depth of the box room, optionally with a
    per-call disparity affine error (simulating per-view scale/shift ambiguity)."""
    calls = {"n": 0}

    def fn(img):
        k = calls["n"]; calls["n"] += 1
        size = img.shape[0]
        view = fn.views[k]
        rays = view.rays()
        r = box_room_range(rays)
        z = r * (rays @ np.asarray(view.forward))
        if corrupt is not None:
            a, b = corrupt[k]
            q = 1 / (r)
            q2 = a * q + b
            if field is not None:          # smooth, non-affine scale error across the view
                yy, xx = np.mgrid[0:size, 0:size] / size
                q2 = q2 * (1 + field[k] * (xx - 0.5) * (yy - 0.3))
            z = z * (q / q2)
        return z
    return fn


def run_fusion(corrupt, grid=1, field=None):
    from app.hifi import fusion as F
    from app.hifi.projection import look_view
    cov = detect_coverage(512, 256)
    centres = tangent_layout(18, 105.0)
    views = [look_view(lon, lat, 105.0, 64) for lon, lat in centres]
    fn = make_depth_fn(corrupt, field)
    fn.views = views
    rgb = np.full((256, 512, 3), 128, np.uint8)
    global_fn = lambda: 1 / box_room_range(lonlat_to_dirs(*erp_grid(128, 64)))
    return cov, fuse(rgb, cov, fn, 256, views=18, fov_deg=105.0, view_size=64, global_fn=global_fn, refine=False,
                     grid=grid)


def truth(cov, w, h):
    return box_room_range(lonlat_to_dirs(*erp_grid(w, h, cov)))


def test_layout_counts():
    assert len(tangent_layout(18)) == 18 and len(tangent_layout(14)) == 14


def test_fusion_exact_inputs_reproduce_room():
    cov, res = run_fusion(None)
    t = truth(cov, *res.range_erp.shape[::-1])
    rel = np.abs(res.range_erp / t - 1)
    assert np.nanmedian(rel) < 0.01
    assert np.nanpercentile(rel, 95) < 0.04


def test_affine_alignment_recovers_synthetic_scale_shift():
    rng = np.random.default_rng(3)
    corrupt = [(rng.uniform(0.7, 1.4), rng.uniform(-0.03, 0.03)) for _ in range(18)]
    cov, res = run_fusion(corrupt)
    # Scale and shift are nearly collinear when a view's disparity range is narrow, so
    # test what matters: over each view's own disparities the recovered map undoes the
    # corruption, i.e. a_i*(a q + b) + b_i ≈ q.
    from app.hifi.projection import look_view
    for (lon, lat), (a_c, b_c), (a_i, b_i) in zip(tangent_layout(18, 105.0), corrupt, res.affine):
        q = 1 / box_room_range(look_view(lon, lat, 105.0, 32).rays())
        a_i, b_i = float(np.ravel(a_i)[0]), float(np.ravel(b_i)[0])
        assert np.max(np.abs(a_i * (a_c * q + b_c) + b_i - q) / q) < 0.01
    t = truth(cov, *res.range_erp.shape[::-1])
    rel = np.abs(res.range_erp / t - 1)
    assert np.nanmedian(rel) < 0.02
    assert res.diagnostics["consistency"]["median"] < 0.02


def test_poisson_merge_wraps_longitude_and_matches_data():
    cov = detect_coverage(128, 64)
    lon, lat = erp_grid(128, 64)
    q = 1 + 0.2 * np.sin(lon) * np.cos(lat)
    gx = np.roll(q, -1, 1) - q
    gy = np.zeros_like(q); gy[:-1] = q[1:] - q[:-1]
    noisy = q + np.random.default_rng(0).normal(0, 0.05, q.shape)
    out, info = poisson_merge(gx, gy, noisy, np.ones_like(q), cov, mu=0.01, iters=2000)
    assert info["relative_residual"] < 1e-4
    assert np.abs(out - q).mean() < 0.01     # gradients clean the data noise
    assert abs(out[:, 0] - out[:, -1]).max() < 0.05   # continuous across ±180°


def test_guided_refine_does_not_copy_painted_texture_into_flat_surfaces():
    from app.hifi.fusion import guided_refine
    rng = np.random.default_rng(1)
    q = np.full((128, 256), 0.25)
    paint = (rng.random((128, 256, 3)) * 255).astype(np.uint8)     # fresco/tiles: strong RGB texture
    out = guided_refine(q, paint)
    assert np.nanmax(np.abs(1 / out - 4.0)) < 1e-6


def test_guided_refine_snaps_depth_edge_to_image_edge():
    from app.hifi.fusion import guided_refine
    q = np.full((64, 128), 0.25)
    q[:, 60:] = 0.5                                  # blurred-ish depth step at column 60
    q[:, 58:62] = np.linspace(0.25, 0.5, 4)
    rgb = np.zeros((64, 128, 3), np.uint8)
    rgb[:, 60:] = 255                                # image edge exactly at column 60
    out = guided_refine(q, rgb, radius=3, eps=1e-4)
    assert abs(out[32, 59] - 0.25) < abs(q[32, 59] - 0.25)   # dark side pulled to the near value
    assert abs(out[32, 60] - 0.5) < abs(q[32, 60] - 0.5)     # bright side pulled to the far value


def test_grid_correction_absorbs_low_frequency_error():
    rng = np.random.default_rng(7)
    corrupt = [(rng.uniform(0.8, 1.25), rng.uniform(-0.02, 0.02)) for _ in range(18)]
    field = rng.uniform(-0.6, 0.6, 18)
    _, single = run_fusion(corrupt, grid=1, field=field)
    _, gridded = run_fusion(corrupt, grid=3, field=field)
    c1 = single.diagnostics["consistency"]; c3 = gridded.diagnostics["consistency"]
    assert c3["median"] < c1["median"] and c3["p95"] < c1["p95"]


def test_partial_coverage_layout_stays_inside_captured_band():
    from app.hifi.fusion import coverage_layout
    cov = detect_coverage(2047, 708)
    centres = coverage_layout(cov, 18, 105.0)
    top = np.degrees(cov.lat_top)
    assert len(centres) >= 14
    assert all(abs(lat) + 105 / 2 - 12 <= top + 1e-6 for _, lat in centres)
