import cv2
import numpy as np
import pytest

from app.hifi.adaptive import adaptive_range
from app.hifi.objects import observed_cover


def test_texture_cannot_create_geometry():
    rgb = np.random.default_rng(8).integers(0, 256, (40, 80, 3), dtype=np.uint8)
    depth, info = adaptive_range(np.full((20, 40), .25), rgb, 80, 40)
    np.testing.assert_allclose(depth, 4, atol=1e-5)
    assert info["adjusted_fraction"] == 0


def test_periodic_and_scale_equivariant():
    rng = np.random.default_rng(23)
    q = rng.uniform(.25, 1, (20, 40)).astype(np.float32)
    rgb = rng.integers(0, 256, (40, 80, 3), dtype=np.uint8)
    base, _ = adaptive_range(q, rgb, 80, 40)
    shifted, _ = adaptive_range(2 * np.roll(q, 4, 1), np.roll(rgb, 8, 1), 80, 40)
    np.testing.assert_allclose(np.roll(base, 8, 1), shifted * 2, rtol=2e-5)


def test_preserve_unknown_rays_and_no_pole_wrap():
    q = np.ones((16, 32), np.float32)
    q[:2] = 3
    q[6, 4:7] = [0, np.nan, np.inf]
    rgb = np.zeros((16, 32, 3), np.uint8)
    depth, _ = adaptive_range(q, rgb, 32, 16)
    np.testing.assert_array_equal(np.isnan(depth), ~np.isfinite(q) | (q <= 0))
    np.testing.assert_allclose(depth[-1], 1)
    with pytest.raises(ValueError):
        adaptive_range(np.full_like(q, np.nan), rgb, 32, 16)


def test_mask_matches_reference():
    rng = np.random.default_rng(42)
    uv = rng.random((64, 2)).astype(np.float32)
    faces = rng.integers(0, 64, (128, 3), dtype=np.uint32)
    expected = np.zeros((50, 100), np.uint8)
    points = np.round(uv[faces] * np.array([100, 50]) * 16).astype(np.int32)
    cv2.fillPoly(expected, list(points), 1, lineType=cv2.LINE_8, shift=4)
    np.testing.assert_array_equal(observed_cover(uv, faces, 100, 50), expected)



def test_downsampled_background_keeps_polar_caps():
    from app.hifi.mesh import build_sphere_mesh
    from app.hifi.sphere import ErpCoverage
    from app.hifi.texture import textured_primitives

    cov = ErpCoverage(512, 256)
    mesh = build_sphere_mesh(np.ones((64, 128)), cov, rows=32, ring_width=64)
    atlas = np.zeros((128, 256, 3), np.uint8)
    _, info = textured_primitives(mesh, np.ones(len(mesh.triangles), bool),
                                  atlas, 256, name="inpainted", coverage=cov)
    assert "cap_top" in info and "cap_bottom" in info


def test_boundary_fusion_preserves_global_scale_and_accepts_local_edges():
    from app.hifi.adaptive import boundary_fusion

    prior = np.full((16, 32), 3, np.float32)
    local = np.full_like(prior, 3.5)
    local[:, 15:17] = 1.5
    local[0, 0] = np.nan
    result = boundary_fusion(prior, local)
    assert result[0, 0] == 3
    np.testing.assert_allclose(result[:, 5], 3, atol=1e-6)
    assert (result[:, 15] < 2.5).all()


@pytest.mark.parametrize("mode", ["adaptive", "boundary", "hybrid", "anchored", "detail", "fine"])
def test_experimental_export(tmp_path, monkeypatch, mode):
    from dataclasses import replace
    from app.hifi import config, depth_models, pipeline
    from app.hifi.glb import read_glb_json

    monkeypatch.setitem(config.SETTINGS, "high", replace(
        config.SETTINGS["high"], geometry_width=128, depth_input_px=56))
    monkeypatch.setenv("DEPTHROOM_GLOBAL_MODEL", "dap")
    monkeypatch.setenv("DEPTHROOM_HIFI_CLEANUP", "0")
    monkeypatch.setattr(depth_models, "dap_range_erp",
                        lambda rgb, coverage: np.full((32, 64), 3, np.float32))

    def tangent(rgb):
        assert mode in ("boundary", "hybrid", "anchored", "detail", "fine")
        return np.full(rgb.shape[:2], 3, np.float32)

    result = pipeline.run_hifi(np.zeros((128, 256, 3), np.uint8), tmp_path,
                               mode, tangent, "high", mode, write_ply=False)
    assert result.stats["depth"]["mode"] == mode
    assert np.isfinite(result.range_erp).all()
    assert read_glb_json(result.glb_path)["nodes"][0]["name"] == "observed"


def test_hybrid_partial_coverage_and_sparse_support():
    from app.hifi.adaptive import hybrid_range
    from app.hifi.sphere import ErpCoverage

    rgb = np.full((64, 256, 3), 80, np.uint8)
    prior = np.full((32, 128), .5, np.float32)
    depth, info = hybrid_range(rgb, ErpCoverage(256, 64, 90), prior,
                               lambda image: np.full(image.shape[:2], 2, np.float32),
                               128, 32, 56, 105)
    assert 0 < info["views"] <= 8
    assert depth.shape == (32, 128)
    assert np.all(np.isfinite(depth) & (depth > 0))


def test_hybrid_narrow_crop_uses_prior_without_tangents():
    from app.hifi.adaptive import hybrid_range
    from app.hifi.sphere import ErpCoverage

    def unexpected(image):
        pytest.fail("Unobserved views should be skipped")

    depth, info = hybrid_range(np.zeros((8, 256, 3), np.uint8), ErpCoverage(256, 8, 11.25),
                               np.full((4, 128), .25), unexpected, 128, 4, 56, 105)
    assert info["views"] == 0
    np.testing.assert_allclose(depth, 4, atol=1e-5)


def test_guard_band_wraps_without_joining_floor_to_ceiling():
    from app.hifi.objects import background_layer
    from app.hifi.sphere import ErpCoverage

    depth = np.full((32, 64), 3, np.float32)
    depth[1, 0] = 1
    rgb = np.full((32, 64, 3), 100, np.uint8)
    bg, _, info = background_layer(depth, rgb, ErpCoverage(64, 32),
                                    tex_width=64, reach_px=4, guard=2)
    assert info["guard"] == 2
    assert np.isfinite(bg[1, -1])
    assert not np.isfinite(bg[-1]).any()


def test_anchor_limits_drift_without_creating_unsupported_edges():
    from app.hifi.adaptive import anchor_range
    g = np.full((12, 32), 2, np.float32)
    l = np.full_like(g, 3)
    l[:, 12:16] = 7
    anchored = anchor_range(g, l)
    np.testing.assert_allclose(anchored, 2 * np.exp(.006), rtol=1e-6)
    np.testing.assert_allclose(anchor_range(3 * g, 3 * l), 3 * anchored, rtol=1e-6)


def test_anchor_preserves_supported_silhouettes_and_wraps():
    from app.hifi.adaptive import anchor_range
    g = np.full((16, 32), 2, np.float32)
    g[:, :12] = 4
    l = g * 1.1
    anchored = anchor_range(g, l)
    np.testing.assert_allclose(anchored[:, [0, 11, 12, -1]], l[:, [0, 11, 12, -1]])
    assert anchored[8, 24] < 2.02


def test_anchor_missing_depth_and_pole_isolation():
    from app.hifi.adaptive import anchor_range
    g = np.full((16, 32), 2, np.float32)
    g[0] = 4
    l = g * 1.1
    g[4, 2:4] = np.nan
    l[4, 3:5] = 0
    out = anchor_range(g, l)
    assert out[4, 2] == l[4, 2] and out[4, 4] == g[4, 4]
    assert np.isnan(out[4, 3])
    assert np.all(out[-1] < 2.02)


def test_parallax_support_extends_geometry_without_changing_texture():
    from app.hifi.objects import background_layer
    from app.hifi.sphere import ErpCoverage
    depth = np.full((64, 128), 4, np.float32)
    depth[8:20, :10] = 1
    rgb = np.random.default_rng(8).integers(0, 256, (64, 128, 3), dtype=np.uint8)
    args = (depth, rgb, ErpCoverage(128, 64))
    bg, tex, _ = background_layer(*args, tex_width=128, guard=2)
    extended, tex2, info = background_layer(*args, tex_width=128, guard=2, translation=.5)
    assert info["extension_pixels"] > 0
    assert np.isfinite(extended[12, -5]) and not np.isfinite(extended[-1]).any()
    np.testing.assert_array_equal(extended[np.isfinite(bg)], bg[np.isfinite(bg)])
    np.testing.assert_array_equal(tex2, tex)


def test_detail_recovers_thin_edges_and_wraps():
    from app.hifi.adaptive import anchor_range, detail_range
    g = np.full((32, 128), 3, np.float32)
    local = g.copy()
    local[:, -1] = 2
    out = detail_range(g, local)
    assert out[10, -1] < anchor_range(g, local)[10, -1] - .2
    np.testing.assert_allclose(out[:, 20:80], 3, atol=1e-6)
    np.testing.assert_allclose(np.roll(out, 9, axis=1),
                               detail_range(g, np.roll(local, 9, axis=1)), rtol=1e-6)
    np.testing.assert_allclose(detail_range(g * 2, local * 2), 2 * out, rtol=1e-6)


def test_detail_missing_samples_keep_only_valid_surface():
    from app.hifi.adaptive import detail_range
    g = np.full((16, 32), 2, np.float32)
    local = np.full_like(g, 2.3)
    g[0, :2] = np.nan
    local[0, 1:3] = 0
    out = detail_range(g, local)
    assert out[0, 0] == local[0, 0] and np.isnan(out[0, 1])
    assert out[0, 2] == g[0, 2]
    with pytest.raises(ValueError):
        detail_range(g, local[:, :-1])


def test_detail_polar_support_is_confined_to_full_panoramas():
    from app.hifi.objects import background_layer
    from app.hifi.sphere import ErpCoverage
    depth = np.full((64, 128), 3, np.float32)
    rgb = np.zeros((64, 128, 3), np.uint8)
    full = ErpCoverage(128, 64)
    default, tex, _ = background_layer(depth, rgb, full, tex_width=128)
    capped, tex2, _ = background_layer(depth, rgb, full, tex_width=128, polar_support=True)
    assert not np.isfinite(default).any()
    assert np.isfinite(capped[[0, 1, -2, -1]]).all()
    assert np.isnan(capped[2:-2]).all()
    np.testing.assert_array_equal(tex, tex2)
    crop = ErpCoverage(128, 32, 90)
    partial, _, _ = background_layer(depth[:32], rgb[:32], crop, tex_width=128, polar_support=True)
    assert np.isnan(partial).all()


def test_restore_edges_scale_seam_and_locality():
    from app.hifi.adaptive import restore_edges
    cleaned = np.full((32, 128), 3, np.float32)
    ref = cleaned * 2
    np.testing.assert_allclose(restore_edges(cleaned, ref), cleaned, rtol=1e-6)
    ref[:, 0] = 4
    out = restore_edges(cleaned, ref)
    assert out[5, 0] < 3 and out[5, -1] > 3
    np.testing.assert_allclose(out[:, 10:-10], 3, atol=1e-6)
    np.testing.assert_allclose(restore_edges(cleaned * 5, ref * 3), 5 * out, rtol=1e-6)
    np.testing.assert_allclose(restore_edges(cleaned, np.roll(ref, 5, axis=1)),
                               np.roll(out, 5, axis=1), rtol=1e-6)


def test_restore_edges_invalid_samples_and_poles():
    from app.hifi.adaptive import restore_edges
    cleaned = np.full((32, 128), 3, np.float32)
    ref = cleaned * 2
    ref[0] = 1
    ref[1, 3] = np.nan
    ref[4, 4] = 0
    cleaned[2, 4] = np.nan
    out = restore_edges(cleaned, ref)
    assert out[1, 3] == 3 and out[4, 4] == 3 and np.isnan(out[2, 4])
    np.testing.assert_allclose(out[-1], 3, atol=1e-6)
    with pytest.raises(ValueError):
        restore_edges(cleaned, ref[:-1])


def test_paired_statistics_resample_whole_scenes():
    from scripts.adaptive_eval.paired_stats import METRICS, summarize
    rows = [dict(scene=s, method=m, valid_px=100, **dict.fromkeys(METRICS, value))
            for s in ("a", "b") for m, value in (("hybrid", .5), ("detail", .4), ("fine", .75))]
    result = list(summarize(rows, draws=100))
    assert result[0]["low_95"] == result[0]["high_95"] == .25
    assert result[0]["wins"] == 2 and result[-1]["wins"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        list(summarize(rows[:-1]))
    with pytest.raises(ValueError, match="Duplicate"):
        list(summarize(rows + rows[:1]))
    rows[0]["valid_px"] = 99
    with pytest.raises(ValueError, match="Different"):
        list(summarize(rows))


def test_fine_cap_extends_only_background_support():
    from app.hifi.objects import background_layer
    from app.hifi.sphere import ErpCoverage
    depth = np.full((64, 128), 2, np.float32)
    rgb = np.random.default_rng(1).integers(0, 256, (64, 128, 3), dtype=np.uint8)
    args = depth, rgb, ErpCoverage(128, 64)
    base, tex, _ = background_layer(*args, tex_width=128, polar_support=True)
    fine, tex2, _ = background_layer(*args, tex_width=128, polar_support=True, cap_fraction=1 / 32)
    assert np.isnan(base[3]).all() and np.isfinite(fine[3]).all()
    assert np.isfinite(fine[-4]).all() and np.isnan(fine[4:-4]).all()
    np.testing.assert_array_equal(tex, tex2)


def test_coverage_requires_exact_camera_pairs():
    from scripts.adaptive_eval.paired_coverage import compare, offsets
    rows = [dict(scene="room", mode=mode, rays=6 * 512**2, missed_observed=2,
                 missed_combined=0, first_observed_hit_m="",
                 **dict(zip(("x_offset_m", "y_offset_m", "z_offset_m"), pose)))
            for mode in ("detail", "fine") for pose in offsets()]
    assert [r["fully_covered"] for r in compare(rows)] == [19, 19]
    with pytest.raises(ValueError, match="Duplicate"):
        list(compare(rows + rows[:1]))
    with pytest.raises(ValueError, match="Incomplete"):
        list(compare(rows[:-1]))
    rows[-1]["missed_combined"] = 3
    with pytest.raises(ValueError, match="Invalid"):
        list(compare(rows))
