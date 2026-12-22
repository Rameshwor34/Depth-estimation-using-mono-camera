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


@pytest.mark.parametrize("mode", ["adaptive", "boundary"])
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
        assert mode == "boundary"
        return np.full(rgb.shape[:2], 3, np.float32)

    result = pipeline.run_hifi(np.zeros((128, 256, 3), np.uint8), tmp_path,
                               mode, tangent, "high", mode, write_ply=False)
    assert result.stats["depth"]["mode"] == mode
    assert np.isfinite(result.range_erp).all()
    assert read_glb_json(result.glb_path)["nodes"][0]["name"] == "observed"
