import numpy as np

from app.hifi.glb import read_glb_json
from app.hifi.pipeline import run_hifi


def fake_depth(img):
    h, w = img.shape[:2]
    return np.full((h, w), 3.0, np.float32)


def test_run_hifi_cube_mode_writes_textured_glb_and_ply(tmp_path):
    rng = np.random.default_rng(0)
    rgb = (rng.random((256, 512, 3)) * 255).astype(np.uint8)
    res = run_hifi(rgb, tmp_path, "synthetic", fake_depth, quality="high", depth_mode="cube")
    assert res.glb_path.exists() and res.ply_path.exists()
    js = read_glb_json(res.glb_path)
    assert js["nodes"][0]["name"] == "observed"
    assert all("baseColorTexture" in m["pbrMetallicRoughness"] for m in js["materials"])
    assert res.stats["mesh"]["kept_triangles"] > 100_000
    assert res.stats["mesh"]["cut"]["cut_triangles"] == 0      # a box room has no discontinuities to cut
    assert set(res.timings) >= {"input", "depth", "mesh", "texture", "export"}
    assert np.isfinite(res.range_erp).mean() > 0.99


def test_non_2_to_1_input_keeps_coverage(tmp_path):
    rgb = np.zeros((177, 512, 3), np.uint8)
    res = run_hifi(rgb, tmp_path, "crop", fake_depth, quality="high", depth_mode="cube", write_ply=False)
    assert abs(res.stats["input"]["v_fov_deg"] - 360 * 177 / 512) < 1e-6
    assert res.range_erp.shape[0] < res.range_erp.shape[1] / 2


def test_run_hifi_fused_mode_reports_consistency(tmp_path):
    rgb = np.full((256, 512, 3), 90, np.uint8)
    res = run_hifi(rgb, tmp_path, "fused", fake_depth, quality="high", depth_mode="fused", write_ply=False)
    depth = res.stats["depth"]
    assert depth["mode"] == "fused" and depth["views"] == 18
    assert depth["consistency"]["median"] is not None
    assert np.isfinite(res.range_erp).mean() > 0.99


def test_background_layer_node_fills_silhouette_behind_near_object():
    from app.hifi.inputs import prepare
    from app.hifi.pipeline import background_primitives
    from app.hifi.sphere import erp_grid

    pano = prepare(np.full((256, 512, 3), 120, np.uint8))
    lon, lat = erp_grid(512, 256)
    r = np.full((256, 512), 4.0, np.float32)
    r[(np.abs(lon) < 0.2) & (np.abs(lat) < 0.2)] = 1.5          # a near object in front of the wall
    prims, info = background_primitives(r, pano, 2048)
    assert info["enabled"] and info["triangles"] > 0 and prims
    radii = np.concatenate([np.linalg.norm(p.positions[p.indices.reshape(-1)], axis=1) for p in prims])
    assert np.isfinite(radii).all() and radii.min() > 3.5     # the layer lies behind the object, at wall depth
    flat = np.full((256, 512), 4.0, np.float32)
    assert background_primitives(flat, pano, 2048)[0] == []    # no edges, no layer
