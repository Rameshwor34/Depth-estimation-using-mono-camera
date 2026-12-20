import numpy as np

from app.hifi.objects import background_layer, nadir_mask, refine_objects
from app.hifi.sphere import detect_coverage, erp_grid


def test_background_layer_covers_object_and_lies_behind_it():
    cov = detect_coverage(512, 256)
    lon, lat = erp_grid(256, 128)
    r = np.full((128, 256), 4.0)
    obj = (np.abs(lon) < 0.15) & (np.abs(lat + 0.2) < 0.15)
    r[obj] = 2.0
    rgb = np.full((256, 512, 3), 100, np.uint8)
    r_bg, tex, info = background_layer(r, rgb, cov, reach_px=8)
    assert info["layer_pixels"] > 0.5 * obj.sum()
    inside = obj & np.isfinite(r_bg)
    assert np.allclose(r_bg[inside], 4.0, rtol=0.02)       # surface continued behind the object
    assert not np.isfinite(r_bg[~obj & (np.abs(lon) > 1)]).any()


def test_nadir_tripod_is_detected_and_inpainted():
    cov = detect_coverage(1024, 512)
    lon, lat = erp_grid(1024, 512)
    rgb = np.full((512, 1024, 3), 170, np.uint8)
    rgb[(np.sin(lon * 40) > 0) & (lat < -0.6)] = 140      # textured floor
    rgb[lat < -np.radians(84)] = 10                       # dark tripod patch
    out, info = nadir_mask(rgb, cov)
    assert info["nadir"] == "inpainted"
    assert out[lat < -np.radians(88)].mean() > 100


def test_object_refinement_rejects_inconsistent_crops():
    cov = detect_coverage(512, 256)
    q = np.full((128, 256), 0.25)
    rgb = np.full((256, 512, 3), 90, np.uint8)
    wild = lambda fov: (lambda img: np.random.default_rng(0).uniform(0.5, 9, img.shape[:2]))  # noqa: E731
    out, info = refine_objects(q, rgb, cov, wild, [{"label": "chair", "confidence": 0.9, "lon": 0, "lat": -10, "size_deg": 20}], size=64)
    assert info["objects_refined"] == 0 and np.allclose(out, q)


def test_background_layer_fills_cut_strips_with_original_pixels():
    from app.hifi.objects import observed_cover
    cov = detect_coverage(512, 256)
    r = np.full((128, 256), 4.0)
    rgb = (np.random.default_rng(1).random((256, 512, 3)) * 255).astype(np.uint8)
    # observed surface everywhere except a vertical strip (a cut at a silhouette)
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float32)
    full = observed_cover(uv, np.array([[0, 1, 2], [1, 3, 2]]), 512, 256)
    assert full.mean() > 0.99
    cover = full.copy(); cover[:, 200:212] = False
    r_bg, tex, info = background_layer(r, rgb, cov, tex_width=512, cover=cover)
    assert info["hole_pixels"] > 0 and np.isfinite(r_bg[:, 100:106]).all()
    assert np.array_equal(tex[:, 200:212], rgb[:, 200:212])     # seen from the capture point: the photo


def test_background_wraps_at_longitude_but_not_latitude():
    cov = detect_coverage(256, 128)
    r = np.full((128, 256), 2.0)
    r[:60, -20:] = 5
    rgb = np.full((128, 256, 3), 120, np.uint8)
    bg, _, _ = background_layer(r, rgb, cov, tex_width=256)
    shifted, _, _ = background_layer(np.roll(r, 64, 1), rgb, cov, tex_width=256)
    np.testing.assert_allclose(bg, np.roll(shifted, -64, 1), equal_nan=True)
    assert np.isclose(bg[30, 0], 5)
    assert np.isnan(bg[-1]).all()


def test_polar_gap_has_mesh_support_across_seam():
    from app.hifi.mesh import build_sphere_mesh
    from app.hifi.objects import observed_cover

    cov = detect_coverage(256, 128)
    r = np.full((128, 256), 3.0)
    rgb = np.full((128, 256, 3), 120, np.uint8)
    cover = np.ones_like(r, bool)
    cover[6:11, 1] = False
    bg, _, _ = background_layer(r, rgb, cov, tex_width=256, cover=cover)
    mesh = build_sphere_mesh(bg, cov)
    recovered = observed_cover(mesh.uv, mesh.triangles, 256, 128)
    assert recovered[~cover].all()
    assert np.isnan(bg[64]).all()


def test_object_fit_cannot_send_vertices_behind_camera(monkeypatch):
    from app.hifi import objects

    depth = np.tile(np.linspace(0.2, 0.4, 64), (64, 1))
    calls = []

    def projected(channels, view, width, height, coverage):
        calls.append(channels.shape)
        prediction = depth + 1.0
        prediction[24:40, 24:40] = 0.1
        ring = np.ones_like(depth)
        ring[16:48, 16:48] = 0
        return np.dstack((prediction, 1 - ring, ring)), np.ones_like(depth, bool)

    monkeypatch.setattr(objects, "view_to_erp", projected)
    obj = dict(label="chair", confidence=0.9, lon=0, lat=0, size_deg=25)
    output, info = refine_objects(depth, np.zeros((128, 256, 3), np.uint8), detect_coverage(256, 128),
                                  lambda fov: lambda img: np.ones(img.shape[:2]), [obj], size=64)
    assert calls == [(64, 64, 3)]
    assert info["objects_refined"] == 1
    np.testing.assert_allclose(output, depth)
