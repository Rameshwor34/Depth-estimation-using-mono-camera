import numpy as np

from app.hifi.cleanup import bilateral_normal_filter, drop_small_components, regularise_planes, remove_spikes
from app.hifi.sphere import detect_coverage, erp_grid, lonlat_to_dirs


def box_range(w=256, h=128, half=(3.0, 1.4, 4.0)):
    lon, lat = erp_grid(w, h)
    d = lonlat_to_dirs(lon, lat)
    with np.errstate(divide="ignore"):
        t = np.abs(np.asarray(half) / d)
    return np.min(np.where(np.isfinite(t), t, np.inf), -1)


def test_spike_removal():
    r = box_range()
    noisy = r.copy(); noisy[40, 100] *= 1.8; noisy[90, 20] *= 0.5
    out, info = remove_spikes(noisy)
    assert info["spikes_replaced"] >= 2
    assert abs(out[40, 100] / r[40, 100] - 1) < 0.05


def test_bilateral_normal_filter_denoises_planes_and_keeps_corners():
    cov = detect_coverage(256, 128)
    r = box_range()
    noisy = r * (1 + np.random.default_rng(0).normal(0, 0.01, r.shape))
    out, _ = bilateral_normal_filter(noisy, cov, iterations=3)
    err_before = np.abs(noisy / r - 1); err_after = np.abs(out / r - 1)
    assert np.median(err_after) < 0.7 * np.median(err_before)


def test_planes_regularised_only_when_planar():
    cov = detect_coverage(256, 128)
    r = box_range() * (1 + np.random.default_rng(1).normal(0, 0.003, (128, 256)))
    out, info = regularise_planes(r, cov)
    floor = [p for p in info["planes"] if p["plane"] == "floor"]
    assert floor and floor[0]["applied"]
    # a vaulted ceiling (sphere cap) must not be flattened
    lon, lat = erp_grid(256, 128)
    vault = np.where(lat > 0.3, 2.5, box_range())
    out2, info2 = regularise_planes(vault, cov)
    assert not any(p["plane"] == "ceiling" and p["applied"] for p in info2["planes"])


def test_small_components_dropped():
    keep = np.ones((64, 128), bool)
    open_h = np.ones_like(keep); open_v = np.ones_like(keep)
    open_h[10:14, 50] = False; open_h[10:14, 53] = False      # isolate a 4x3 island
    open_v[9, 51:54] = False; open_v[13, 51:54] = False
    out, info = drop_small_components(keep, open_h, open_v)
    assert info["components_dropped"] >= 1
    assert not out[11, 52] and out[30, 30]


def test_mesh_components_and_seam_fix():
    from app.hifi.cleanup import drop_small_mesh_components, fix_u_seam
    tris = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
    keep = np.ones(3, bool)
    out, info = drop_small_mesh_components(7, tris, keep, min_fraction=0.0)
    assert info["components"] == 2
    v = np.zeros((3, 3), np.float32); uv = np.array([[0.99, 0.5], [0.01, 0.5], [0.98, 0.6]], np.float32)
    v2, uv2, f2 = fix_u_seam(v, uv, np.array([[0, 1, 2]]))
    assert uv2[f2[0], 0].max() - uv2[f2[0], 0].min() < 0.1


def test_silhouette_smoothing_keeps_range_and_uv_consistent():
    from app.hifi.cleanup import smooth_silhouettes
    from app.hifi.mesh import build_sphere_mesh, cut_discontinuities
    cov = detect_coverage(256, 128)
    r = np.full((128, 256), 4.0); lon, lat = erp_grid(256, 128)
    r[(np.abs(lon) < 0.5) & (np.abs(lat) < 0.4)] = 2.0           # a near object with stepped outline
    mesh = build_sphere_mesh(r, cov, rows=64, ring_width=128)
    keep, _ = cut_discontinuities(mesh, tau=0.2, grazing_deg=60)
    pos, uv, info = smooth_silhouettes(mesh.positions, mesh.uv, mesh.triangles, keep, cov)
    assert info["boundary_vertices"] > 0
    np.testing.assert_allclose(np.linalg.norm(pos, axis=1), np.linalg.norm(mesh.positions, axis=1), rtol=1e-5)
    from app.hifi.sphere import dirs_to_lonlat
    lo, la = dirs_to_lonlat(pos)
    body = (uv[:, 0] > 0.01) & (uv[:, 0] < 0.99)
    np.testing.assert_allclose(uv[body, 0], (lo / (2 * np.pi) + 0.5)[body], atol=1e-4)
