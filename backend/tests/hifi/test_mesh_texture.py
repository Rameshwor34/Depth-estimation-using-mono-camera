import math

import numpy as np
import pytest

from app.hifi.glb import GlbNode, read_glb_json, write_glb
from app.hifi.mesh import build_sphere_mesh, cut_discontinuities
from app.hifi.sphere import detect_coverage, dirs_to_lonlat
from app.hifi.texture import make_tiles, textured_primitives


def test_sphere_mesh_is_watertight_ball_for_constant_range():
    cov = detect_coverage(128, 64)
    mesh = build_sphere_mesh(np.full((64, 128), 3.0), cov, rows=32, ring_width=64)
    r = np.linalg.norm(mesh.positions, axis=1)
    np.testing.assert_allclose(r, 3.0, rtol=1e-4)
    t = mesh.triangles.astype(np.int64)
    a, b, c = (mesh.positions[t[:, i]].astype(np.float64) for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    assert area == pytest.approx(4 * math.pi * 9, rel=0.03)
    # no slivers from pole collapse
    e = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1)
    assert (e.max(1) / np.maximum(e.min(1), 1e-9) > 20).mean() < 0.01


def test_uv_matches_vertex_direction():
    cov = detect_coverage(360, 180)
    mesh = build_sphere_mesh(np.full((90, 180), 2.0), cov, rows=40, ring_width=80)
    lon, lat = dirs_to_lonlat(mesh.positions)
    body = np.abs(lat) < 1.4
    u_expected = lon / (2 * math.pi) + 0.5
    du = np.abs(mesh.uv[:, 0] - u_expected)
    du = np.minimum(du, 1 - du)
    assert du[body].max() < 1e-5
    np.testing.assert_allclose(mesh.uv[body, 1], 0.5 - lat[body] / math.pi, atol=1e-5)


def test_partial_coverage_has_no_pole_caps():
    cov = detect_coverage(2047, 708)
    mesh = build_sphere_mesh(np.full((177, 512), 4.0), cov, rows=60, ring_width=200)
    _, lat = dirs_to_lonlat(mesh.positions)
    assert lat.max() <= cov.lat_top + 1e-6 and lat.min() >= cov.lat_bottom - 1e-6


def test_cut_requires_jump_and_grazing():
    cov = detect_coverage(256, 128)
    rng = np.zeros((128, 256))
    rng[:] = 4.0
    rng[:, 128:] = 2.0                      # a depth step: foreground/background
    mesh = build_sphere_mesh(rng, cov, rows=64, ring_width=128)
    keep, info = cut_discontinuities(mesh, tau=0.2)
    assert info["cut_triangles"] > 0
    # floor: plane y = -1.5 seen from the centre has steep range change but is not grazing near nadir
    from app.hifi.sphere import erp_grid
    lon, lat = erp_grid(256, 128)
    floor = np.where(lat < -0.2, -1.5 / np.sin(np.minimum(lat, -1e-3)), 5.0)
    mesh2 = build_sphere_mesh(floor, cov, rows=64, ring_width=128)
    _, lat_v = dirs_to_lonlat(mesh2.positions)
    keep2, _ = cut_discontinuities(mesh2, tau=0.06)
    t = mesh2.triangles.astype(np.int64)
    floor_tris = (lat_v[t] < -0.5).all(1)
    assert keep2[floor_tris].all()


def test_tiles_cover_image_and_textured_glb(tmp_path):
    w, h = 1024, 512
    tiles = make_tiles(w, h, 256, gutter=8)
    covered = np.zeros((h, w), bool)
    for t in tiles:
        covered[t.y0:t.y1, t.x0:t.x1] = True
        assert t.crop(np.zeros((h, w, 3), np.uint8)).shape[0] <= 256
    assert covered.all()
    src = (np.random.default_rng(0).random((h, w, 3)) * 255).astype(np.uint8)
    cov = detect_coverage(w, h)
    mesh = build_sphere_mesh(np.full((128, 256), 3.0), cov, rows=96, ring_width=192)
    prims, info = textured_primitives(mesh, np.ones(len(mesh.triangles), bool), src, 256)
    assert sum(len(p.indices) for p in prims) == len(mesh.triangles)
    assert info["fallback_fraction"] < 0.2
    for p in prims:
        assert p.uv.min() >= -1e-6 and p.uv.max() <= 1 + 1e-6
    # tile UVs land on the same source pixel as the global UV
    p = next(p for p in prims if "tile" in p.name)
    tile_index = int(p.name.rsplit("_", 1)[1])
    t = tiles[tile_index]
    tex = np.asarray(p.texture)
    lon, lat = dirs_to_lonlat(p.positions)
    gx = (lon / (2 * math.pi) + 0.5) * w          # global pixel-edge coordinates
    gy = (0.5 - lat / math.pi) * h
    seam = (gx < 1) | (gx > w - 1)
    tx = p.uv[:, 0] * tex.shape[1] + (t.x0 - t.gutter)
    ty = p.uv[:, 1] * tex.shape[0] + (t.y0 - t.gutter)
    assert np.abs(tx - gx)[~seam].max() < 1e-2
    assert np.abs(ty - gy).max() < 1e-2
    # and the tile crop holds the original pixels at those coordinates
    ix, iy = int(tex.shape[1] // 2), int(tex.shape[0] // 2)
    assert (tex[iy, ix] == src[min(iy + t.y0 - t.gutter, h - 1), (ix + t.x0 - t.gutter) % w]).all()
    out = tmp_path / "m.glb"
    stats = write_glb(out, [GlbNode("observed", prims, {"label": "measured"})])
    js = read_glb_json(out)
    assert stats["textures"] == len(prims)
    assert js["materials"][0]["extensions"] == {"KHR_materials_unlit": {}}
    assert js["samplers"][0]["minFilter"] == 9987
    assert js["nodes"][0]["extras"]["label"] == "measured"


def test_polar_caps_get_gnomonic_textures_that_match_the_source():
    import numpy as np
    from app.hifi.mesh import build_sphere_mesh
    from app.hifi.sphere import detect_coverage, erp_grid
    from app.hifi.texture import textured_primitives

    w, h = 1024, 512
    lon, lat = erp_grid(w, h)
    rgb = np.stack(((np.sin(3 * lon) * 100 + 128), (lat * 70 + 128), np.full_like(lon, 90)), -1).astype(np.uint8)
    cov = detect_coverage(w, h)
    mesh = build_sphere_mesh(np.full((128, 256), 3.0, np.float32), cov)
    keep = np.isfinite(mesh.positions).all(1)[mesh.triangles.astype(np.int64)].all(1)
    prims, info = textured_primitives(mesh, keep, rgb, 512, coverage=cov)
    caps = [p for p in prims if "_cap_" in p.name]
    assert len(caps) == 2 and "polar" not in " ".join(p.name for p in prims)
    assert info["fallback_triangles"] == 0
    for cap in caps:
        assert cap.uv.min() >= 0 and cap.uv.max() <= 1
        tex = np.asarray(cap.texture)
        d = cap.positions / np.linalg.norm(cap.positions, axis=1, keepdims=True)
        vlon, vlat = np.arctan2(d[:, 0], d[:, 2]), np.arcsin(np.clip(d[:, 1], -1, 1))
        expect_g = vlat * 70 + 128
        s = tex.shape[0]
        got_g = tex[np.clip((cap.uv[:, 1] * s).astype(int), 0, s - 1), np.clip((cap.uv[:, 0] * s).astype(int), 0, s - 1), 1]
        assert np.median(np.abs(got_g - expect_g)) < 4


def test_wrapped_grid_prepared_once_per_map(monkeypatch):
    from app.hifi import mesh

    calls = []
    original = mesh._pad_longitude

    def count(grid):
        calls.append(grid.shape)
        return original(grid)

    monkeypatch.setattr(mesh, "_pad_longitude", count)
    depth = np.full((32, 64), 2.5, np.float32)
    depth[10:20, 10:30] = np.nan
    result = build_sphere_mesh(depth, detect_coverage(64, 32))
    assert calls == [depth.shape, depth.shape]
    assert np.isnan(result.positions).any()
    assert np.isfinite(result.positions[result.triangles]).all()
