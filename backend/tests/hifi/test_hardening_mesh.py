import struct

import numpy as np
import pytest

from app.hifi.cleanup import bilateral_normal_filter, grid_normals, remove_spikes
from app.hifi.fusion import poisson_merge
from app.hifi.glb import GlbNode, Primitive, read_glb_json, write_glb
from app.hifi.mesh import build_sphere_mesh
from app.hifi.sphere import detect_coverage
from app.hifi.texture import make_tiles


def _primitive():
    return Primitive(np.eye(3, dtype=">f4"), np.zeros((3, 2)), np.array([[0, 1, 2]]))


@pytest.mark.parametrize("field,value", [
    ("positions", np.zeros((3, 2))), ("uv", np.zeros((2, 2))),
    ("uv", np.full((3, 2), np.nan)), ("positions", np.full((3, 3), np.inf)),
    ("indices", np.array([0., 1., 2.])), ("indices", np.array([0, -1, 2])),
    ("indices", np.array([0, 1, 3])), ("indices", np.array([0, 1])),
])
def test_glb_schema_contract(tmp_path, field, value):
    p = _primitive()
    setattr(p, field, value)
    with pytest.raises(ValueError):
        write_glb(tmp_path / "invalid.glb", [GlbNode("bad", [p])])


def test_empty_nodes_omitted_and_output_is_little_endian(tmp_path):
    dst = tmp_path / "valid.glb"
    with pytest.raises(ValueError):
        write_glb(dst, [GlbNode("empty", [])])
    write_glb(dst, [GlbNode("empty", []), GlbNode("valid", [_primitive()])])
    assert [n["name"] for n in read_glb_json(dst)["nodes"]] == ["valid"]
    b = dst.read_bytes()
    length = struct.unpack_from("<I", b, 12)[0]
    assert struct.unpack_from("<3f", b, 28 + length) == (1, 0, 0)


def test_glb_atomic_publish_preserves_previous_file(tmp_path, monkeypatch):
    dst = tmp_path / "previous.glb"
    dst.write_bytes(b"previous")
    def fail(*args):
        raise OSError("simulated replace failure")
    monkeypatch.setattr("app.hifi.glb.os.replace", fail)
    with pytest.raises(OSError):
        write_glb(dst, [GlbNode("test", [_primitive()])])
    assert dst.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [dst]


@pytest.mark.parametrize("total,length", [(99, 4), (24, 400), (24, 3)])
def test_glb_rejects_invalid_container(tmp_path, total, length):
    f = tmp_path / "bad.glb"
    f.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, total, length, b"JSON") + b"{}  ")
    with pytest.raises(ValueError):
        read_glb_json(f)


def test_unknown_gradients_do_not_flatten_disconnected_observations():
    q = np.array([[0., 0., 2., 2.], [0., 0., 2., 2.]])
    gx = np.array([[0., np.nan, 0., np.nan]] * 2)
    gy = np.zeros_like(q)
    out, info = poisson_merge(gx, gy, q, np.ones_like(q), detect_coverage(4, 2))
    np.testing.assert_allclose(out, q, atol=1e-6)
    assert info["relative_residual"] < 1e-6


def test_filter_updates_near_a_hole_using_valid_neighbors():
    r = np.full((12, 24), 3., dtype=np.float32)
    r[5, 8] = np.nan
    r[6, 9] = 3.04
    out, _ = bilateral_normal_filter(r, detect_coverage(24, 12), iterations=1, sigma_r=.2)
    assert np.isnan(out[5, 8])
    assert abs(out[6, 9] - 3.04) > 1e-4


def test_mesh_rejects_nonpositive_depth():
    grid = np.zeros((4, 8))
    mesh = build_sphere_mesh(grid, detect_coverage(8, 4))
    assert not mesh.triangles.size
    assert not np.isfinite(mesh.positions).all(axis=1).any()


def test_mesh_one_partial_ring_is_empty_and_explicit_zero_rejected():
    cov = detect_coverage(12, 3)
    grid = np.ones((3, 12))
    assert build_sphere_mesh(grid, cov, rows=1).triangles.shape == (0, 3)
    with pytest.raises(ValueError):
        build_sphere_mesh(grid, cov, rows=0)


def test_cleanup_handles_empty_observations_and_flat_grid_without_warnings():
    r = np.array([[0., -1., np.nan]])
    with np.errstate(all="raise"):
        actual, stats = remove_spikes(r)
    np.testing.assert_equal(actual, r)
    assert stats["spikes_replaced"] == 0
    assert grid_normals(np.zeros((1, 3, 3))).shape == (1, 3, 3)


def test_texture_tiles_reject_gutters_that_consume_the_tile():
    with pytest.raises(ValueError):
        make_tiles(32, 16, 16, gutter=8)
