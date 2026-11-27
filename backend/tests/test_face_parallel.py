"""Threaded per-face execution must be bit-identical to the sequential path."""

import pathlib
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(pathlib.Path.cwd() / "backend"))

from app.vision import parallel
from app.vision.panorama_projection import get_face_basis
from app.vision.pointcloud import build_dense_point_cloud
from app.vision.layered_depth import estimate_background_layers
from app.vision.room_shell import (
    EXPECTED_DIRECTIONS,
    _face_rays,
    estimate_room_shell,
    snap_depth_to_shell,
)

SIZE = 96
PLANES = [
    {"normal": [0.0, -1.0, 0.0], "offset": 1.6},
    {"normal": [0.0, 1.0, 0.0], "offset": 1.3},
    {"normal": [1.0, 0.0, 0.0], "offset": 2.1},
    {"normal": [-1.0, 0.0, 0.0], "offset": 1.9},
    {"normal": [0.0, 0.0, 1.0], "offset": 2.4},
    {"normal": [0.0, 0.0, -1.0], "offset": 2.2},
]


def room_depths(seed=0):
    """Depth of an axis-aligned box room seen from the origin, plus noise and a blob."""
    rng = np.random.default_rng(seed)
    depths = {}
    for direction in EXPECTED_DIRECTIONS:
        rays = _face_rays(direction, SIZE, SIZE, 90.0)
        distances = np.full((SIZE, SIZE), np.inf)
        for plane in PLANES:
            facing = rays @ np.asarray(plane["normal"], dtype=np.float64)
            with np.errstate(divide="ignore"):
                hit = np.where(facing > 1e-6, plane["offset"] / facing, np.inf)
            distances = np.minimum(distances, hit)
        depth = distances * (1.0 + rng.normal(0.0, 0.004, distances.shape))
        depth[30:50, 30:60] *= 0.7  # furniture-like patch
        depths[direction] = depth.astype(np.float32)
    return depths


def both_ways(monkeypatch, run):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 1)
    sequential = run()
    monkeypatch.setattr(parallel, "_worker_count", lambda: 4)
    return sequential, run()


def test_map_ordered_preserves_order_and_propagates_errors(monkeypatch):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 4)
    assert parallel.map_ordered(lambda v: v * v, range(10)) == [v * v for v in range(10)]

    def boom(value):
        if value == 3:
            raise RuntimeError("face 3 failed")
        return value

    with pytest.raises(RuntimeError, match="face 3 failed"):
        parallel.map_ordered(boom, range(6))


def test_nested_calls_run_sequentially_instead_of_deadlocking(monkeypatch):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 2)

    def outer(base):
        return sum(parallel.map_ordered(lambda step: base + step, range(4)))

    assert parallel.map_ordered(outer, [0, 10]) == [6, 46]


@pytest.mark.parametrize("value", ["0", "-2", "many"])
def test_invalid_worker_env_is_rejected(monkeypatch, value):
    monkeypatch.setenv("DEPTHROOM_FACE_WORKERS", value)
    with pytest.raises(ValueError, match="DEPTHROOM_FACE_WORKERS"):
        parallel._worker_count()


def test_worker_env_overrides_the_default(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_FACE_WORKERS", "3")
    assert parallel._worker_count() == 3


@pytest.mark.parametrize("direction", EXPECTED_DIRECTIONS)
def test_cached_rays_match_the_inline_formulation(direction):
    tangent = np.tan(np.deg2rad(90.0 / 2.0))
    x, y = np.meshgrid(
        (2.0 * (np.arange(SIZE, dtype=np.float32) + 0.5) / SIZE - 1.0) * tangent,
        (1.0 - 2.0 * (np.arange(SIZE, dtype=np.float32) + 0.5) / SIZE) * tangent,
    )
    forward, right, up = (
        np.asarray(axis, dtype=np.float32) for axis in get_face_basis(direction)
    )
    expected = forward + x[..., None] * right + y[..., None] * up
    rays = _face_rays(direction, SIZE, SIZE, 90.0)
    assert rays.dtype == expected.dtype
    np.testing.assert_array_equal(rays, expected)
    assert not rays.flags.writeable
    assert _face_rays(direction, SIZE, SIZE, 90.0) is rays


def test_snap_depth_to_shell_threaded_matches_sequential(monkeypatch):
    depths = room_depths()
    (snap_a, ids_a, frac_a), (snap_b, ids_b, frac_b) = both_ways(
        monkeypatch, lambda: snap_depth_to_shell(depths, PLANES)
    )
    assert list(snap_a) == list(snap_b) == list(depths)
    assert frac_a == frac_b
    assert max(frac_a.values()) > 0.1  # snapping really happened
    for direction in depths:
        assert snap_a[direction].dtype == snap_b[direction].dtype
        np.testing.assert_array_equal(snap_a[direction], snap_b[direction])
        np.testing.assert_array_equal(ids_a[direction], ids_b[direction])


def test_estimate_room_shell_threaded_matches_sequential(monkeypatch):
    depths = room_depths()
    sequential, threaded = both_ways(monkeypatch, lambda: estimate_room_shell(depths))
    assert sequential == threaded
    assert sequential["fit_samples"] > 1000


def test_build_dense_point_cloud_threaded_matches_sequential(monkeypatch):
    depths = room_depths()
    rng = np.random.default_rng(1)
    views = {
        direction: Image.fromarray(rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8))
        for direction in depths
    }
    sequential, threaded = both_ways(
        monkeypatch, lambda: build_dense_point_cloud(views, depths)
    )
    assert sequential[3] == threaded[3]
    for first, second in zip(sequential[:3], threaded[:3]):
        assert first.dtype == second.dtype
        np.testing.assert_array_equal(first, second)
    assert len(sequential[0]) > 1000


def test_background_layers_threaded_matches_sequential(monkeypatch):
    depths = room_depths()
    rng = np.random.default_rng(17)
    views = {
        direction: Image.fromarray(
            rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)
        )
        for direction in depths
    }
    sequential, threaded = both_ways(
        monkeypatch,
        lambda: estimate_background_layers(views, depths, kernel_px=31),
    )
    seq_views, seq_depths, seq_coverage = sequential
    par_views, par_depths, par_coverage = threaded
    assert list(seq_views) == list(par_views) == list(depths)
    assert seq_coverage == par_coverage
    for direction in depths:
        np.testing.assert_array_equal(
            np.asarray(seq_views[direction]), np.asarray(par_views[direction])
        )
        assert np.array_equal(
            seq_depths[direction], par_depths[direction], equal_nan=True
        )
