"""_grid_normals must match the pre-optimization implementation bit for bit."""
import numpy as np
import pytest

from _scenes import room_scene
from _snap_reference import _grid_normals_reference
from app.vision.room_shell import _face_rays, _grid_normals, _grid_normals_at


def _outcome(fn):
    try:
        return ("ok", fn())
    except Exception as exc:  # noqa: BLE001 - compared against the reference's behavior
        return ("error", type(exc).__name__)


def _assert_same(points, step):
    new = _outcome(lambda: _grid_normals(points, step))
    reference = _outcome(lambda: _grid_normals_reference(points, step))
    assert new[0] == reference[0]
    if reference[0] == "error":
        assert new == reference
        return
    assert new[1].dtype == reference[1].dtype
    assert new[1].shape == reference[1].shape
    np.testing.assert_array_equal(new[1], reference[1])


@pytest.mark.parametrize("step", [3, 4])
@pytest.mark.parametrize("seed", [0, 1])
def test_room_faces_match_reference(seed, step):
    _, scene = room_scene(160, 160, seed=seed)
    for index, (direction, depth) in enumerate(scene.items()):
        depth = np.array(depth, dtype=np.float32)
        if index == 0:
            depth[40:60, 40:60] = 0.0
            depth[::7, ::5] = np.nan
        valid = np.isfinite(depth) & (depth > 0.05)
        rays = _face_rays(direction, *depth.shape, 90.0)
        points = np.where(valid, depth, np.float32(0.0))[..., None] * rays
        _assert_same(points, step)


@pytest.mark.parametrize("step", [1, 2, 3, 4])
@pytest.mark.parametrize("shape", [(40, 55), (97, 41), (64, 64)])
def test_random_points_match_reference(shape, step):
    rng = np.random.default_rng(shape[0] * 10 + step)
    _assert_same(rng.uniform(-5, 5, (*shape, 3)), step)


@pytest.mark.parametrize("step", [3, 4])
def test_float32_points_match_reference(step):
    rng = np.random.default_rng(step)
    _assert_same(rng.uniform(-5, 5, (70, 90, 3)).astype(np.float32), step)


@pytest.mark.parametrize("step", [3, 4])
def test_strided_views_match_reference(step):
    rng = np.random.default_rng(11)
    base = rng.uniform(-5, 5, (200, 260, 3))
    _assert_same(base[::2, ::3], step)
    _assert_same(base[:, :, ::-1], step)


def test_zero_points_match_reference():
    _assert_same(np.zeros((50, 60, 3)), 3)


@pytest.mark.parametrize("z", [2.0, 0.0, -1.5])
def test_exact_planes_match_reference(z):
    y, x = np.mgrid[0:48, 0:60].astype(np.float64)
    points = np.stack([x, y, np.full_like(x, z)], axis=-1)
    _assert_same(points, 3)


@pytest.mark.parametrize("shape,step", [((6, 6), 3), ((7, 7), 3), ((5, 9), 3), ((2, 2), 1), ((3, 3), 1), ((9, 5), 4)])
def test_tiny_grids_same_outcome(shape, step):
    rng = np.random.default_rng(5)
    _assert_same(rng.uniform(-5, 5, (*shape, 3)), step)


@pytest.mark.parametrize("step", [3, 4])
@pytest.mark.parametrize("stride", [2, 4, 7])
@pytest.mark.parametrize("shape", [(64, 75), (97, 81)])
def test_sampled_normals_match_full_grid_at_selected_interior_pixels(
    shape, stride, step
):
    rng = np.random.default_rng(sum(shape) + stride + step)
    points = rng.uniform(-5, 5, (*shape, 3)).astype(np.float32)
    full = _grid_normals(points, step)
    rows, columns = np.mgrid[0 : shape[0] : stride, 0 : shape[1] : stride]
    interior = (
        (rows >= 2 * step)
        & (rows < shape[0] - 2 * step)
        & (columns >= 2 * step)
        & (columns < shape[1] - 2 * step)
    )
    rows = rows[interior]
    columns = columns[interior]

    sampled = _grid_normals_at(points, rows, columns, step)

    assert sampled.dtype == full.dtype
    np.testing.assert_array_equal(sampled, full[rows, columns])


@pytest.mark.parametrize("step", [1, 3, 4])
@pytest.mark.parametrize("shape", [(24, 31), (64, 75)])
def test_selected_normals_match_full_grid_including_replicated_edges(shape, step):
    rng = np.random.default_rng(sum(shape) + step)
    points = rng.uniform(-5, 5, (*shape, 3)).astype(np.float32)
    full = _grid_normals(points, step)
    rows, columns = np.indices(shape)

    sampled = _grid_normals_at(points, rows.ravel(), columns.ravel(), step)

    assert sampled.dtype == full.dtype
    np.testing.assert_array_equal(sampled, full.reshape(-1, 3))
