"""build_dense_point_cloud must match the pre-optimization implementation bit for bit."""
import numpy as np
import pytest
from PIL import Image

from _dense_reference import build_dense_point_cloud_reference
from _scenes import room_scene
from app.vision.pointcloud import build_dense_point_cloud
from app.vision.room_shell import EXPECTED_DIRECTIONS

SIZE = 160


def _views(depths, seed):
    rng = np.random.default_rng(seed)
    return {
        name: Image.fromarray(rng.integers(0, 256, (*np.shape(depth), 3), dtype=np.uint8))
        for name, depth in depths.items()
    }


def _outcome(fn):
    try:
        return ("ok", fn())
    except Exception as exc:  # noqa: BLE001 - compared against the reference's behavior
        return ("error", type(exc).__name__, str(exc))


def _assert_same(new, reference):
    assert new[0] == reference[0]
    if reference[0] == "error":
        assert new == reference
        return
    for got, want in zip(new[1][:3], reference[1][:3]):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)
    assert new[1][3] == reference[1][3]


def _scene(seed):
    _, scene = room_scene(SIZE, SIZE, seed=seed)
    return {name: np.array(depth, dtype=np.float32) for name, depth in scene.items()}


def _messy(depths):
    first, last = list(depths)[0], list(depths)[-1]
    depths[first][40:60, 40:60] = 0.0
    depths[first][100:110, 20:30] = 50.0
    depths[last][:, ::11] *= 1.5
    return depths


KWARGS = [{}, {"max_depth_m": 3.0, "max_neighbor_jump": 0.01}, {"fov_degrees": 75.0}]


@pytest.mark.parametrize("kwargs", KWARGS)
@pytest.mark.parametrize("messy", [False, True])
@pytest.mark.parametrize("seed", [0, 1])
def test_dense_cloud_matches_reference(seed, messy, kwargs):
    depths = _scene(seed)
    if messy:
        depths = _messy(depths)
    views = _views(depths, seed)
    new = _outcome(lambda: build_dense_point_cloud(views, depths, **kwargs))
    reference = _outcome(lambda: build_dense_point_cloud_reference(views, depths, **kwargs))
    assert reference[0] == "ok"
    _assert_same(new, reference)
    assert len(reference[1][0]) > 1000


def test_nan_depths_same_outcome():
    depths = _scene(0)
    depths[next(iter(depths))][::7, ::5] = np.nan
    views = _views(depths, 0)
    _assert_same(
        _outcome(lambda: build_dense_point_cloud(views, depths)),
        _outcome(lambda: build_dense_point_cloud_reference(views, depths)),
    )


@pytest.mark.parametrize("shape", [(1, 17), (17, 1), (2, 2), (2, 9), (9, 2)])
def test_small_faces_same_outcome(shape):
    rng = np.random.default_rng(3)
    depths = {name: rng.uniform(0.5, 5.0, shape).astype(np.float32) for name in EXPECTED_DIRECTIONS}
    views = _views(depths, 3)
    _assert_same(
        _outcome(lambda: build_dense_point_cloud(views, depths)),
        _outcome(lambda: build_dense_point_cloud_reference(views, depths)),
    )