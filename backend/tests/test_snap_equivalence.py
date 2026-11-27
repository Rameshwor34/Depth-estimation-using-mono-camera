"""snap_depth_to_shell must match the pre-optimization implementation bit for bit."""
import numpy as np
import pytest

from _scenes import room_scene
from _snap_reference import snap_face_reference
from app.vision.room_shell import EXPECTED_DIRECTIONS, estimate_room_shell, snap_depth_to_shell

SIZE = 256


def _extra_planes(planes):
    extra = []
    for plane in planes:
        normal = np.asarray(plane["normal"], dtype=np.float64)
        offset = float(plane["offset"])
        extra.append({"normal": normal.tolist(), "offset": offset * 1.015})
        tilted = normal + np.array([0.05, -0.03, 0.04])
        extra.append({"normal": (tilted / np.linalg.norm(tilted)).tolist(), "offset": offset * 0.98})
    return extra


def _synthetic_planes():
    planes = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            normal = np.zeros(3)
            normal[axis] = sign
            for offset in (1.2, 2.5):
                planes.append({"normal": normal.tolist(), "offset": offset})
    return planes


def _planes(kind, depths):
    if kind == "none":
        return []
    if kind == "synthetic":
        return _synthetic_planes()
    estimated = list(estimate_room_shell(depths)["planes"])
    return estimated if kind == "estimated" else estimated + _extra_planes(estimated)


@pytest.mark.parametrize("kwargs", [
    {},
    {"distance_ratio": 0.02, "grow_distance_ratio": 0.15, "normal_tolerance_degrees": 35.0},
])
@pytest.mark.parametrize("kind", ["none", "estimated", "estimated+extra", "synthetic"])
@pytest.mark.parametrize("seed", [0, 1])
def test_snap_matches_reference(seed, kind, kwargs):
    _, scene = room_scene(SIZE, SIZE, seed=seed)
    depths = {name: np.array(depth, dtype=np.float32) for name, depth in scene.items()}
    first = next(iter(depths))
    depths[first][::7, ::5] = np.nan
    depths[first][40:60, 40:60] = 0.0
    planes = _planes(kind, depths)
    snapped, plane_ids, fractions = snap_depth_to_shell(depths, planes, **kwargs)
    for direction, depth in depths.items():
        ref_depth, ref_ids, ref_fraction = snap_face_reference(direction, depth, planes, **kwargs)
        assert snapped[direction].dtype == np.float32
        np.testing.assert_array_equal(snapped[direction], ref_depth)
        np.testing.assert_array_equal(plane_ids[direction], ref_ids)
        assert fractions[direction] == ref_fraction


@pytest.mark.parametrize("direction", EXPECTED_DIRECTIONS)
def test_sparse_face_snap_matches_reference(direction):
    _, scene = room_scene(96, 112, seed=19)
    full_depth = np.asarray(scene[direction], dtype=np.float32)
    depth = np.full(full_depth.shape, np.nan, dtype=np.float32)
    depth[3:19, 7:26] = full_depth[3:19, 7:26]
    planes = _synthetic_planes()

    snapped, plane_ids, fractions = snap_depth_to_shell({direction: depth}, planes)
    ref_depth, ref_ids, ref_fraction = snap_face_reference(direction, depth, planes)

    np.testing.assert_array_equal(snapped[direction], ref_depth)
    np.testing.assert_array_equal(plane_ids[direction], ref_ids)
    assert fractions[direction] == ref_fraction
