"""Bit-for-bit equivalence of the optimized seam welder against the original."""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path.cwd() / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from app.vision.pointcloud import FACE_SEAMS, _face_edge, _weld_cube_seams
from _weld_reference import weld_cube_seams_reference

FACES = sorted({s[0] for s in FACE_SEAMS} | {s[2] for s in FACE_SEAMS})
GRID = 6
GRID_VERTICES = len(FACES) * GRID * GRID


def make_case(seed, extra=40):
    rng = np.random.default_rng(seed)
    face_grids, next_id = {}, 0
    for face in FACES:
        face_grids[face] = np.arange(
            next_id, next_id + GRID * GRID, dtype=np.int64
        ).reshape(GRID, GRID)
        next_id += GRID * GRID
    n = next_id + extra
    points = rng.uniform(-2, 2, (n, 3)).astype(np.float32)
    colors = rng.integers(0, 256, (n, 3), dtype=np.uint8)

    # Make seam partners nearly coincide: some inside, some outside 0.01 m.
    # Cube corners belong to several seams, which creates union chains.
    for first, first_side, second, second_side, reverse_second in FACE_SEAMS:
        a = _face_edge(face_grids[first], first_side)
        b = _face_edge(face_grids[second], second_side)
        if reverse_second:
            b = b[::-1]
        direction = rng.normal(size=(len(a), 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        offset = rng.choice([0.0005, 0.004, 0.05], size=(len(a), 1))
        points[b] = (points[a] + offset * direction).astype(np.float32)

    for face in FACES:  # knock out ~10% of grid samples
        grid = face_grids[face].copy()
        grid[rng.random(grid.shape) < 0.10] = -1
        face_grids[face] = grid

    triangles = rng.integers(0, n, (400, 3)).astype(np.int32)
    return points, colors, triangles, face_grids


def assert_matches_reference(points, colors, triangles, grids, tol_m, tol_ratio):
    kwargs = dict(seam_tolerance_m=tol_m, seam_tolerance_ratio=tol_ratio)
    expected = weld_cube_seams_reference(points, colors, triangles, grids, **kwargs)
    actual = _weld_cube_seams(points, colors, triangles, grids, **kwargs)
    assert actual[3] == expected[3]
    for got, want in zip(actual[:3], expected[:3]):
        assert got.dtype == want.dtype
        assert got.shape == want.shape
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("tol_m,tol_ratio", [(0.01, 0.0), (0.01, 0.05), (0.0, 0.0)])
def test_matches_reference_bit_for_bit(seed, tol_m, tol_ratio):
    points, colors, triangles, grids = make_case(seed)
    assert_matches_reference(points, colors, triangles, grids, tol_m, tol_ratio)


@pytest.mark.parametrize("seed", range(15))
@pytest.mark.parametrize("tol_m,tol_ratio", [(0.01, 0.0), (0.0, 0.0)])
def test_matches_reference_when_every_vertex_is_referenced(seed, tol_m, tol_ratio):
    """Exercises the all-vertices-used shortcut (no compaction gather)."""
    points, colors, _, grids = make_case(seed)
    n = len(points)
    i = np.arange(n)
    triangles = np.stack([i, (i + 1) % n, (i + 2) % n], axis=1).astype(np.int32)
    assert_matches_reference(points, colors, triangles, grids, tol_m, tol_ratio)


@pytest.mark.parametrize("seed", range(15))
def test_matches_reference_when_no_triangle_degenerates(seed):
    """Exercises the skipped-compress path: triangles use only non-seam vertices."""
    points, colors, _, grids = make_case(seed)
    rng = np.random.default_rng(1000 + seed)
    extra_ids = np.arange(GRID_VERTICES, len(points))
    triangles = np.stack(
        [rng.choice(extra_ids, 3, replace=False) for _ in range(30)]
    ).astype(np.int32)
    assert_matches_reference(points, colors, triangles, grids, 0.01, 0.0)


@pytest.mark.parametrize("seed", range(10))
def test_matches_reference_for_non_uint8_colors(seed):
    points, colors, triangles, grids = make_case(seed)
    rng = np.random.default_rng(2000 + seed)
    float_colors = rng.uniform(-20, 300, colors.shape).astype(np.float32)
    assert_matches_reference(points, float_colors, triangles, grids, 0.01, 0.0)


def test_welds_actually_happen_in_the_random_cases():
    counts = [
        _weld_cube_seams(*make_case(s), seam_tolerance_m=0.01, seam_tolerance_ratio=0.0)[3]
        for s in range(10)
    ]
    assert max(counts) > 0


def test_all_degenerate_triangles_raise_like_the_reference():
    points, colors, _, grids = make_case(0)
    triangles = np.array([[0, 0, 1]], dtype=np.int32)
    kwargs = dict(seam_tolerance_m=0.01, seam_tolerance_ratio=0.0)
    with pytest.raises(ValueError, match="removed all"):
        weld_cube_seams_reference(points, colors, triangles, grids, **kwargs)
    with pytest.raises(ValueError, match="removed all"):
        _weld_cube_seams(points, colors, triangles, grids, **kwargs)


def test_empty_triangle_array_raises_like_the_reference():
    points, colors, _, grids = make_case(0)
    triangles = np.empty((0, 3), dtype=np.int32)
    kwargs = dict(seam_tolerance_m=0.01, seam_tolerance_ratio=0.0)
    with pytest.raises(ValueError, match="removed all"):
        weld_cube_seams_reference(points, colors, triangles, grids, **kwargs)
    with pytest.raises(ValueError, match="removed all"):
        _weld_cube_seams(points, colors, triangles, grids, **kwargs)