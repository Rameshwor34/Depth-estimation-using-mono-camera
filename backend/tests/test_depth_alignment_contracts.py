"""Contract tests for six-face depth alignment: input shape and numerical safety.

Synthetic fixtures only; no model weights are loaded. Every test builds its own
arrays, so nothing is shared between tests.
"""

import numpy as np
import pytest

from app.vision.pointcloud import align_depth_maps
from app.vision.room_layout import constrain_depth_maps_to_room


DIRECTIONS = ("front", "right", "back", "left", "up", "down")
FACE_BIASES = {
    "front": 1.00,
    "right": 1.30,
    "back": 0.75,
    "left": 1.15,
    "up": 0.60,
    "down": 1.45,
}


def make_faces(rows=96, cols=96):
    """Build six independent constant-depth synthetic faces."""
    return {
        direction: np.full(
            (rows, cols),
            2.0 * FACE_BIASES[direction],
            dtype=np.float32,
        )
        for direction in DIRECTIONS
    }


def _one_face_smaller():
    faces = make_faces()
    faces["up"] = np.full((64, 64), 2.0 * FACE_BIASES["up"], dtype=np.float32)
    return faces


@pytest.mark.parametrize(
    "build_faces",
    [
        pytest.param(_one_face_smaller, id="one-face-smaller"),
        pytest.param(lambda: make_faces(96, 64), id="all-faces-taller-than-wide"),
        pytest.param(lambda: make_faces(64, 96), id="all-faces-wider-than-tall"),
    ],
)
@pytest.mark.parametrize(
    "function",
    [align_depth_maps, constrain_depth_maps_to_room],
    ids=["alignment", "room-constraints"],
)
def test_six_faces_must_share_one_square_shape(function, build_faces):
    with pytest.raises(ValueError, match="square"):
        function(build_faces())


def test_align_depth_maps_rejects_zero_gradient_damping():
    with pytest.raises(
        ValueError,
        match="gradient_damping must be positive and finite",
    ):
        align_depth_maps(make_faces(), gradient_damping=0.0)


def test_align_depth_maps_accepts_zero_side_vertical_damping():
    # Observed stable on this fixture; keeps a future fix from over-rejecting.
    aligned, factors = align_depth_maps(make_faces(), side_vertical_damping=0.0)

    for direction in DIRECTIONS:
        assert np.isfinite(aligned[direction]).all(), direction
    assert all(np.isfinite(factor) and factor > 0 for factor in factors.values())


SLOPES = {
    "front": (0.10, -0.05),
    "right": (-0.08, 0.04),
    "back": (0.06, 0.03),
    "left": (-0.04, -0.07),
    "up": (0.02, 0.08),
    "down": (-0.03, -0.06),
}


def make_sloped_faces(rows=96, cols=96):
    """Nonconstant faces that expose weakly constrained alignment slopes."""
    u, v = np.meshgrid(
        2.0 * (np.arange(cols, dtype=np.float32) + 0.5) / cols - 1.0,
        1.0 - 2.0 * (np.arange(rows, dtype=np.float32) + 0.5) / rows,
    )
    return {
        direction: (
            2.0
            * FACE_BIASES[direction]
            * np.exp(
                SLOPES[direction][0] * u
                + SLOPES[direction][1] * v
            )
        ).astype(np.float32)
        for direction in DIRECTIONS
    }


@pytest.mark.parametrize(
    "side_damping",
    [
        pytest.param(0.0, id="zero-side-damping"),
        pytest.param(1e3, id="positive-side-damping"),
    ],
)
def test_align_depth_maps_rejects_unrepresentable_weakly_damped_fit(
    side_damping,
):
    with pytest.raises(
        ValueError,
        match="Depth alignment correction for .* is numerically unsafe",
    ):
        align_depth_maps(
            make_sloped_faces(),
            gradient_damping=1e-12,
            side_vertical_damping=side_damping,
        )


def test_align_depth_maps_sloped_faces_with_zero_side_damping():
    aligned, factors = align_depth_maps(
        make_sloped_faces(),
        side_vertical_damping=0.0,
    )

    for direction in DIRECTIONS:
        assert np.isfinite(aligned[direction]).all(), direction
        assert np.all(aligned[direction] > 0), direction

    assert all(np.isfinite(value) and value > 0 for value in factors.values())
    assert np.prod(list(factors.values())) == pytest.approx(1.0, rel=1e-5)


def test_align_depth_maps_uses_safe_precision_for_large_finite_depths():
    # Radial conversion multiplies by up to sqrt(3); this is finite in float64
    # but overflows float32 for otherwise valid near-maximum input depths.
    depth = np.float32(np.finfo(np.float32).max * 0.9)
    faces = {
        direction: np.full((96, 96), depth, dtype=np.float32)
        for direction in DIRECTIONS
    }

    aligned, factors = align_depth_maps(faces)

    for direction in DIRECTIONS:
        assert np.isfinite(aligned[direction]).all(), direction
        assert np.all(aligned[direction] > 0), direction
    assert all(np.isfinite(value) and value > 0 for value in factors.values())


def test_align_depth_maps_preserves_invalid_pixel_semantics():
    faces = make_faces()
    faces["front"][48, 48:53] = [np.nan, np.inf, -np.inf, 0.0, -1.0]

    aligned, _ = align_depth_maps(faces)
    result = aligned["front"][48, 48:53]

    assert np.isnan(result[0])
    assert np.isposinf(result[1])
    assert np.isneginf(result[2])
    assert result[3] == 0.0
    assert np.isfinite(result[4])
    assert result[4] < 0.0


def test_align_depth_maps_does_not_mutate_input_arrays():
    faces = make_sloped_faces()
    original = {
        direction: depth.copy()
        for direction, depth in faces.items()
    }

    align_depth_maps(faces)

    for direction in DIRECTIONS:
        np.testing.assert_array_equal(
            faces[direction],
            original[direction],
        )


def test_align_depth_maps_is_deterministic():
    faces = make_sloped_faces()

    aligned_first, factors_first = align_depth_maps(faces)
    aligned_second, factors_second = align_depth_maps(faces)

    for direction in DIRECTIONS:
        np.testing.assert_array_equal(
            aligned_first[direction],
            aligned_second[direction],
        )
        assert factors_first[direction] == factors_second[direction]
