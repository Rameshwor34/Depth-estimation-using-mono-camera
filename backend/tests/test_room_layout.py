import numpy as np
import pytest

from app.vision.room_layout import (
    EXPECTED_DIRECTIONS,
    constrain_depth_maps_to_room,
)
from app.vision.pointcloud import FACE_SEAMS, align_depth_maps


def make_scene(size=96, depth=2.0):
    return {
        direction: np.full((size, size), depth, dtype=np.float32)
        for direction in EXPECTED_DIRECTIONS
    }


def test_room_height_prior_applies_one_global_scale():
    depths = make_scene()
    corrected, diagnostics = constrain_depth_maps_to_room(
        depths, room_height_prior_m=2.6
    )
    assert diagnostics["vertical_constraints_applied"] is True
    assert diagnostics["estimated_room_height_m"] == pytest.approx(2.6)
    assert diagnostics["raw_up_down_height_m"] == pytest.approx(4.0)
    assert diagnostics["global_room_scale"] == pytest.approx(0.65)
    for direction in EXPECTED_DIRECTIONS:
        assert corrected[direction].shape == depths[direction].shape
        assert np.isfinite(corrected[direction]).all()


def test_room_constraint_caps_a_minority_far_depth_tail():
    depths = make_scene()
    depths["front"].flat[:100] = 20.0
    corrected, diagnostics = constrain_depth_maps_to_room(depths)
    assert diagnostics["far_depth_pixels_capped"]["front"] == 100
    assert diagnostics["far_depth_caps_m"]["front"] is not None
    assert np.max(corrected["front"]) < 20.0


def test_room_constraint_does_not_cap_an_excessive_far_depth_tail():
    depths = make_scene()
    depths["front"].flat[:1600] = 20.0
    corrected, diagnostics = constrain_depth_maps_to_room(depths)
    assert diagnostics["far_depth_pixels_capped"]["front"] == 0
    assert diagnostics["far_depth_caps_m"]["front"] is not None
    assert diagnostics["global_room_scale"] < 1.0


def test_plausible_raw_room_height_is_accepted_without_a_prior():
    depths = make_scene()
    _, diagnostics = constrain_depth_maps_to_room(
        depths, room_height_prior_m=None
    )
    assert diagnostics["vertical_constraints_applied"] is True
    assert diagnostics["global_room_scale"] == pytest.approx(1.0)
    assert diagnostics["estimated_room_height_m"] == pytest.approx(4.0)


def test_implausible_raw_room_height_is_not_trusted_without_a_prior():
    depths = make_scene()
    depths["up"][:] = 4.0
    depths["down"][:] = 4.0
    _, diagnostics = constrain_depth_maps_to_room(
        depths, room_height_prior_m=None
    )
    assert diagnostics["vertical_constraints_applied"] is False
    assert diagnostics["global_room_scale"] == pytest.approx(1.0)
    assert diagnostics["estimated_room_height_m"] > 5.0


def test_invalid_central_vertical_depth_samples_raise_value_error():
    depths = make_scene()
    depths["up"][19:77, 19:77] = np.nan
    with pytest.raises(ValueError, match="central samples"):
        constrain_depth_maps_to_room(depths)


def test_malformed_one_dimensional_depth_map_is_rejected():
    depths = make_scene()
    depths["front"] = np.ones(96, dtype=np.float32)
    with pytest.raises(ValueError, match="front"):
        constrain_depth_maps_to_room(depths)


def test_room_constraint_does_not_mutate_input_arrays():
    depths = make_scene()
    depths["front"].flat[:100] = 20.0
    originals = {
        direction: depth.copy()
        for direction, depth in depths.items()
    }
    constrain_depth_maps_to_room(depths)
    for direction in EXPECTED_DIRECTIONS:
        np.testing.assert_array_equal(depths[direction], originals[direction])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"fov_degrees": 0.0}, "fov_degrees"),
        ({"room_height_prior_m": 1.0}, "room_height_prior_m"),
        ({"outlier_sigma": 0.0}, "outlier_sigma"),
        ({"max_clipped_fraction": 1.0}, "max_clipped_fraction"),
        (
            {
                "room_height_prior_m": None,
                "min_room_height_m": 5.0,
                "max_room_height_m": 2.0,
            },
            "room height bounds",
        ),
    ],
)
def test_room_constraint_rejects_invalid_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        constrain_depth_maps_to_room(make_scene(), **kwargs)


def test_room_constraint_rejects_missing_direction():
    depths = make_scene()
    depths.pop("left")
    with pytest.raises(ValueError, match="all six"):
        constrain_depth_maps_to_room(depths)


def make_wall_plane_inputs(size=96):
    from PIL import Image

    views = {
        direction: Image.new("RGB", (size, size), color=(120, 120, 120))
        for direction in EXPECTED_DIRECTIONS
    }
    depths = make_scene(size=size)
    detections = {direction: [] for direction in EXPECTED_DIRECTIONS}
    diagnostics = {"floor_y_m": -100.0, "ceiling_y_m": 100.0}
    return views, depths, detections, diagnostics


@pytest.mark.parametrize("fov", [0.0, 180.0, np.nan, np.inf, -np.inf])
def test_wall_plane_diagnostics_reject_invalid_fov(fov):
    from app.vision.room_layout import diagnose_vertical_wall_planes

    views, depths, detections, diagnostics = make_wall_plane_inputs()
    with pytest.raises(ValueError, match="fov_degrees"):
        diagnose_vertical_wall_planes(
            views, depths, detections, diagnostics, fov_degrees=fov
        )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("stride", 1.5),
        ("max_fit_points", 3.5),
        ("ransac_iterations", 1.5),
        ("max_planes", 1.5),
        ("stride", True),
        ("max_fit_points", False),
        ("ransac_iterations", True),
        ("max_planes", False),
    ],
)
def test_wall_plane_diagnostics_reject_non_integer_limits(parameter, value):
    from app.vision.room_layout import diagnose_vertical_wall_planes

    views, depths, detections, diagnostics = make_wall_plane_inputs()
    with pytest.raises(ValueError, match=parameter):
        diagnose_vertical_wall_planes(
            views,
            depths,
            detections,
            diagnostics,
            **{parameter: value},
        )


def test_wall_plane_diagnostics_handle_empty_room_interior():
    from app.vision.room_layout import diagnose_vertical_wall_planes

    views, depths, detections, diagnostics = make_wall_plane_inputs()
    diagnostics["floor_y_m"] = 100.0
    diagnostics["ceiling_y_m"] = 101.0
    result = diagnose_vertical_wall_planes(
        views, depths, detections, diagnostics
    )
    assert result["sampled_points"] == 0
    assert result["detection_samples_excluded"] == 0
    assert result["candidate_walls"] == []
    assert result["status"] == "no room-interior samples available"


def test_wall_plane_diagnostics_are_deterministic():
    from app.vision.room_layout import diagnose_vertical_wall_planes

    views, depths, detections, diagnostics = make_wall_plane_inputs()
    first = diagnose_vertical_wall_planes(
        views, depths, detections, diagnostics
    )
    second = diagnose_vertical_wall_planes(
        views, depths, detections, diagnostics
    )
    assert first == second

def test_room_constraint_preserves_seam_alignment_when_applying_global_scale():
    size = 96
    biases = {
        "front": 1.00,
        "right": 1.30,
        "back": 0.75,
        "left": 1.15,
        "up": 0.60,
        "down": 1.45,
    }
    depths = {
        direction: np.full((size, size), 2.0 * biases[direction], dtype=np.float32)
        for direction in EXPECTED_DIRECTIONS
    }
    originals = {direction: depth.copy() for direction, depth in depths.items()}

    def edge_values(grid, side):
        if side == "top":
            return grid[0, :]
        if side == "bottom":
            return grid[-1, :]
        if side == "left":
            return grid[:, 0]
        if side == "right":
            return grid[:, -1]
        raise ValueError(f"Unknown edge: {side}")

    def mean_log_seam_mismatch(maps):
        errors = []
        for first_face, first_side, second_face, second_side, reverse_second in FACE_SEAMS:
            first = edge_values(maps[first_face], first_side)
            second = edge_values(maps[second_face], second_side)
            if reverse_second:
                second = second[::-1]
            valid = (
                np.isfinite(first)
                & np.isfinite(second)
                & (first > 0.05)
                & (second > 0.05)
            )
            errors.extend(np.abs(np.log(first[valid] / second[valid])))
        assert errors
        return float(np.mean(errors))

    before = mean_log_seam_mismatch(depths)
    aligned, _ = align_depth_maps(depths)
    corrected, diagnostics = constrain_depth_maps_to_room(
        depths, room_height_prior_m=2.6
    )
    after = mean_log_seam_mismatch(corrected)

    assert diagnostics["vertical_constraints_applied"] is True
    assert diagnostics["estimated_room_height_m"] == pytest.approx(2.6)
    assert after < before * 0.1

    global_scale = diagnostics["global_room_scale_exact"]
    assert global_scale > 0
    for direction in EXPECTED_DIRECTIONS:
        assert corrected[direction].shape == depths[direction].shape
        assert np.isfinite(corrected[direction]).all()
        assert (corrected[direction] > 0).all()
        np.testing.assert_allclose(
            corrected[direction],
            aligned[direction] * global_scale,
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_array_equal(depths[direction], originals[direction])


@pytest.mark.parametrize(
    "unrepresentable",
    [
        pytest.param(np.finfo(np.float64).max, id="float32-overflow"),
        pytest.param(np.nextafter(0.0, 1.0), id="float32-underflow"),
    ],
)
def test_room_constraint_rejects_finite_values_not_safely_representable_as_float32(
    unrepresentable,
):
    depths = make_scene()
    depths["front"] = np.full((96, 96), unrepresentable, dtype=np.float64)

    with pytest.raises(ValueError, match="safely as float32"):
        constrain_depth_maps_to_room(depths)


def _identity_alignment(depth_maps, **kwargs):
    """Keep room-scaling tests independent of the alignment solver."""
    return (
        {
            direction: depth.copy()
            for direction, depth in depth_maps.items()
        },
        {
            direction: 1.0
            for direction in EXPECTED_DIRECTIONS
        },
    )


def test_global_room_scale_rejects_float32_overflow(monkeypatch):
    monkeypatch.setattr(
        "app.vision.room_layout.align_depth_maps",
        _identity_alignment,
    )

    depths = make_scene()
    depths["up"][:] = 0.5
    depths["down"][:] = 0.5

    # More than 15% of this face is extreme, so the far-tail cap
    # intentionally does not remove these values.
    depths["front"].flat[:1600] = np.float32(
        np.finfo(np.float32).max * 0.9
    )

    with pytest.raises(ValueError, match="(?i)global room scale"):
        constrain_depth_maps_to_room(depths, room_height_prior_m=2.6)


def test_global_room_scale_rejects_float32_underflow(monkeypatch):
    monkeypatch.setattr(
        "app.vision.room_layout.align_depth_maps",
        _identity_alignment,
    )

    depths = make_scene(depth=np.float32(1e38))

    # These nonzero subnormal values are not far-depth outliers.
    depths["front"].flat[:1600] = np.nextafter(
        np.float32(0.0),
        np.float32(1.0),
    )

    with pytest.raises(ValueError, match="(?i)global room scale"):
        constrain_depth_maps_to_room(depths, room_height_prior_m=2.6)


def test_global_room_scale_preserves_nonfinite_depth_pixels(monkeypatch):
    monkeypatch.setattr(
        "app.vision.room_layout.align_depth_maps",
        _identity_alignment,
    )

    depths = make_scene()
    depths["front"].flat[0] = np.nan
    depths["front"].flat[1] = np.inf
    depths["front"].flat[2] = -np.inf

    original = depths["front"].copy()

    corrected, diagnostics = constrain_depth_maps_to_room(
        depths,
        room_height_prior_m=2.6,
    )

    assert diagnostics["vertical_constraints_applied"] is True
    assert diagnostics["global_room_scale_exact"] > 0

    assert np.isnan(corrected["front"].flat[0])
    assert np.isposinf(corrected["front"].flat[1])
    assert np.isneginf(corrected["front"].flat[2])

    np.testing.assert_array_equal(
        depths["front"],
        original,
    )
