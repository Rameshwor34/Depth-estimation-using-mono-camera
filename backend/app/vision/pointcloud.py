"""Back-project metric cube-face depth maps into a colored room point cloud."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image

from app.vision.panorama_projection import get_face_basis

FACE_SEAMS = (
    ("front", "right", "right", "left", False),
    ("front", "left", "left", "right", False),
    ("back", "right", "left", "left", False),
    ("back", "left", "right", "right", False),
    ("front", "top", "up", "bottom", False),
    ("front", "bottom", "down", "top", False),
    ("right", "top", "up", "right", True),
    ("right", "bottom", "down", "right", False),
    ("back", "top", "up", "top", True),
    ("back", "bottom", "down", "bottom", True),
    ("left", "top", "up", "left", False),
    ("left", "bottom", "down", "left", True),
)


def _validated_rgb_colors(colors: np.ndarray) -> np.ndarray:
    """Validate real numeric RGB channels and return uint8 values."""
    values = np.asarray(colors)

    if values.dtype.kind not in "iuf":
        raise ValueError("colors must contain real numeric RGB channels")

    if values.dtype.kind == "f":
        if (
            not np.isfinite(values).all()
            or np.any(values < 0)
            or np.any(values > 255)
            or not np.equal(values, np.floor(values)).all()
        ):
            raise ValueError(
                "colors must contain integer RGB channels in the range 0-255"
            )
    elif np.any(values < 0) or np.any(values > 255):
        raise ValueError(
            "colors must contain integer RGB channels in the range 0-255"
        )

    return values.astype(np.uint8)


def _validated_triangle_indices(
    triangles: np.ndarray,
    vertex_count: int,
    *,
    max_index: int,
    output_dtype: np.dtype,
) -> np.ndarray:
    """Validate real integral triangle indices before converting their dtype."""
    values = np.asarray(triangles)

    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("triangles must have shape (M, 3)")

    if values.dtype.kind not in "iuf":
        raise ValueError("triangle indices must be real numeric values")

    if values.dtype.kind == "f":
        if (
            not np.isfinite(values).all()
            or not np.equal(values, np.floor(values)).all()
        ):
            raise ValueError("triangle indices must be finite integers")

    if (
        np.any(values < 0)
        or np.any(values >= vertex_count)
        or np.any(values > max_index)
    ):
        raise ValueError(
            "triangle indices are outside the vertex array or index range"
        )

    return values.astype(output_dtype)


def _validate_positive_integer(value: int, name: str) -> None:
    """Reject Boolean and non-integral values for count parameters."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer")


def _validated_depth_map(depth_map: np.ndarray, direction: str) -> np.ndarray:
    """Convert a real numeric depth map to float32 without losing finite values."""
    try:
        values = np.asarray(depth_map)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Depth map for {direction} must be a non-empty 2D real numeric array"
        ) from exc

    if values.dtype.kind not in "iuf":
        raise ValueError(
            f"Depth map for {direction} must contain real numeric values"
        )

    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(
            f"Depth map for {direction} must be a non-empty 2D array"
        )

    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            depth = values.astype(np.float32, copy=False)
            finite_source = np.isfinite(values)
            lost_finite_values = finite_source & ~np.isfinite(depth)
            underflowed_values = finite_source & (values != 0) & (depth == 0)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Depth map for {direction} must contain values representable safely as float32"
        ) from exc

    if np.any(lost_finite_values) or np.any(underflowed_values):
        raise ValueError(
            f"Depth map for {direction} contains finite values not representable safely as float32"
        )

    return depth


def _face_edge(array: np.ndarray, side: str) -> np.ndarray:
    """Extract one edge from a sampled face grid."""
    return {
        "top": array[0, ...],
        "bottom": array[-1, ...],
        "left": array[:, 0, ...],
        "right": array[:, -1, ...],
    }[side]


def align_depth_maps(
    depth_maps: Mapping[str, np.ndarray],
    *,
    fov_degrees: float = 90.0,
    stride: int = 3,
    bins_per_edge: int = 8,
    gradient_damping: float = 1.0,
    side_vertical_damping: float = 1e3,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Fit per-face planar log-scale corrections so shared cube edges agree.

    The six views share camera position and their edge pixels point in nearly
    the same world directions. Each face gets ``exp(a + b*u + c*v)`` over its
    normalized image coordinates, fitted to binned median range ratios along
    the 12 shared edges. The linear term absorbs smooth tilts in a face's
    prediction (e.g. a floor seen from above); ``gradient_damping`` keeps it
    small when edges do not demand it. Side faces may only tilt horizontally,
    which keeps walls vertical. Returned factors are the center scales
    ``exp(a)`` with a geometric mean of one.
    """
    directions = ["front", "right", "back", "left", "up", "down"]
    if set(depth_maps) != set(directions):
        raise ValueError("Depth maps must contain all six panorama directions")

    face_shapes = {
        direction: _validated_depth_map(depth_maps[direction], direction).shape
        for direction in directions
    }
    if len(set(face_shapes.values())) != 1 or len(next(iter(face_shapes.values()))) != 2:
        raise ValueError("All six depth maps must share one square shape")
    face_shape = next(iter(face_shapes.values()))
    if face_shape[0] != face_shape[1]:
        raise ValueError("All six depth maps must share one square shape")

    _validate_positive_integer(stride, "stride")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")
    _validate_positive_integer(bins_per_edge, "bins_per_edge")
    if not np.isfinite(gradient_damping) or gradient_damping <= 0:
        raise ValueError("gradient_damping must be positive and finite")
    if not np.isfinite(side_vertical_damping) or side_vertical_damping < 0:
        raise ValueError("side_vertical_damping must be finite and non-negative")

    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))
    radial_grids: dict[str, np.ndarray] = {}
    coordinate_grids: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for direction in directions:
        full = _validated_depth_map(depth_maps[direction], direction)
        rows = np.arange(0, full.shape[0], stride, dtype=np.float32)
        columns = np.arange(0, full.shape[1], stride, dtype=np.float32)
        u, v = np.meshgrid(
            2.0 * (columns + 0.5) / full.shape[1] - 1.0,
            1.0 - 2.0 * (rows + 0.5) / full.shape[0],
        )
        x, y = u * tangent, v * tangent
        # Promote before radial multiplication: valid float32 depths near
        # their maximum can overflow when multiplied by the ray-length factor.
        radial_grids[direction] = full[::stride, ::stride].astype(
            np.float64
        ) * np.sqrt(1.0 + x.astype(np.float64) ** 2 + y.astype(np.float64) ** 2)
        coordinate_grids[direction] = (u, v)

    equations: list[np.ndarray] = []
    targets: list[float] = []
    for first, first_side, second, second_side, reverse_second in FACE_SEAMS:
        first_range = _face_edge(radial_grids[first], first_side)
        second_range = _face_edge(radial_grids[second], second_side)
        first_u, first_v = (_face_edge(grid, first_side) for grid in coordinate_grids[first])
        second_u, second_v = (_face_edge(grid, second_side) for grid in coordinate_grids[second])
        if reverse_second:
            second_range, second_u, second_v = second_range[::-1], second_u[::-1], second_v[::-1]
        valid = (
            np.isfinite(first_range)
            & np.isfinite(second_range)
            & (first_range > 0.05)
            & (second_range > 0.05)
        )
        first_index = directions.index(first)
        second_index = directions.index(second)
        for segment in np.array_split(np.arange(len(first_range)), bins_per_edge):
            segment = segment[valid[segment]]
            if len(segment) < 4:
                continue
            row = np.zeros(3 * len(directions), dtype=np.float64)
            row[3 * first_index : 3 * first_index + 3] += (
                1.0, first_u[segment].mean(), first_v[segment].mean()
            )
            row[3 * second_index : 3 * second_index + 3] -= (
                1.0, second_u[segment].mean(), second_v[segment].mean()
            )
            equations.append(row)
            # Keep ratios and logarithms in float64 as well; float32 division
            # can overflow even when both radial ranges are finite.
            ratio = second_range[segment].astype(np.float64) / first_range[segment].astype(
                np.float64
            )
            targets.append(float(np.median(np.log(ratio))))

    if len(equations) < len(directions) - 1:
        raise ValueError("Too few valid shared edges to align the six depth maps")

    gauge = np.zeros((1, 3 * len(directions)), dtype=np.float64)
    gauge[0, 0::3] = 1.0
    damping = np.zeros((2 * len(directions), 3 * len(directions)), dtype=np.float64)
    for index, direction in enumerate(directions):
        damping[2 * index, 3 * index + 1] = gradient_damping
        # A vertical ramp on a side face leans its walls off vertical (measured
        # ~3.5 deg on the sample), so only up/down may tilt along v.
        vertical_damping = gradient_damping if direction in ("up", "down") else side_vertical_damping
        damping[2 * index + 1, 3 * index + 2] = vertical_damping
    design_matrix = np.vstack((np.stack(equations), gauge, damping))
    target_vector = np.concatenate((targets, np.zeros(1 + len(damping))))

    if side_vertical_damping == 0.0:
        # With no side-face vertical damping, the seam system has one
        # unidentifiable mode coupling the four side slopes to up/down
        # offsets. Fix that mode symmetrically without penalizing seam fit:
        # the four side-face vertical slopes must sum to zero.
        parameter_count = 3 * len(directions)
        dependent_index = 3 * directions.index("left") + 2
        free_indices = [
            index for index in range(parameter_count)
            if index != dependent_index
        ]
        free_columns = {
            parameter_index: column
            for column, parameter_index in enumerate(free_indices)
        }

        transform = np.zeros(
            (parameter_count, len(free_indices)),
            dtype=np.float64,
        )
        transform[free_indices, np.arange(len(free_indices))] = 1.0

        side_vertical_indices = [
            3 * directions.index(direction) + 2
            for direction in ("front", "right", "back")
        ]
        for index in side_vertical_indices:
            transform[dependent_index, free_columns[index]] = -1.0

        reduced_parameters = np.linalg.lstsq(
            design_matrix @ transform,
            target_vector,
            rcond=None,
        )[0]
        parameters = (transform @ reduced_parameters).reshape(
            len(directions), 3
        )
    else:
        # Preserve the existing full-parameter solve whenever side-face
        # vertical damping is positive.
        parameters = np.linalg.lstsq(
            design_matrix,
            target_vector,
            rcond=None,
        )[0].reshape(len(directions), 3)
    if not np.isfinite(parameters).all():
        raise ValueError("Depth alignment produced non-finite correction parameters")

    # Scale before averaging so summing large finite offsets cannot overflow.
    offset_mean = np.sum(parameters[:, 0] / len(directions))
    parameters[:, 0] -= offset_mean
    if not np.isfinite(parameters).all():
        raise ValueError("Depth alignment produced non-finite centered parameters")

    aligned: dict[str, np.ndarray] = {}
    scale_factors: dict[str, float] = {}
    float32_max = np.finfo(np.float32).max

    for index, direction in enumerate(directions):
        full = _validated_depth_map(depth_maps[direction], direction)
        u, v = np.meshgrid(
            2.0 * (np.arange(full.shape[1], dtype=np.float32) + 0.5) / full.shape[1] - 1.0,
            1.0 - 2.0 * (np.arange(full.shape[0], dtype=np.float32) + 0.5) / full.shape[0],
        )
        offset, slope_u, slope_v = parameters[index]
        log_correction = offset + slope_u * u + slope_v * v

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            correction = np.exp(log_correction)

        if not np.isfinite(correction).all() or np.any(correction <= 0.0):
            raise ValueError(
                f"Depth alignment correction for {direction} is numerically unsafe"
            )

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            corrected_values = full.astype(np.float64) * correction
            corrected_float32 = corrected_values.astype(np.float32)

        finite_input = np.isfinite(full)
        if (
            np.any(finite_input & ~np.isfinite(corrected_values))
            or np.any(finite_input & (np.abs(corrected_values) > float32_max))
            or np.any(finite_input & ~np.isfinite(corrected_float32))
            or np.any(
                finite_input
                & (full != 0.0)
                & (corrected_float32 == 0.0)
            )
        ):
            raise ValueError(
                f"Aligned depth map for {direction} cannot be represented safely as float32"
            )

        aligned[direction] = corrected_float32

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            center_scale = float(np.exp(offset))
        if not np.isfinite(center_scale) or center_scale <= 0.0:
            raise ValueError(
                f"Depth alignment scale factor for {direction} is not finite and positive"
            )
        scale_factors[direction] = center_scale

    return aligned, scale_factors


def stitch_point_cloud(
    views: Mapping[str, Image.Image],
    depth_maps: Mapping[str, np.ndarray],
    *,
    fov_degrees: float = 90.0,
    stride: int = 3,
    max_depth_m: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project all face depth maps into shared XYZ coordinates.

    Depth Anything V2's metric output is camera-axis depth in meters. The
    perspective ray offsets are therefore scaled by depth before each face's
    camera basis transforms points into the panorama's common coordinate frame.
    """
    if set(views) != set(depth_maps):
        raise ValueError("RGB views and depth maps must have matching directions")
    _validate_positive_integer(stride, "stride")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")
    if not np.isfinite(max_depth_m) or max_depth_m <= 0:
        raise ValueError("max_depth_m must be positive and finite")

    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))
    point_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []

    for direction, image in views.items():
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        depth = _validated_depth_map(depth_maps[direction], direction)
        height, width = depth.shape
        if (height, width) != rgb.shape[:2]:
            raise ValueError(f"Depth and RGB dimensions do not match for {direction}")

        rows = np.arange(0, height, stride, dtype=np.float32)
        columns = np.arange(0, width, stride, dtype=np.float32)
        column_grid, row_grid = np.meshgrid(columns, rows)
        sampled_depth = depth[::stride, ::stride]
        valid = (
            np.isfinite(sampled_depth)
            & (sampled_depth > 0.05)
            & (sampled_depth <= max_depth_m)
        )
        if not valid.any():
            continue

        depth_values = sampled_depth[valid]
        camera_x = (
            (2.0 * (column_grid[valid] + 0.5) / width - 1.0)
            * tangent
            * depth_values
        )
        camera_y = (
            (1.0 - 2.0 * (row_grid[valid] + 0.5) / height)
            * tangent
            * depth_values
        )
        forward, camera_right, camera_up = (
            np.asarray(axis, dtype=np.float32) for axis in get_face_basis(direction)
        )
        xyz = (
            depth_values[:, None] * forward
            + camera_x[:, None] * camera_right
            + camera_y[:, None] * camera_up
        )
        colors = rgb[::stride, ::stride][valid]
        point_parts.append(xyz.astype(np.float32, copy=False))
        color_parts.append(colors)

    if not point_parts:
        raise ValueError("No valid depth samples were available for the point cloud")
    return np.concatenate(point_parts), np.concatenate(color_parts)


def _smooth_depth_mask(depth: np.ndarray, valid: np.ndarray, max_neighbor_jump: float) -> np.ndarray:
    """Valid pixels whose log-depth is within ``max_neighbor_jump`` of all 4-neighbors.

    Monocular depth blurs object boundaries, so pixels failing this test sit on
    the ray between foreground and background ("flying pixels").
    """
    log_depth = np.log(np.where(valid, depth, np.float32(1.0)))
    ok_v = valid[1:, :] & valid[:-1, :] & (np.abs(log_depth[1:, :] - log_depth[:-1, :]) <= max_neighbor_jump)
    ok_h = valid[:, 1:] & valid[:, :-1] & (np.abs(log_depth[:, 1:] - log_depth[:, :-1]) <= max_neighbor_jump)
    smooth = valid.copy()
    smooth[1:, :] &= ok_v
    smooth[:-1, :] &= ok_v
    smooth[:, 1:] &= ok_h
    smooth[:, :-1] &= ok_h
    return smooth


from app.vision.parallel import map_ordered  # noqa: E402
from app.vision.room_shell import _face_rays  # noqa: E402


def _central_difference(channel: np.ndarray, axis: int) -> np.ndarray:
    """``np.gradient(channel, axis=axis)`` for a 2-D array (unit spacing, first-order edges).

    The same operations in the same order as NumPy's implementation, so the result is
    bit-identical, without its per-call generality. Needs at least 2 samples along ``axis``.
    """
    out = np.empty_like(channel)
    if axis == 0:
        np.subtract(channel[2:], channel[:-2], out=out[1:-1])
        np.divide(out[1:-1], 2.0, out=out[1:-1])
        np.subtract(channel[1], channel[0], out=out[0])
        np.subtract(channel[-1], channel[-2], out=out[-1])
    else:
        np.subtract(channel[:, 2:], channel[:, :-2], out=out[:, 1:-1])
        np.divide(out[:, 1:-1], 2.0, out=out[:, 1:-1])
        np.subtract(channel[:, 1], channel[:, 0], out=out[:, 0])
        np.subtract(channel[:, -1], channel[:, -2], out=out[:, -1])
    return out


def _dense_face_samples(
    depth: np.ndarray, rays: np.ndarray, smooth: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Points and normals (float32, shape (N, 3)) of the ``smooth`` pixels of one face.

    Channel-planar equivalent of the organized-grid computation: central differences,
    ``np.cross`` and ``np.linalg.norm`` are written out elementwise in the same operation
    order, and the per-pixel normalize/orient steps run on the kept pixels only (they are
    elementwise, so gathering first does not change any value). Needs height, width >= 2.
    """
    grid = [depth * rays[..., channel] for channel in range(3)]
    rows = [_central_difference(channel, 0) for channel in grid]
    cols = [_central_difference(channel, 1) for channel in grid]
    normal_x = cols[1] * rows[2] - cols[2] * rows[1]
    normal_y = cols[2] * rows[0] - cols[0] * rows[2]
    normal_z = cols[0] * rows[1] - cols[1] * rows[0]
    del rows, cols
    selected = np.flatnonzero(smooth)
    gx, gy, gz = (channel.reshape(-1)[selected] for channel in grid)
    nx, ny, nz = (channel.reshape(-1)[selected] for channel in (normal_x, normal_y, normal_z))
    norm = nx * nx
    norm += ny * ny
    norm += nz * nz
    np.sqrt(norm, out=norm)
    np.maximum(norm, 1e-12, out=norm)
    nx /= norm
    ny /= norm
    nz /= norm
    facing = nx * gx
    facing += ny * gy
    facing += nz * gz
    flip = facing > 0
    np.negative(nx, out=nx, where=flip)
    np.negative(ny, out=ny, where=flip)
    np.negative(nz, out=nz, where=flip)
    points = np.empty((len(selected), 3), dtype=np.float32)
    normals = np.empty((len(selected), 3), dtype=np.float32)
    for channel, (point_values, normal_values) in enumerate(((gx, nx), (gy, ny), (gz, nz))):
        points[:, channel] = point_values
        normals[:, channel] = normal_values
    return points, normals


def build_dense_point_cloud(
    views: Mapping[str, Image.Image],
    depth_maps: Mapping[str, np.ndarray],
    *,
    fov_degrees: float = 90.0,
    max_depth_m: float = 20.0,
    max_neighbor_jump: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Back-project every depth pixel, dropping smeared depth-edge samples.

    Monocular depth blurs object boundaries, so pixels there land on the ray
    between foreground and background ("flying pixels"). A pixel is dropped
    when its log-depth differs from any 4-neighbor by more than
    ``max_neighbor_jump``. Normals come from the organized grid and are
    oriented toward the capture point. Returns points, colors, normals and
    the number of samples removed as depth-edge smear.
    """
    if set(views) != set(depth_maps):
        raise ValueError("RGB views and depth maps must have matching directions")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")
    if not np.isfinite(max_neighbor_jump) or max_neighbor_jump <= 0:
        raise ValueError("max_neighbor_jump must be positive and finite")

    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))

    def process_face(item: tuple[str, Image.Image]):
        direction, image = item
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        depth = _validated_depth_map(depth_maps[direction], direction)
        height, width = depth.shape
        if (height, width) != rgb.shape[:2]:
            raise ValueError(f"Depth and RGB dimensions do not match for {direction}")

        valid = np.isfinite(depth) & (depth > 0.05) & (depth <= max_depth_m)
        smooth = _smooth_depth_mask(depth, valid, max_neighbor_jump)
        removed_here = int(np.count_nonzero(valid & ~smooth))
        depth = np.where(valid, depth, 0.0).astype(np.float32)

        forward, camera_right, camera_up = (
            np.asarray(axis, dtype=np.float32) for axis in get_face_basis(direction)
        )
        # Same expression as the inline ray construction, cached per face size.
        rays = _face_rays(direction, height, width, fov_degrees)
        if height >= 2 and width >= 2:
            points, normals = _dense_face_samples(depth, rays, smooth)
        else:
            grid = depth[..., None] * rays
            if height >= 2:
                along_rows = np.gradient(grid, axis=0)
            else:
                along_rows = (
                    depth[..., None]
                    * (-2.0 * tangent / height)
                    * camera_up
                )

            if width >= 2:
                along_columns = np.gradient(grid, axis=1)
            else:
                along_columns = (
                    depth[..., None]
                    * (2.0 * tangent / width)
                    * camera_right
                )
            normals = np.cross(along_columns, along_rows)
            normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-12)
            facing_away = np.sum(normals * grid, axis=2) > 0
            normals[facing_away] *= -1.0
            points = grid[smooth].astype(np.float32, copy=False)
            normals = normals[smooth].astype(np.float32, copy=False)

        return (
            points,
            rgb[smooth],
            normals,
            removed_here,
        )

    faces = map_ordered(process_face, list(views.items()))
    removed = sum(face[3] for face in faces)
    points = np.concatenate([face[0] for face in faces])
    if len(points) == 0:
        raise ValueError("No valid depth samples were available for the point cloud")
    return (
        points,
        np.concatenate([face[1] for face in faces]),
        np.concatenate([face[2] for face in faces]),
        removed,
    )


def save_ply(
    points: np.ndarray,
    colors: np.ndarray,
    output_path: Path,
    normals: np.ndarray | None = None,
) -> int:
    """Write an XYZRGB (optionally with normals) binary PLY and return its vertex count."""
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if colors.shape != points.shape:
        raise ValueError("colors must have shape (N, 3) to match points")
    colors = _validated_rgb_colors(colors)
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float32)
        if normals.shape != points.shape or not np.isfinite(normals).all():
            raise ValueError("normals must be finite with shape (N, 3) to match points")
    if len(points) == 0:
        raise ValueError("cannot write a PLY file with no vertices")
    if not np.isfinite(points).all():
        raise ValueError("points must all be finite")

    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if normals is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    vertex_data = np.empty(len(points), dtype=fields)
    for coordinate, channel in zip(("x", "y", "z"), range(3)):
        vertex_data[coordinate] = points[:, channel]
    if normals is not None:
        for coordinate, channel in zip(("nx", "ny", "nz"), range(3)):
            vertex_data[coordinate] = normals[:, channel]
    for color_name, channel in zip(("red", "green", "blue"), range(3)):
        vertex_data[color_name] = colors[:, channel]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        + ("property float nx\nproperty float ny\nproperty float nz\n" if normals is not None else "")
        + "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with output_path.open("wb") as ply_file:
        ply_file.write(header.encode("ascii"))
        vertex_data.tofile(ply_file)
    return len(points)


def stitch_surface_mesh(
    views: Mapping[str, Image.Image],
    depth_maps: Mapping[str, np.ndarray],
    *,
    fov_degrees: float = 90.0,
    stride: int = 3,
    max_depth_m: float = 20.0,
    max_neighbor_jump: float = 0.05,
    seam_tolerance_m: float = 0.15,
    seam_tolerance_ratio: float = 0.04,
    max_stretch: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Create an edge-aware triangle mesh from the organized RGB-D face grids.

    Vertices on depth edges (see :func:`build_dense_point_cloud`) are dropped,
    and a triangle is kept only if its log-depth span is at most
    ``max_neighbor_jump`` per cardinal pixel step. The triangle-scale
    log-depth limit is conservatively ``2 * stride * max_neighbor_jump``:
    the longest diagonal can accumulate changes across both image axes.
    This scale-free test keeps triangles from stretching across object
    or wall edges at any room scale.
    Triangles whose longest edge exceeds ``max_stretch`` times their pixel
    footprint (surfaces seen beyond ~80 deg from head-on) are dropped too:
    blurred depth turns object boundaries into such sheets, and true grazing
    surfaces have almost no image support. Face boundaries remain separate
    patches; this function does not claim to make a watertight volume.

    Faces are meshed independently (concurrently when workers are available)
    with face-local vertex indices; global offsets are applied in input order
    afterwards, so vertex and triangle order match a sequential run exactly.
    """
    if set(views) != set(depth_maps):
        raise ValueError("RGB views and depth maps must have matching directions")
    _validate_positive_integer(stride, "stride")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")
    if not np.isfinite(max_depth_m) or max_depth_m <= 0:
        raise ValueError("max_depth_m must be positive and finite")
    if not np.isfinite(max_neighbor_jump) or max_neighbor_jump <= 0:
        raise ValueError("max_neighbor_jump must be positive and finite")
    # A diagonal triangle spans stride pixels along each image axis.
    # With a four-neighbour per-pixel bound, the conservative path length
    # is 2*stride, not sqrt(2)*stride.
    jump_limit = max_neighbor_jump * stride * 2.0
    if not np.isfinite(seam_tolerance_m) or seam_tolerance_m < 0:
        raise ValueError("seam_tolerance_m must be finite and non-negative")
    if not np.isfinite(seam_tolerance_ratio) or seam_tolerance_ratio < 0:
        raise ValueError("seam_tolerance_ratio must be finite and non-negative")
    # Positive infinity is intentionally supported by comparison scripts.
    if np.isnan(max_stretch) or max_stretch <= 0:
        raise ValueError("max_stretch must be positive and not NaN")

    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))
    top_left = (slice(None, -1), slice(None, -1))
    top_right = (slice(None, -1), slice(1, None))
    bottom_left = (slice(1, None), slice(None, -1))
    bottom_right = (slice(1, None), slice(1, None))

    def mesh_face(item: tuple[str, Image.Image]):
        direction, image = item
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        depth = _validated_depth_map(depth_maps[direction], direction)
        height, width = depth.shape
        if (height, width) != rgb.shape[:2]:
            raise ValueError(f"Depth and RGB dimensions do not match for {direction}")

        rows = np.arange(0, height, stride, dtype=np.float32)
        columns = np.arange(0, width, stride, dtype=np.float32)
        column_grid, row_grid = np.meshgrid(columns, rows)
        sampled_depth = depth[::stride, ::stride]
        full_valid = np.isfinite(depth) & (depth > 0.05) & (depth <= max_depth_m)
        valid = _smooth_depth_mask(depth, full_valid, max_neighbor_jump)[::stride, ::stride]
        if not valid.any():
            return None, None, None, np.full(sampled_depth.shape, -1, dtype=np.int64)

        depth_values = sampled_depth[valid]
        camera_x = (
            (2.0 * (column_grid[valid] + 0.5) / width - 1.0)
            * tangent
            * depth_values
        )
        camera_y = (
            (1.0 - 2.0 * (row_grid[valid] + 0.5) / height)
            * tangent
            * depth_values
        )
        forward, camera_right, camera_up = (
            np.asarray(axis, dtype=np.float32) for axis in get_face_basis(direction)
        )
        xyz = (
            depth_values[:, None] * forward
            + camera_x[:, None] * camera_right
            + camera_y[:, None] * camera_up
        ).astype(np.float32, copy=False)
        colors = rgb[::stride, ::stride][valid]

        # Face-local vertex ids; the caller adds the running offset afterwards.
        grid_indices = np.full(sampled_depth.shape, -1, dtype=np.int64)
        grid_indices[valid] = np.arange(np.count_nonzero(valid), dtype=np.int64)

        # Organized views replace per-triangle gathers, and each pixel's log
        # depth is computed once instead of once per incident triangle.
        xyz_grid = np.zeros(sampled_depth.shape + (3,), dtype=np.float32)
        xyz_grid[valid] = xyz
        log_depth = np.log(np.where(valid, sampled_depth, 1.0))
        pixel_angle = 2.0 * tangent / width * stride

        def keep_triangles(corner_a, corner_b, corner_c) -> np.ndarray:
            all_vertices_valid = valid[corner_a] & valid[corner_b] & valid[corner_c]
            log_a, log_b, log_c = log_depth[corner_a], log_depth[corner_b], log_depth[corner_c]
            log_span = (
                np.maximum(np.maximum(log_a, log_b), log_c)
                - np.minimum(np.minimum(log_a, log_b), log_c)
            )
            a, b, c = xyz_grid[corner_a], xyz_grid[corner_b], xyz_grid[corner_c]
            longest = np.sqrt(
                np.maximum.reduce(
                    [
                        np.einsum("...i,...i->...", b - a, b - a),
                        np.einsum("...i,...i->...", c - b, c - b),
                        np.einsum("...i,...i->...", a - c, a - c),
                    ]
                )
            )
            # Diagonal of a pixel cell at this range; a plane at angle theta stretches it by 1/cos(theta).
            footprint = np.sqrt(2.0) * pixel_angle * np.linalg.norm((a + b + c) / 3.0, axis=-1)
            return (
                all_vertices_valid
                & (log_span <= jump_limit)
                & (longest <= max_stretch * np.maximum(footprint, 1e-9))
            )

        # The reconstruction is viewed from the panorama origin, inside the
        # room. Row indices increase downward, so this order points normals
        # away from the capture point and hides interior surfaces under
        # single-sided rendering. Reverse each triangle to face the camera.
        keep_first = keep_triangles(top_left, bottom_right, bottom_left)
        keep_second = keep_triangles(top_left, top_right, bottom_right)
        corner_ids = {
            "tl": grid_indices[top_left],
            "tr": grid_indices[top_right],
            "bl": grid_indices[bottom_left],
            "br": grid_indices[bottom_right],
        }
        faces = np.concatenate(
            (
                np.stack(
                    (
                        corner_ids["tl"][keep_first],
                        corner_ids["br"][keep_first],
                        corner_ids["bl"][keep_first],
                    ),
                    axis=-1,
                ),
                np.stack(
                    (
                        corner_ids["tl"][keep_second],
                        corner_ids["tr"][keep_second],
                        corner_ids["br"][keep_second],
                    ),
                    axis=-1,
                ),
            ),
            axis=0,
        )
        return xyz, colors, faces, grid_indices

    items = list(views.items())
    outcomes = map_ordered(mesh_face, items)

    point_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    triangle_parts: list[np.ndarray] = []
    face_grids: dict[str, np.ndarray] = {}
    vertex_offset = 0
    for (direction, _), (xyz, colors, faces, grid_indices) in zip(items, outcomes):
        if xyz is None:
            face_grids[direction] = grid_indices
            continue
        grid_indices[grid_indices >= 0] += vertex_offset
        face_grids[direction] = grid_indices
        point_parts.append(xyz)
        color_parts.append(colors)
        if len(faces):
            triangle_parts.append(faces + vertex_offset)
        vertex_offset += len(xyz)

    if not point_parts or not triangle_parts:
        raise ValueError("Not enough valid neighboring depth samples to form a mesh")
    points = np.concatenate(point_parts)
    colors = np.concatenate(color_parts)
    triangles = np.concatenate(triangle_parts)
    points, colors, triangles, welded_count = _weld_cube_seams(
        points,
        colors,
        triangles,
        face_grids,
        seam_tolerance_m=seam_tolerance_m,
        seam_tolerance_ratio=seam_tolerance_ratio,
    )
    return points, colors, triangles, welded_count


def _weld_cube_seams(
    points: np.ndarray,
    colors: np.ndarray,
    triangles: np.ndarray,
    face_grids: Mapping[str, np.ndarray],
    *,
    seam_tolerance_m: float,
    seam_tolerance_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Merge only paired cube-edge samples whose reconstructed positions agree.

    Union-find runs only on vertices that appear in an accepted seam pair, so
    the cost scales with the seam length rather than the vertex count. The
    result is identical to the original dense implementation: ``second_root``
    is attached under ``first_root`` in the same order, merged groups are
    ordered by representative vertex index, and unused vertices are dropped.
    """
    vertex_count = len(points)

    first_parts: list[np.ndarray] = []
    second_parts: list[np.ndarray] = []
    for first, first_side, second, second_side, reverse_second in FACE_SEAMS:
        first_grid = face_grids[first]
        second_grid = face_grids[second]
        first_ids = _face_edge(first_grid, first_side)
        second_ids = _face_edge(second_grid, second_side)
        if len(first_ids) != len(second_ids):
            continue
        if reverse_second:
            second_ids = second_ids[::-1]
        valid = (first_ids >= 0) & (second_ids >= 0)
        first_ids = first_ids[valid]
        second_ids = second_ids[valid]
        if len(first_ids) == 0:
            continue
        gaps = np.linalg.norm(points[first_ids] - points[second_ids], axis=1)
        first_ranges = np.linalg.norm(points[first_ids], axis=1)
        second_ranges = np.linalg.norm(points[second_ids], axis=1)
        tolerances = seam_tolerance_m + seam_tolerance_ratio * np.minimum(
            first_ranges,
            second_ranges,
        )
        accepted = gaps <= tolerances
        first_parts.append(first_ids[accepted])
        second_parts.append(second_ids[accepted])

    # Sparse union-find over accepted pairs only (same union order as before).
    parent: dict[int, int] = {}

    def find(vertex: int) -> int:
        root = vertex
        while True:
            up = parent.get(root, root)
            if up == root:
                break
            root = up
        while vertex != root:
            next_vertex = parent[vertex]
            parent[vertex] = root
            vertex = next_vertex
        return root

    welded_count = 0
    for first_ids, second_ids in zip(first_parts, second_parts):
        for first_id, second_id in zip(first_ids.tolist(), second_ids.tolist()):
            first_root = find(first_id)
            second_root = find(second_id)
            if first_root != second_root:
                parent[second_root] = first_root
                welded_count += 1

    # The keys of ``parent`` are exactly the merged-away vertices; every other
    # vertex is its own root, so roots are only resolved for the keys.
    non_roots = np.fromiter(parent.keys(), dtype=np.int64, count=len(parent))
    non_root_roots = np.fromiter(
        (find(v) for v in non_roots.tolist()), dtype=np.int64, count=len(non_roots)
    )
    if first_parts:
        involved = np.unique(np.concatenate(first_parts + second_parts)).astype(
            np.int64, copy=False
        )
    else:
        involved = np.empty(0, dtype=np.int64)
    involved_roots = involved.copy()
    involved_roots[np.searchsorted(involved, non_roots)] = non_root_roots

    # A vertex survives iff it is a root. cumsum(keep) - 1 is exactly the rank
    # np.unique(roots, return_inverse=True) would assign to each root. intp
    # indices avoid NumPy's hidden int32 -> intp copy on every gather.
    keep = np.ones(vertex_count, dtype=bool)
    keep[non_roots] = False
    group_count = vertex_count - len(non_roots)
    inverse = np.cumsum(keep, dtype=np.intp)
    inverse -= 1
    inverse[involved] = inverse[involved_roots]  # roots map to themselves

    merged_triangles = inverse[triangles]
    nondegenerate = (
        (merged_triangles[:, 0] != merged_triangles[:, 1])
        & (merged_triangles[:, 1] != merged_triangles[:, 2])
        & (merged_triangles[:, 0] != merged_triangles[:, 2])
    )
    if not nondegenerate.all():  # skip the 3M-row compress when nothing collapsed
        merged_triangles = merged_triangles[nondegenerate]
    if len(merged_triangles) == 0:
        raise ValueError("Seam welding removed all valid mesh triangles")

    # Drop vertices no surviving triangle references (mask, no sort).
    used = np.zeros(group_count, dtype=bool)
    used[merged_triangles.ravel()] = True
    all_used = bool(used.all())
    root_vertices = np.flatnonzero(keep)
    if all_used:
        compact_map = None
        selected = root_vertices
    else:
        compact_map = np.cumsum(used, dtype=np.int32)
        compact_map -= 1
        selected = root_vertices[used]

    # One gather per array; untouched vertices pass through unchanged.
    merged_points = points[selected].astype(np.float32, copy=False)
    if colors.dtype == np.uint8:
        merged_colors = colors[selected]
    else:
        merged_colors = np.clip(colors[selected].astype(np.float64), 0, 255).astype(np.uint8)

    # Only seam groups are averaged (ascending vertex order, like np.add.at).
    if len(involved):
        group_ids, local = np.unique(inverse[involved], return_inverse=True)
        local = local.reshape(-1)
        group_total = len(group_ids)
        counts = np.bincount(local, minlength=group_total).astype(np.float64)
        member_points = points[involved].astype(np.float64)
        member_colors = colors[involved].astype(np.float64)
        mean_points = np.empty((group_total, 3), dtype=np.float64)
        mean_colors = np.empty((group_total, 3), dtype=np.float64)
        for channel in range(3):
            mean_points[:, channel] = np.bincount(
                local, weights=member_points[:, channel], minlength=group_total
            )
            mean_colors[:, channel] = np.bincount(
                local, weights=member_colors[:, channel], minlength=group_total
            )
        mean_points /= counts[:, None]
        mean_colors /= counts[:, None]
        if all_used:
            targets = group_ids
        else:
            alive = used[group_ids]
            targets = compact_map[group_ids[alive]]
            mean_points = mean_points[alive]
            mean_colors = mean_colors[alive]
        merged_points[targets] = mean_points.astype(np.float32)
        merged_colors[targets] = np.clip(mean_colors, 0, 255).astype(np.uint8)

    if all_used:
        compact_triangles = merged_triangles.astype(np.int32)
    else:
        compact_triangles = compact_map[merged_triangles]
    return merged_points, merged_colors, compact_triangles, welded_count


def save_mesh_ply(
    points: np.ndarray,
    colors: np.ndarray,
    triangles: np.ndarray,
    output_path: Path,
) -> tuple[int, int]:
    """Write an indexed colored triangle mesh as a binary little-endian PLY."""
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors)
    triangles = np.asarray(triangles)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if colors.shape != points.shape:
        raise ValueError("colors must have shape (N, 3) to match points")
    colors = _validated_rgb_colors(colors)
    triangles = _validated_triangle_indices(
        triangles,
        len(points),
        max_index=np.iinfo(np.int32).max,
        output_dtype=np.int32,
    )
    if len(points) == 0 or len(triangles) == 0:
        raise ValueError("a surface mesh requires vertices and triangles")
    if not np.isfinite(points).all():
        raise ValueError("mesh vertices must all be finite")
    if triangles.min() < 0 or triangles.max() >= len(points):
        raise ValueError("triangle indices are outside the vertex array")

    vertex_data = np.empty(
        len(points),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    for coordinate, channel in zip(("x", "y", "z"), range(3)):
        vertex_data[coordinate] = points[:, channel]
    for color_name, channel in zip(("red", "green", "blue"), range(3)):
        vertex_data[color_name] = colors[:, channel]

    face_data = np.empty(
        len(triangles),
        dtype=[("count", "u1"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")],
    )
    face_data["count"] = 3
    face_data["a"], face_data["b"], face_data["c"] = triangles.T

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(triangles)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    with output_path.open("wb") as ply_file:
        ply_file.write(header.encode("ascii"))
        vertex_data.tofile(ply_file)
        face_data.tofile(ply_file)
    return len(points), len(triangles)


def preview_point_cloud(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    max_points: int = 6000,
) -> dict[str, list]:
    """Return a bounded-size colored point sample suitable for Plotly."""
    _validate_positive_integer(max_points, "max_points")
    if len(points) != len(colors):
        raise ValueError("points and colors must contain the same number of items")
    # Regularly sampling the flattened face grids creates visible stripes. A
    # fixed-seed uniform sample keeps the web preview spatially representative.
    rng = np.random.default_rng(42)
    indices = np.sort(
        rng.choice(len(points), size=min(len(points), max_points), replace=False)
    )
    sample_points = points[indices]
    sample_colors = colors[indices]
    hex_colors = ["#%02x%02x%02x" % tuple(color) for color in sample_colors]
    return {
        "x": sample_points[:, 0].round(3).tolist(),
        "y": sample_points[:, 1].round(3).tolist(),
        "z": sample_points[:, 2].round(3).tolist(),
        "colors": hex_colors,
        "depth": np.linalg.norm(sample_points, axis=1).round(3).tolist(),
    }


def preview_surface_mesh(
    points: np.ndarray,
    colors: np.ndarray,
    triangles: np.ndarray,
    *,
    max_triangles: int = 100000,
) -> dict[str, list]:
    """Return a compact indexed sample of mesh triangles for a web viewer."""
    _validate_positive_integer(max_triangles, "max_triangles")
    if len(points) != len(colors):
        raise ValueError("points and colors must contain the same number of items")
    if len(triangles) == 0:
        raise ValueError("mesh preview requires at least one triangle")
    triangles = _validated_triangle_indices(
        triangles,
        len(points),
        max_index=np.iinfo(np.int64).max,
        output_dtype=np.int64,
    )

    face_indices = np.linspace(
        0,
        len(triangles) - 1,
        num=min(len(triangles), max_triangles),
        dtype=np.int64,
    )
    sampled_triangles = triangles[face_indices].astype(np.int64, copy=False)
    used_vertices = np.unique(sampled_triangles)
    local_faces = np.searchsorted(used_vertices, sampled_triangles)
    sample_points = points[used_vertices]
    sample_colors = colors[used_vertices]
    hex_colors = ["#%02x%02x%02x" % tuple(color) for color in sample_colors]
    return {
        "x": sample_points[:, 0].round(3).tolist(),
        "y": sample_points[:, 1].round(3).tolist(),
        "z": sample_points[:, 2].round(3).tolist(),
        "colors": hex_colors,
        "i": local_faces[:, 0].tolist(),
        "j": local_faces[:, 1].tolist(),
        "k": local_faces[:, 2].tolist(),
    }
