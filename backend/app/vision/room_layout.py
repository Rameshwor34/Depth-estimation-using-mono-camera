"""Room-height estimates and ray-preserving constraints for panorama depth maps."""

from __future__ import annotations

from typing import Mapping

import numpy as np
from PIL import Image

from app.vision.panorama_projection import get_face_basis
from app.vision.pointcloud import _validated_depth_map, align_depth_maps

EXPECTED_DIRECTIONS = ("front", "right", "back", "left", "up", "down")


def constrain_depth_maps_to_room(
    depth_maps: Mapping[str, np.ndarray],
    *,
    fov_degrees: float = 90.0,
    room_height_prior_m: float | None = 2.6,
    outlier_sigma: float = 3.0,
    max_clipped_fraction: float = 0.15,
    min_room_height_m: float = 2.0,
    max_room_height_m: float = 5.0,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Limit unsupported far-depth tails and estimate room floor/ceiling planes.

    The per-face far bound uses a median/MAD estimate and only activates when
    the tail is a small minority of that face. Per-face scales are then
    reconciled at shared cube edges with :func:`align_depth_maps`. Floor and
    ceiling estimates come from the central portions of the aligned up/down
    maps; an optional room-height prior sets one global scale for all six
    faces, so the prior changes units but not shape. Without a prior, only
    plausible raw spans are reported. Apply the resulting plane limits to
    camera rays separately with :func:`constrain_depth_maps_to_room_planes`.
    """
    if set(depth_maps) != set(EXPECTED_DIRECTIONS):
        raise ValueError("Depth maps must contain all six panorama directions")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")
    if room_height_prior_m is not None and (
        not np.isfinite(room_height_prior_m)
        or not min_room_height_m <= room_height_prior_m <= max_room_height_m
    ):
        raise ValueError(
            f"room_height_prior_m must be between {min_room_height_m} and {max_room_height_m} m"
        )
    if not np.isfinite(outlier_sigma) or outlier_sigma <= 0:
        raise ValueError("outlier_sigma must be positive and finite")
    if not 0 < max_clipped_fraction < 1:
        raise ValueError("max_clipped_fraction must be between 0 and 1")
    if not 0 < min_room_height_m < max_room_height_m:
        raise ValueError("room height bounds must be positive and ordered")
    corrected = {
        direction: _validated_depth_map(depth_maps[direction], direction).copy()
        for direction in EXPECTED_DIRECTIONS
    }
    far_caps_m: dict[str, float | None] = {}
    far_capped_pixels: dict[str, int] = {}

    # A robust high-tail cap prevents a small set of unsupported far predictions
    # from stretching the room. It does not rescale a whole face.
    for direction, depth in corrected.items():
        valid = np.isfinite(depth) & (depth > 0.05)
        values = depth[valid]
        if values.size < 32:
            far_caps_m[direction] = None
            far_capped_pixels[direction] = 0
            continue
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        robust_sigma = 1.4826 * mad
        cap = max(median + outlier_sigma * robust_sigma, median * 1.5)
        outliers = valid & (depth > cap)
        outlier_fraction = float(np.count_nonzero(outliers) / np.count_nonzero(valid))
        far_caps_m[direction] = cap
        if outlier_fraction <= max_clipped_fraction and np.any(outliers):
            depth[outliers] = cap
            far_capped_pixels[direction] = int(np.count_nonzero(outliers))
        else:
            far_capped_pixels[direction] = 0

    # Each face is predicted independently, so per-face metric scale differs
    # (up/down by 3-6x on the sample). Reconcile it at the shared cube edges.
    corrected, seam_scale_factors = align_depth_maps(corrected, fov_degrees=fov_degrees)

    ceiling_patch = _central_region(corrected["up"])
    floor_patch = _central_region(corrected["down"])
    ceiling_y = float(np.median(ceiling_patch))
    floor_y = -float(np.median(floor_patch))
    raw_room_height = ceiling_y - floor_y
    global_room_scale = 1.0
    vertical_constraints_applied = bool(
        room_height_prior_m is not None
        and np.isfinite(raw_room_height)
        and raw_room_height >= 0.5
    )
    if vertical_constraints_applied:
        # One uniform scale for all faces is a similarity transform: it sets
        # metric units from the prior without changing the reconstructed shape.
        global_room_scale = float(room_height_prior_m / raw_room_height)
        if not np.isfinite(global_room_scale) or global_room_scale <= 0:
            raise ValueError("Global room scale must be finite and positive")

        # Scale in float64 first. In-place float32 multiplication can silently
        # overflow to inf or underflow nonzero depths to zero.
        scaled_depth_maps = {}
        float32_max = np.finfo(np.float32).max

        for direction, depth in corrected.items():
            finite_source = np.isfinite(depth)

            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                scaled_float64 = depth.astype(np.float64) * global_room_scale

                if np.any(
                    finite_source
                    & (
                        ~np.isfinite(scaled_float64)
                        | (np.abs(scaled_float64) > float32_max)
                    )
                ):
                    raise ValueError(
                        f"Global room scale makes {direction} depths "
                        "unrepresentable as float32"
                    )

                scaled_float32 = scaled_float64.astype(np.float32)

            if np.any(
                finite_source
                & (
                    ~np.isfinite(scaled_float32)
                    | ((depth != 0) & (scaled_float32 == 0))
                )
            ):
                raise ValueError(
                    f"Global room scale makes {direction} depths "
                    "unrepresentable as float32"
                )

            scaled_depth_maps[direction] = scaled_float32

        # Update only after every face has passed validation.
        corrected.update(scaled_depth_maps)

        ceiling_y *= global_room_scale
        floor_y *= global_room_scale
    else:
        vertical_constraints_applied = min_room_height_m <= raw_room_height <= max_room_height_m

    estimated_height = ceiling_y - floor_y
    if vertical_constraints_applied:
        if room_height_prior_m is None:
            vertical_reason = "applied from plausible up/down metric predictions"
        else:
            vertical_reason = f"applied using {room_height_prior_m:.2f} m room-height prior"
    else:
        vertical_reason = (
            f"estimated height outside {min_room_height_m:.1f}–"
            f"{max_room_height_m:.1f} m trust range"
        )

    diagnostics: dict[str, object] = {
        "floor_y_m": round(floor_y, 3),
        "ceiling_y_m": round(ceiling_y, 3),
        "estimated_room_height_m": round(estimated_height, 3),
        "raw_up_down_height_m": round(raw_room_height, 3),
        "room_height_prior_m": room_height_prior_m,
        "seam_alignment_scale_factors": {
            direction: round(float(scale), 4)
            for direction, scale in seam_scale_factors.items()
        },
        "global_room_scale": round(global_room_scale, 4),
        "global_room_scale_exact": float(global_room_scale),
        "vertical_depth_scale_factors": {
            direction: round(float(seam_scale_factors[direction] * global_room_scale), 4)
            for direction in EXPECTED_DIRECTIONS
        },
        "vertical_constraints_applied": vertical_constraints_applied,
        "vertical_constraint_reason": vertical_reason,
        "far_depth_caps_m": {
            direction: round(cap, 3) if cap is not None and np.isfinite(cap) else None
            for direction, cap in far_caps_m.items()
        },
        "far_depth_pixels_capped": far_capped_pixels,
    }
    return corrected, diagnostics


def constrain_depth_maps_to_room_planes(
    depth_maps: Mapping[str, np.ndarray],
    diagnostics: dict[str, object],
    *,
    fov_degrees: float = 90.0,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Cap depths at floor/ceiling intersections while keeping samples on-ray.

    Depth is camera-axis Z, so each pixel's world-height change per unit depth
    is the Y component of its unnormalized pinhole ray. When a predicted depth
    passes the room's floor or ceiling plane, cap Z to the plane intersection.
    This preserves the viewing ray; clipping reconstructed Y coordinates would
    move points off-ray and collapse unrelated surfaces onto horizontal bands.
    """
    if set(depth_maps) != set(EXPECTED_DIRECTIONS):
        raise ValueError("Depth maps must contain all six panorama directions")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")
    if not diagnostics.get("vertical_constraints_applied"):
        return (
            {direction: np.asarray(depth_maps[direction], dtype=np.float32).copy()
             for direction in EXPECTED_DIRECTIONS},
            {direction: 0 for direction in EXPECTED_DIRECTIONS},
        )

    floor_y = float(diagnostics["floor_y_m"])
    ceiling_y = float(diagnostics["ceiling_y_m"])
    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))
    constrained: dict[str, np.ndarray] = {}
    capped_pixels: dict[str, int] = {}
    for direction in EXPECTED_DIRECTIONS:
        depth = np.asarray(depth_maps[direction], dtype=np.float32).copy()
        height, width = depth.shape
        rows = np.arange(height, dtype=np.float32)
        columns = np.arange(width, dtype=np.float32)
        x, y = np.meshgrid(
            (2.0 * (columns + 0.5) / width - 1.0) * tangent,
            (1.0 - 2.0 * (rows + 0.5) / height) * tangent,
        )
        forward, camera_right, camera_up = get_face_basis(direction)
        vertical_per_depth = (
            forward[1] + x * camera_right[1] + y * camera_up[1]
        )
        plane_depth = np.full(depth.shape, np.inf, dtype=np.float32)
        upward = vertical_per_depth > 1e-6
        downward = vertical_per_depth < -1e-6
        plane_depth[upward] = ceiling_y / vertical_per_depth[upward]
        plane_depth[downward] = floor_y / vertical_per_depth[downward]
        valid = np.isfinite(depth) & (depth > 0.05)
        capped = valid & (depth > plane_depth)
        depth[capped] = plane_depth[capped]
        constrained[direction] = depth
        capped_pixels[direction] = int(np.count_nonzero(capped))
    return constrained, capped_pixels


def diagnose_vertical_wall_planes(
    views: Mapping[str, Image.Image],
    depth_maps: Mapping[str, np.ndarray],
    detections_by_direction: Mapping[str, list[Mapping[str, object]]],
    room_diagnostics: Mapping[str, object],
    *,
    fov_degrees: float = 90.0,
    stride: int = 6,
    max_fit_points: int = 12000,
    ransac_iterations: int = 400,
    inlier_threshold_m: float = 0.10,
    max_planes: int = 4,
) -> dict[str, object]:
    """Report candidate vertical wall planes after masking detected objects.

    This is diagnostic only: it never moves or removes reconstruction points.
    Detection boxes are excluded from plane fitting, and candidate planes must
    be near-vertical and have broad support across the sampled panorama views.
    """
    if set(views) != set(EXPECTED_DIRECTIONS) or set(depth_maps) != set(EXPECTED_DIRECTIONS):
        raise ValueError("Wall-plane diagnostics require all six panorama directions")

    if (
        isinstance(fov_degrees, (bool, np.bool_))
        or not np.isscalar(fov_degrees)
        or not np.isfinite(fov_degrees)
        or not 0.0 < fov_degrees < 180.0
    ):
        raise ValueError("fov_degrees must be finite and between 0 and 180 degrees")

    integer_limits = {
        "stride": (stride, 1),
        "max_fit_points": (max_fit_points, 3),
        "ransac_iterations": (ransac_iterations, 1),
        "max_planes": (max_planes, 1),
    }
    for name, (value, minimum) in integer_limits.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(
                f"{name} must be an integer greater than or equal to {minimum}"
            )

    if not np.isfinite(inlier_threshold_m) or inlier_threshold_m <= 0:
        raise ValueError("inlier_threshold_m must be positive and finite")

    floor_y = float(room_diagnostics["floor_y_m"])
    ceiling_y = float(room_diagnostics["ceiling_y_m"])
    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))
    point_parts: list[np.ndarray] = []
    direction_parts: list[np.ndarray] = []
    detection_excluded = 0

    for direction in EXPECTED_DIRECTIONS:
        depth = np.asarray(depth_maps[direction], dtype=np.float32)
        height, width = depth.shape
        rows = np.arange(0, height, stride, dtype=np.float32)
        columns = np.arange(0, width, stride, dtype=np.float32)
        column_grid, row_grid = np.meshgrid(columns, rows)
        sampled_depth = depth[::stride, ::stride]
        boxes = []
        for detection in detections_by_direction.get(direction, []):
            box = (
                detection.get("box")
                if isinstance(detection, Mapping)
                else getattr(detection, "box", None)
            )
            if isinstance(box, (list, tuple, np.ndarray)) and len(box) == 4:
                boxes.append(np.asarray(box, dtype=np.float32))
        detected = np.zeros(sampled_depth.shape, dtype=bool)
        if boxes:
            u = (column_grid + 0.5) / width
            v = (row_grid + 0.5) / height
            for x0, y0, x1, y1 in boxes:
                detected |= (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
        valid = np.isfinite(sampled_depth) & (sampled_depth > 0.05) & ~detected
        detection_excluded += int(np.count_nonzero(detected & np.isfinite(sampled_depth)))
        if not valid.any():
            continue

        depth_values = sampled_depth[valid]
        x = (2.0 * (column_grid[valid] + 0.5) / width - 1.0) * tangent
        y = (1.0 - 2.0 * (row_grid[valid] + 0.5) / height) * tangent
        forward, camera_right, camera_up = (
            np.asarray(axis, dtype=np.float32) for axis in get_face_basis(direction)
        )
        world_vertical_per_depth = (
            forward[1] + x * camera_right[1] + y * camera_up[1]
        )
        world_y = world_vertical_per_depth * depth_values
        interior = (world_y > floor_y + 0.12) & (world_y < ceiling_y - 0.12)
        if not interior.any():
            continue
        points = (
            depth_values[:, None] * forward
            + (x * depth_values)[:, None] * camera_right
            + (y * depth_values)[:, None] * camera_up
        )[interior]
        point_parts.append(points.astype(np.float32, copy=False))
        direction_parts.append(
            np.full(np.count_nonzero(interior), direction, dtype=object)
        )

    if not point_parts:
        return {
            "sampled_points": 0,
            "detection_samples_excluded": detection_excluded,
            "candidate_walls": [],
            "status": "no room-interior samples available",
        }

    points = np.concatenate(point_parts)
    directions = np.concatenate(direction_parts)
    if len(points) > max_fit_points:
        rng = np.random.default_rng(29)
        sample_indices = np.sort(rng.choice(len(points), max_fit_points, replace=False))
        points = points[sample_indices]
        directions = directions[sample_indices]

    rng = np.random.default_rng(31)
    remaining = np.ones(len(points), dtype=bool)
    candidates: list[dict[str, object]] = []
    for _plane_index in range(max_planes):
        pool_indices = np.flatnonzero(remaining)
        pool = points[pool_indices]
        if len(pool) < 3:
            break
        best_normal: np.ndarray | None = None
        best_origin: np.ndarray | None = None
        best_mask: np.ndarray | None = None
        for _iteration in range(ransac_iterations):
            triple = pool[rng.choice(len(pool), 3, replace=False)]
            normal = np.cross(triple[1] - triple[0], triple[2] - triple[0])
            norm = float(np.linalg.norm(normal))
            if norm < 1e-6:
                continue
            normal /= norm
            if abs(float(normal[1])) > 0.15:
                continue
            mask = np.abs((pool - triple[0]) @ normal) <= inlier_threshold_m
            if best_mask is None or np.count_nonzero(mask) > np.count_nonzero(best_mask):
                best_normal = normal
                best_origin = triple[0]
                best_mask = mask
        if best_mask is None:
            break

        inlier_count = int(np.count_nonzero(best_mask))
        if inlier_count < max(80, int(0.025 * len(pool))):
            break
        inliers = pool[best_mask]
        center = inliers.mean(axis=0)
        _, _, right_vectors = np.linalg.svd(inliers - center, full_matrices=False)
        refined_normal = right_vectors[-1]
        if abs(float(refined_normal[1])) <= 0.15:
            best_normal = refined_normal
            best_origin = center
        assert best_normal is not None and best_origin is not None
        residuals = np.abs((inliers - best_origin) @ best_normal)
        direction_inliers = directions[pool_indices[best_mask]]
        support = {
            direction: int(np.count_nonzero(direction_inliers == direction))
            for direction in EXPECTED_DIRECTIONS
        }
        horizontal_support = [
            direction
            for direction in ("front", "right", "back", "left")
            if support[direction] >= max(20, int(0.015 * inlier_count))
        ]
        # A plane seen only from the up/down views is more likely a tabletop or
        # furniture surface than a room wall. Keep only cross-face-supported walls.
        if len(horizontal_support) >= 2:
            candidates.append(
                {
                    "normal_xyz": [round(float(value), 3) for value in best_normal],
                    "offset_m": round(float(np.dot(best_normal, best_origin)), 3),
                    "inliers": inlier_count,
                    "support_fraction": round(inlier_count / len(points), 4),
                    "median_residual_m": round(float(np.median(residuals)), 4),
                    "support_by_direction": support,
                    "supporting_horizontal_directions": horizontal_support,
                }
            )
        remaining[pool_indices[best_mask]] = False

    return {
        "sampled_points": int(len(points)),
        "detection_samples_excluded": detection_excluded,
        "candidate_walls": candidates,
        "status": "candidates found" if candidates else "no supported vertical planes found",
    }


def _central_region(depth: np.ndarray) -> np.ndarray:
    """Return valid values from the central 60% of a face depth map."""
    height, width = depth.shape
    region = depth[
        int(height * 0.2) : int(height * 0.8),
        int(width * 0.2) : int(width * 0.8),
    ]
    values = region[np.isfinite(region) & (region > 0.05)]
    if values.size == 0:
        raise ValueError("Up/down depth maps contain no valid central samples")
    return values
