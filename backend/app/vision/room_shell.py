"""Room-shell planes (floor, ceiling, walls) and inlier-only depth snapping.

Monocular depth is noisy on large untextured surfaces, which makes walls,
floors and ceilings wavy and lets cube-face seams disagree. This module fits
only planes that the depth data itself supports:

* horizontal floor/ceiling levels (gravity is the panorama's +Y axis), and
* vertical walls along the two dominant perpendicular (Manhattan) directions,
  if the wall normals actually concentrate on such directions.

A room is never forced into a box: several offsets per direction (recesses,
corridors, steps) are allowed, and any surface without enough support is left
as predicted. Pixels are snapped only when both their 3D position and their
surface normal agree with a plane; each snapped sample moves along its own
camera ray, so color registration is unchanged. Furniture fails the position
or normal test and keeps its predicted depth.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Mapping, Sequence

import cv2
import numpy as np

from app.vision.panorama_projection import get_face_basis
from app.vision.parallel import map_ordered

EXPECTED_DIRECTIONS = ("front", "right", "back", "left", "up", "down")
_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
_GROW_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


@lru_cache(maxsize=32)
def _face_rays(direction: str, height: int, width: int, fov_degrees: float) -> np.ndarray:
    """World-space rays scaled so that ``depth * ray`` is the 3D point."""
    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))
    x, y = np.meshgrid(
        (2.0 * (np.arange(width, dtype=np.float32) + 0.5) / width - 1.0) * tangent,
        (1.0 - 2.0 * (np.arange(height, dtype=np.float32) + 0.5) / height) * tangent,
    )
    forward, right, up = (np.asarray(axis, dtype=np.float32) for axis in get_face_basis(direction))
    rays = forward + x[..., None] * right + y[..., None] * up
    rays.setflags(write=False)  # shared by every caller through the cache
    return rays


def _grid_normals(points: np.ndarray, step: int) -> np.ndarray:
    """Normals from central differences, oriented toward the capture point.

    Computed on contiguous per-channel planes with the same operations in the same
    order as the strided (h, w, 3) formulation, so values are bit-identical. The
    orientation test still uses einsum on the assembled array.
    """
    along_columns = []
    along_rows = []
    for channel in range(3):
        values = points[..., channel]
        columns = np.zeros(values.shape, dtype=values.dtype)
        rows = np.zeros(values.shape, dtype=values.dtype)
        columns[:, step:-step] = values[:, 2 * step :] - values[:, : -2 * step]
        rows[step:-step] = values[2 * step :] - values[: -2 * step]
        # Replicate inner differences outward so face-border pixels (the cube seams) get normals.
        columns[:, :step] = columns[:, step : step + 1]
        columns[:, -step:] = columns[:, -step - 1 : -step]
        rows[:step] = rows[step : step + 1]
        rows[-step:] = rows[-step - 1 : -step]
        along_columns.append(columns)
        along_rows.append(rows)
    normal_x = along_columns[1] * along_rows[2] - along_columns[2] * along_rows[1]
    normal_y = along_columns[2] * along_rows[0] - along_columns[0] * along_rows[2]
    normal_z = along_columns[0] * along_rows[1] - along_columns[1] * along_rows[0]
    norm = normal_x * normal_x
    norm += normal_y * normal_y
    norm += normal_z * normal_z
    np.sqrt(norm, out=norm)
    np.maximum(norm, 1e-12, out=norm)
    normal_x /= norm
    normal_y /= norm
    normal_z /= norm
    normals = np.empty_like(points)
    normals[..., 0] = normal_x
    normals[..., 1] = normal_y
    normals[..., 2] = normal_z
    toward_capture_point = np.einsum("...i,...i->...", normals, points) > 0
    np.negative(normals, out=normals, where=toward_capture_point[..., None])
    return normals


def _grid_normals_at(
    points: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    step: int,
) -> np.ndarray:
    """Calculate the same grid normals at selected pixels only."""
    height, width = points.shape[:2]
    centered_rows = np.clip(rows, step, height - step - 1)
    centered_columns = np.clip(columns, step, width - step - 1)
    along_columns = (
        points[rows, centered_columns + step]
        - points[rows, centered_columns - step]
    )
    along_rows = (
        points[centered_rows + step, columns]
        - points[centered_rows - step, columns]
    )
    normal_x = (
        along_columns[:, 1] * along_rows[:, 2]
        - along_columns[:, 2] * along_rows[:, 1]
    )
    normal_y = (
        along_columns[:, 2] * along_rows[:, 0]
        - along_columns[:, 0] * along_rows[:, 2]
    )
    normal_z = (
        along_columns[:, 0] * along_rows[:, 1]
        - along_columns[:, 1] * along_rows[:, 0]
    )
    norm = normal_x * normal_x
    norm += normal_y * normal_y
    norm += normal_z * normal_z
    np.sqrt(norm, out=norm)
    np.maximum(norm, 1e-12, out=norm)
    normal_x /= norm
    normal_y /= norm
    normal_z /= norm
    normals = np.empty_like(along_columns)
    normals[:, 0] = normal_x
    normals[:, 1] = normal_y
    normals[:, 2] = normal_z
    toward_capture_point = np.einsum(
        "...i,...i->...", normals, points[rows, columns]
    ) > 0
    np.negative(normals, out=normals, where=toward_capture_point[:, None])
    return normals


def _detection_mask(shape: tuple[int, int], detections: Sequence[Mapping[str, object]]) -> np.ndarray:
    """Pixels inside normalized YOLO boxes; boxes are coarse, so used for fitting only."""
    mask = np.zeros(shape, dtype=bool)
    height, width = shape
    for detection in detections:
        box = detection.get("box") if isinstance(detection, Mapping) else None
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x0, y0, x1, y1 = (float(value) for value in box)
        mask[
            int(np.clip(y0 * height, 0, height)) : int(np.ceil(np.clip(y1 * height, 0, height))),
            int(np.clip(x0 * width, 0, width)) : int(np.ceil(np.clip(x1 * width, 0, width))),
        ] = True
    return mask


def _support_peaks(
    offsets: np.ndarray,
    *,
    bin_m: float,
    window_m: float,
    min_points: int,
    min_share: float,
    max_planes: int,
    min_separation_m: float,
) -> list[float]:
    """Greedy histogram peaks whose ±window contains enough samples.

    Peaks closer than ``min_separation_m`` to a stronger one are noise bands
    of the same surface, not separate structure, and are suppressed.
    """
    if len(offsets) < min_points:
        return []
    low, high = np.percentile(offsets, [0.5, 99.5])
    edges = np.arange(low - window_m, high + window_m + bin_m, bin_m)
    counts, edges = np.histogram(offsets, bins=edges)
    radius = max(1, int(round(window_m / bin_m)))
    suppress = max(radius, int(round(min_separation_m / bin_m)))
    mass = np.convolve(counts, np.ones(2 * radius + 1), mode="same")
    centers = 0.5 * (edges[:-1] + edges[1:])
    peaks: list[float] = []
    for _ in range(max_planes):
        best = int(np.argmax(mass))
        if mass[best] < max(min_points, min_share * len(offsets)):
            break
        near = np.abs(offsets - centers[best]) <= window_m
        peaks.append(float(np.median(offsets[near])))
        mass[max(0, best - suppress) : best + suppress + 1] = 0
    return peaks


def estimate_room_shell(
    depth_maps: Mapping[str, np.ndarray],
    detections_by_direction: Mapping[str, Sequence[Mapping[str, object]]] | None = None,
    *,
    fov_degrees: float = 90.0,
    stride: int = 4,
    normal_step: int = 4,
    horizontal_cos: float = 0.95,
    wall_max_vertical: float = 0.15,
    manhattan_tolerance_degrees: float = 10.0,
    min_manhattan_fraction: float = 0.4,
    plane_window_m: float = 0.06,
    min_plane_separation_m: float = 0.25,
    min_plane_points: int = 400,
    min_plane_share: float = 0.08,
    max_planes_per_direction: int = 3,
) -> dict[str, object]:
    """Fit supported floor/ceiling heights and Manhattan wall planes.

    Planes are ``{x : dot(normal, x) = offset}`` with ``normal`` pointing
    away from the capture point (``offset > 0``).
    """
    if set(depth_maps) != set(EXPECTED_DIRECTIONS):
        raise ValueError("Depth maps must contain all six panorama directions")
    detections_by_direction = detections_by_direction or {}

    def sample_face(direction: str) -> tuple[np.ndarray, np.ndarray, int]:
        depth = np.asarray(depth_maps[direction], dtype=np.float32)
        height, width = depth.shape
        points = depth[..., None] * _face_rays(direction, height, width, fov_degrees)
        keep = np.isfinite(depth) & (depth > 0.05)
        boxes = _detection_mask(depth.shape, detections_by_direction.get(direction, []))
        excluded_here = int(np.count_nonzero(keep & boxes))
        keep &= ~boxes
        border = 2 * normal_step
        keep[:border] = keep[-border:] = False
        keep[:, :border] = keep[:, -border:] = False
        sample = np.zeros_like(keep)
        sample[::stride, ::stride] = keep[::stride, ::stride]
        rows, columns = np.nonzero(sample)
        normals = _grid_normals_at(points, rows, columns, normal_step)
        return points[sample], normals, excluded_here

    faces = map_ordered(sample_face, EXPECTED_DIRECTIONS)
    excluded = sum(face[2] for face in faces)
    points = np.concatenate([face[0] for face in faces]).astype(np.float64)
    normals = np.concatenate([face[1] for face in faces]).astype(np.float64)

    planes: list[dict[str, object]] = []
    for label, sign in (("floor", -1.0), ("ceiling", 1.0)):
        facing = (normals[:, 1] * -sign >= horizontal_cos) & (points[:, 1] * sign > 0)
        for offset in _support_peaks(
            points[facing, 1] * sign,
            bin_m=0.01,
            window_m=plane_window_m,
            min_points=min_plane_points,
            min_share=min_plane_share,
            max_planes=max_planes_per_direction,
            min_separation_m=min_plane_separation_m,
        ):
            planes.append({"label": label, "normal": [0.0, sign, 0.0], "offset": offset})

    walls = np.abs(normals[:, 1]) <= wall_max_vertical
    yaw = np.arctan2(normals[walls, 2], normals[walls, 0])
    folded = np.mod(yaw, np.pi / 2)
    histogram, edges = np.histogram(folded, bins=180, range=(0.0, np.pi / 2))
    window = max(1, int(round(manhattan_tolerance_degrees / 0.5)))
    circular = np.concatenate((histogram[-window:], histogram, histogram[:window]))
    mass = np.convolve(circular, np.ones(2 * window + 1), mode="same")[window:-window]
    manhattan_yaw = float(0.5 * (edges[np.argmax(mass)] + edges[np.argmax(mass) + 1]))
    deviation = np.abs(np.mod(folded - manhattan_yaw + np.pi / 4, np.pi / 2) - np.pi / 4)
    manhattan_fraction = float(np.mean(deviation <= np.deg2rad(manhattan_tolerance_degrees))) if len(folded) else 0.0
    walls_supported = manhattan_fraction >= min_manhattan_fraction
    if walls_supported:
        wall_cos = np.cos(np.deg2rad(manhattan_tolerance_degrees))
        for quarter in range(4):
            angle = manhattan_yaw + quarter * np.pi / 2
            axis = np.array([np.cos(angle), 0.0, np.sin(angle)])
            # Normals face the camera, so a wall on the +axis side has normal -axis.
            facing = walls & (normals @ -axis >= wall_cos)
            for offset in _support_peaks(
                points[facing] @ axis,
                bin_m=0.01,
                window_m=plane_window_m,
                min_points=min_plane_points,
                min_share=min_plane_share,
                max_planes=max_planes_per_direction,
                min_separation_m=min_plane_separation_m,
            ):
                if offset > 0.2:
                    planes.append({"label": "wall", "normal": axis.round(6).tolist(), "offset": offset})

    return {
        "planes": [{**plane, "offset": round(float(plane["offset"]), 4)} for plane in planes],
        "manhattan_yaw_degrees": round(float(np.degrees(manhattan_yaw)), 2),
        "manhattan_wall_fraction": round(manhattan_fraction, 3),
        "walls_supported": walls_supported,
        "fit_samples": int(len(points)),
        "detection_samples_excluded_from_fit": excluded,
    }


def snap_depth_to_shell(
    depth_maps: Mapping[str, np.ndarray],
    planes: Sequence[Mapping[str, object]],
    *,
    fov_degrees: float = 90.0,
    normal_step: int = 3,
    distance_ratio: float = 0.04,
    min_distance_m: float = 0.04,
    normal_tolerance_degrees: float = 20.0,
    blend_sigma_px: float = 6.0,
    grow_distance_ratio: float = 0.08,
    grow_iterations: int = 40,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Move shell-plane inliers onto their plane along each pixel's ray.

    A pixel is an inlier when its distance to the plane is within
    ``max(min_distance_m, distance_ratio * range)``, snapping changes its
    depth by at most ``distance_ratio``, and its normal is within
    ``normal_tolerance_degrees`` of the plane normal. Inliers are cleaned into
    coherent regions (opening, then closing), grown through connected pixels
    whose normal still agrees and whose depth change stays within
    ``grow_distance_ratio``, and the correction is feathered over
    ``blend_sigma_px`` so no per-pixel steps appear. Returns snapped depths,
    per-pixel plane indices (-1 = not on a shell region) and the snapped
    fraction per face. NaN depths (empty layer pixels) stay NaN.
    """
    normal_cos = np.cos(np.deg2rad(normal_tolerance_degrees))
    plane_normals = np.asarray([plane["normal"] for plane in planes], dtype=np.float32).reshape(-1, 3)
    plane_offsets = np.asarray([plane["offset"] for plane in planes], dtype=np.float32)

    def snap_face(item: tuple[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        direction, depth_map = item
        depth = np.asarray(depth_map, dtype=np.float32)
        valid = np.isfinite(depth) & (depth > 0.05)
        ids = np.full(depth.shape, -1, dtype=np.int32)
        result = depth.copy()
        if len(planes) and valid.any():
            height, width = depth.shape
            pixel_count = height * width
            plane_count = len(planes)
            eps = np.float32(1e-3)
            # |log(ratio)| <= limit  <=>  ratio in [exp(-limit), exp(limit)] up to log's rounding error.
            # The 0.1% margin makes this prefilter a strict superset; exact tests run on survivors below.
            candidate_limit = max(grow_distance_ratio, distance_ratio)
            ratio_low = float(np.exp(-candidate_limit)) * 0.999
            ratio_high = float(np.exp(candidate_limit)) * 1.001
            rays = _face_rays(direction, height, width, fov_degrees)
            points = np.where(valid, depth, np.float32(0.0))[..., None] * rays
            ranges = np.sqrt(np.einsum("...i,...i->...", points, points))
            tolerance = np.maximum(np.float32(min_distance_m), np.float32(distance_ratio) * ranges).reshape(-1)
            safe_depth = np.where(valid, depth, np.float32(1.0)).reshape(-1)
            valid_flat = valid.reshape(-1)
            # Same matmuls as before (bit-identical dots); results stay (pixels, planes) and are gathered.
            points_dots = points.reshape(-1, 3) @ plane_normals.T
            rays_dots = rays.reshape(-1, 3) @ plane_normals.T
            valid_count = int(np.count_nonzero(valid_flat))
            sparse_normals = (
                valid_count < pixel_count * 0.5
                and height > 2 * normal_step
                and width > 2 * normal_step
            )
            if sparse_normals:
                valid_indices = np.flatnonzero(valid_flat)
                normals = _grid_normals_at(
                    points,
                    valid_indices // width,
                    valid_indices % width,
                    normal_step,
                )
                normals_dots = normals @ (-plane_normals).T
                normal_rows = np.full(pixel_count, -1, dtype=np.int32)
                normal_rows[valid_indices] = np.arange(valid_indices.size, dtype=np.int32)
            else:
                normals = _grid_normals(points, normal_step)
                normals_dots = normals.reshape(-1, 3) @ (-plane_normals).T
                normal_rows = None
            best_residual = np.full(pixel_count, np.inf, dtype=np.float32)
            ids_flat = ids.reshape(-1)
            scratch = np.empty(pixel_count, dtype=np.float64)  # rays_dots is float64, so the reference ratio chain is float64
            candidates = []
            for index in range(plane_count):
                offset = plane_offsets[index]
                np.maximum(rays_dots[:, index], eps, out=scratch)
                np.divide(offset, scratch, out=scratch)
                np.maximum(scratch, eps, out=scratch)
                np.divide(scratch, safe_depth, out=scratch)
                near = np.flatnonzero((scratch >= ratio_low) & (scratch <= ratio_high))
                if near.size:
                    near = near[valid_flat[near] & (rays_dots[near, index] > eps)]
                if not near.size:
                    candidates.append(None)
                    continue
                log_ratio = np.log(scratch[near])
                abs_log = np.abs(log_ratio)
                plausible = abs_log <= distance_ratio
                normal_indices = near if normal_rows is None else normal_rows[near]
                agrees = normals_dots[normal_indices, index] >= normal_cos
                growable = agrees & (abs_log <= grow_distance_ratio)
                residual = np.abs(points_dots[near, index] - offset)
                inlier = plausible & agrees & (residual <= tolerance[near]) & (residual < best_residual[near])
                if inlier.any():
                    hit = near[inlier]
                    best_residual[hit] = residual[inlier]
                    ids_flat[hit] = index
                candidates.append((near, log_ratio.astype(np.float32), plausible, growable))  # reference stores float32 log_corrections

            # Per-pixel snapping interleaves snapped/unsnapped pixels and creates a
            # sawtooth of edge-on triangles; use coherent regions and a soft blend.
            total_weight = np.zeros(pixel_count, dtype=np.float32)
            blended = np.zeros(pixel_count, dtype=np.float32)
            coherent_ids = np.full(depth.shape, -1, dtype=np.int32)
            grown = np.empty(depth.shape, dtype=np.uint8)
            for index in range(plane_count):
                mask = ids == index
                if not mask.any():
                    continue
                near, log_ratio, plausible, growable = candidates[index]
                region = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _OPEN_KERNEL)
                region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
                # Grow only through pixels whose surface still faces like the plane,
                # so a wall is snapped as a whole without spreading onto furniture.
                allowed = np.zeros(pixel_count, dtype=np.uint8)
                allowed[near[growable]] = 1
                allowed = allowed.reshape(height, width)
                cv2.bitwise_and(region, allowed, dst=region)
                prev_count = cv2.countNonZero(region)
                if not prev_count:
                    continue
                for _ in range(grow_iterations):
                    cv2.dilate(region, _GROW_KERNEL, dst=grown)
                    cv2.bitwise_and(grown, allowed, dst=grown)
                    new_count = cv2.countNonZero(grown)
                    if new_count == prev_count:
                        break
                    prev_count = new_count
                    region, grown = grown, region
                region_bool = region.astype(bool)
                weight = cv2.GaussianBlur(region.astype(np.float32), (0, 0), blend_sigma_px).reshape(-1)
                coherent_ids[region_bool] = index
                reach = growable | plausible
                touched = near[reach]
                plane_weight = weight[touched]
                total_weight[touched] += plane_weight
                blended[touched] += plane_weight * log_ratio[reach]
            # Pixels with no weight have blended == 0, so exp(0) * depth == depth: only touch the rest.
            active = np.flatnonzero(total_weight > 0)
            if active.size:
                base = depth.reshape(-1)[active]
                scaled = base * np.exp(blended[active] / np.maximum(total_weight[active], np.float32(1.0)))
                # result is a fresh C-contiguous copy, so this reshape is a view and the write lands in it.
                result.reshape(-1)[active] = np.where(valid_flat[active], scaled, base)
            ids = coherent_ids
        fraction = round(float(np.count_nonzero(ids >= 0) / max(np.count_nonzero(valid), 1)), 4)
        return result, ids, fraction

    items = list(depth_maps.items())
    outcomes = map_ordered(snap_face, items)
    snapped: dict[str, np.ndarray] = {}
    plane_ids: dict[str, np.ndarray] = {}
    fractions: dict[str, float] = {}
    for (direction, _), (result, ids, fraction) in zip(items, outcomes):
        snapped[direction] = result
        plane_ids[direction] = ids
        fractions[direction] = fraction
    return snapped, plane_ids, fractions
