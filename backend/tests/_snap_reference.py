"""Pre-optimization snap_depth_to_shell per-face implementation, kept as an exactness oracle."""
from __future__ import annotations

import cv2
import numpy as np

from app.vision.room_shell import _CLOSE_KERNEL, _GROW_KERNEL, _OPEN_KERNEL, _face_rays


def _grid_normals_reference(points: np.ndarray, step: int) -> np.ndarray:
    along_columns = np.zeros_like(points)
    along_rows = np.zeros_like(points)
    along_columns[:, step:-step] = points[:, 2 * step :] - points[:, : -2 * step]
    along_rows[step:-step] = points[2 * step :] - points[: -2 * step]
    along_columns[:, :step] = along_columns[:, step : step + 1]
    along_columns[:, -step:] = along_columns[:, -step - 1 : -step]
    along_rows[:step] = along_rows[step : step + 1]
    along_rows[-step:] = along_rows[-step - 1 : -step]
    normals = np.empty_like(points)
    normals[..., 0] = (
        along_columns[..., 1] * along_rows[..., 2]
        - along_columns[..., 2] * along_rows[..., 1]
    )
    normals[..., 1] = (
        along_columns[..., 2] * along_rows[..., 0]
        - along_columns[..., 0] * along_rows[..., 2]
    )
    normals[..., 2] = (
        along_columns[..., 0] * along_rows[..., 1]
        - along_columns[..., 1] * along_rows[..., 0]
    )
    normals /= np.maximum(
        np.sqrt(np.sum(normals * normals, axis=2, keepdims=True)),
        1e-12,
    )
    normals[np.einsum("...i,...i->...", normals, points) > 0] *= -1.0
    return normals


def snap_face_reference(
    direction,
    depth_map,
    planes,
    *,
    fov_degrees=90.0,
    normal_step=3,
    distance_ratio=0.04,
    min_distance_m=0.04,
    normal_tolerance_degrees=20.0,
    blend_sigma_px=6.0,
    grow_distance_ratio=0.08,
    grow_iterations=40,
):
    normal_cos = np.cos(np.deg2rad(normal_tolerance_degrees))
    plane_normals = np.asarray([plane["normal"] for plane in planes], dtype=np.float32).reshape(-1, 3)
    plane_offsets = np.asarray([plane["offset"] for plane in planes], dtype=np.float32)
    depth = np.asarray(depth_map, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.05)
    ids = np.full(depth.shape, -1, dtype=np.int32)
    result = depth.copy()
    if len(planes) and valid.any():
        rays = _face_rays(direction, *depth.shape, fov_degrees)
        points = np.where(valid, depth, np.float32(0.0))[..., None] * rays
        normals = _grid_normals_reference(points, normal_step)
        ranges = np.sqrt(np.einsum("...i,...i->...", points, points))
        tolerance = np.maximum(np.float32(min_distance_m), np.float32(distance_ratio) * ranges)
        safe_depth = np.where(valid, depth, np.float32(1.0))
        best_residual = np.full(depth.shape, np.inf, dtype=np.float32)
        height, width = depth.shape
        plane_count = len(planes)
        points_dots = (points.reshape(-1, 3) @ plane_normals.T).reshape(height, width, plane_count)
        rays_dots = (rays.reshape(-1, 3) @ plane_normals.T).reshape(height, width, plane_count)
        normals_dots = (normals.reshape(-1, 3) @ (-plane_normals).T).reshape(height, width, plane_count)

        log_corrections = np.empty((plane_count, height, width), dtype=np.float32)
        plausible = np.empty((plane_count, height, width), dtype=bool)
        growable = np.empty((plane_count, height, width), dtype=bool)
        for index, offset in enumerate(plane_offsets):
            residual = np.abs(points_dots[..., index] - offset)
            ray_dot = rays_dots[..., index]
            plane_depth = offset / np.maximum(ray_dot, np.float32(1e-3))
            lc = np.log(np.maximum(plane_depth, np.float32(1e-3)) / safe_depth)
            log_corrections[index] = lc
            ray_positive = valid & (ray_dot > np.float32(1e-3))
            plausible[index] = ray_positive & (np.abs(lc) <= distance_ratio)
            agrees = normals_dots[..., index] >= normal_cos
            growable[index] = ray_positive & agrees & (np.abs(lc) <= grow_distance_ratio)
            inlier = plausible[index] & agrees & (residual <= tolerance) & (residual < best_residual)
            best_residual[inlier] = residual[inlier]
            ids[inlier] = index

        total_weight = np.zeros(depth.shape, dtype=np.float32)
        blended = np.zeros(depth.shape, dtype=np.float32)
        coherent_ids = np.full(depth.shape, -1, dtype=np.int32)
        grown = np.empty(depth.shape, dtype=np.uint8)
        for index in range(plane_count):
            mask = ids == index
            if not mask.any():
                continue
            region = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _OPEN_KERNEL)
            region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
            allowed = growable[index].astype(np.uint8)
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
            weight = cv2.GaussianBlur(region.astype(np.float32), (0, 0), blend_sigma_px)
            weight = np.where(growable[index] | plausible[index], weight, np.float32(0.0))
            coherent_ids[region_bool] = index
            total_weight += weight
            blended += weight * log_corrections[index]
        normalizer = np.maximum(total_weight, np.float32(1.0))
        result = np.where(valid, depth * np.exp(blended / normalizer), depth).astype(np.float32)
        ids = coherent_ids
    fraction = round(float(np.count_nonzero(ids >= 0) / max(np.count_nonzero(valid), 1)), 4)
    return result, ids, fraction