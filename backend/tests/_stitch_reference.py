"""Verbatim copy of the original per-face stitch_surface_mesh, kept as a test oracle."""

from __future__ import annotations

from typing import Mapping

import numpy as np
from PIL import Image

from app.vision.panorama_projection import get_face_basis
from app.vision.pointcloud import (
    FACE_SEAMS,
    _face_edge,
    _smooth_depth_mask,
    _validate_positive_integer,
    _validated_depth_map,
)


def _weld_cube_seams_reference(
    points: np.ndarray,
    colors: np.ndarray,
    triangles: np.ndarray,
    face_grids: Mapping[str, np.ndarray],
    *,
    seam_tolerance_m: float,
    seam_tolerance_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Independent reference implementation of cube-seam welding."""
    vertex_count = len(points)
    parent = np.arange(vertex_count, dtype=np.int64)

    def find(vertex: int) -> int:
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = int(parent[vertex])
        return vertex

    welded_count = 0
    for first, first_side, second, second_side, reverse_second in FACE_SEAMS:
        first_ids = _face_edge(face_grids[first], first_side)
        second_ids = _face_edge(face_grids[second], second_side)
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
        for first_id, second_id in zip(first_ids[accepted].tolist(), second_ids[accepted].tolist()):
            first_root = find(first_id)
            second_root = find(second_id)
            if first_root != second_root:
                parent[second_root] = first_root
                welded_count += 1

    roots = np.fromiter((find(i) for i in range(vertex_count)), dtype=np.int64, count=vertex_count)
    unique_roots, inverse = np.unique(roots, return_inverse=True)
    merged_triangles = inverse[triangles]
    nondegenerate = (
        (merged_triangles[:, 0] != merged_triangles[:, 1])
        & (merged_triangles[:, 1] != merged_triangles[:, 2])
        & (merged_triangles[:, 0] != merged_triangles[:, 2])
    )
    merged_triangles = merged_triangles[nondegenerate]
    if len(merged_triangles) == 0:
        raise ValueError("Seam welding removed all valid mesh triangles")

    used = np.zeros(len(unique_roots), dtype=bool)
    used[merged_triangles.ravel()] = True
    compact = np.cumsum(used, dtype=np.int32) - 1
    merged_triangles = compact[merged_triangles]

    group_count = len(unique_roots)
    counts = np.bincount(inverse, minlength=group_count).astype(np.float64)
    mean_points = np.empty((group_count, 3), dtype=np.float64)
    mean_colors = np.empty((group_count, 3), dtype=np.float64)
    points_f64 = points.astype(np.float64)
    colors_f64 = colors.astype(np.float64)
    for channel in range(3):
        mean_points[:, channel] = np.bincount(inverse, weights=points_f64[:, channel], minlength=group_count)
        mean_colors[:, channel] = np.bincount(inverse, weights=colors_f64[:, channel], minlength=group_count)
    mean_points /= counts[:, None]
    mean_colors /= counts[:, None]

    merged_points = mean_points[used].astype(np.float32)
    merged_colors = np.clip(mean_colors[used], 0, 255).astype(np.uint8)
    return merged_points, merged_colors, merged_triangles.astype(np.int32), welded_count


def stitch_surface_mesh_reference(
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
    if set(views) != set(depth_maps):
        raise ValueError("RGB views and depth maps must have matching directions")
    _validate_positive_integer(stride, "stride")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")
    if not np.isfinite(max_depth_m) or max_depth_m <= 0:
        raise ValueError("max_depth_m must be positive and finite")
    if not np.isfinite(max_neighbor_jump) or max_neighbor_jump <= 0:
        raise ValueError("max_neighbor_jump must be positive and finite")
    jump_limit = max_neighbor_jump * stride * 2.0
    if not np.isfinite(seam_tolerance_m) or seam_tolerance_m < 0:
        raise ValueError("seam_tolerance_m must be finite and non-negative")
    if not np.isfinite(seam_tolerance_ratio) or seam_tolerance_ratio < 0:
        raise ValueError("seam_tolerance_ratio must be finite and non-negative")
    if np.isnan(max_stretch) or max_stretch <= 0:
        raise ValueError("max_stretch must be positive and not NaN")

    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))
    point_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    triangle_parts: list[np.ndarray] = []
    face_grids: dict[str, np.ndarray] = {}
    vertex_offset = 0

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
        full_valid = np.isfinite(depth) & (depth > 0.05) & (depth <= max_depth_m)
        valid = _smooth_depth_mask(depth, full_valid, max_neighbor_jump)[::stride, ::stride]
        if not valid.any():
            face_grids[direction] = np.full(sampled_depth.shape, -1, dtype=np.int64)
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
        ).astype(np.float32, copy=False)
        colors = rgb[::stride, ::stride][valid]

        grid_indices = np.full(sampled_depth.shape, -1, dtype=np.int64)
        grid_indices[valid] = np.arange(np.count_nonzero(valid), dtype=np.int64) + vertex_offset
        face_grids[direction] = grid_indices
        top_left = grid_indices[:-1, :-1]
        top_right = grid_indices[:-1, 1:]
        bottom_left = grid_indices[1:, :-1]
        bottom_right = grid_indices[1:, 1:]
        depth_tl = sampled_depth[:-1, :-1]
        depth_tr = sampled_depth[:-1, 1:]
        depth_bl = sampled_depth[1:, :-1]
        depth_br = sampled_depth[1:, 1:]

        first = np.stack((top_left, bottom_right, bottom_left), axis=-1)
        second = np.stack((top_left, top_right, bottom_right), axis=-1)
        first_depth = np.stack((depth_tl, depth_bl, depth_br), axis=-1)
        second_depth = np.stack((depth_tl, depth_br, depth_tr), axis=-1)
        pixel_angle = 2.0 * tangent / width * stride

        def keep_local_triangles(indices: np.ndarray, depths: np.ndarray) -> np.ndarray:
            all_vertices_valid = np.all(indices >= 0, axis=-1)
            log_depths = np.log(np.where(all_vertices_valid[..., None], depths, 1.0))
            log_span = np.max(log_depths, axis=-1) - np.min(log_depths, axis=-1)
            local = np.where(all_vertices_valid[..., None], indices - vertex_offset, 0)
            a, b, c = (xyz[local[..., i]] for i in range(3))
            longest = np.sqrt(
                np.maximum.reduce(
                    [
                        np.einsum("...i,...i->...", b - a, b - a),
                        np.einsum("...i,...i->...", c - b, c - b),
                        np.einsum("...i,...i->...", a - c, a - c),
                    ]
                )
            )
            footprint = np.sqrt(2.0) * pixel_angle * np.linalg.norm((a + b + c) / 3.0, axis=-1)
            keep = (
                all_vertices_valid
                & (log_span <= jump_limit)
                & (longest <= max_stretch * np.maximum(footprint, 1e-9))
            )
            return indices[keep]

        faces = np.concatenate(
            (
                keep_local_triangles(first, first_depth),
                keep_local_triangles(second, second_depth),
            ),
            axis=0,
        )
        point_parts.append(xyz)
        color_parts.append(colors)
        if len(faces):
            triangle_parts.append(faces)
        vertex_offset += len(xyz)

    if not point_parts or not triangle_parts:
        raise ValueError("Not enough valid neighboring depth samples to form a mesh")
    points = np.concatenate(point_parts)
    colors = np.concatenate(color_parts)
    triangles = np.concatenate(triangle_parts)
    points, colors, triangles, welded_count = _weld_cube_seams_reference(
        points,
        colors,
        triangles,
        face_grids,
        seam_tolerance_m=seam_tolerance_m,
        seam_tolerance_ratio=seam_tolerance_ratio,
    )
    return points, colors, triangles, welded_count