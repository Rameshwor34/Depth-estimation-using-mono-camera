"""Verbatim copy of the original dense seam welder, kept as a test oracle."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from app.vision.pointcloud import FACE_SEAMS, _face_edge


def weld_cube_seams_reference(
    points: np.ndarray,
    colors: np.ndarray,
    triangles: np.ndarray,
    face_grids: Mapping[str, np.ndarray],
    *,
    seam_tolerance_m: float,
    seam_tolerance_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    parent = np.arange(len(points), dtype=np.int64)

    def find(vertex: int) -> int:
        root = vertex
        while parent[root] != root:
            root = int(parent[root])
        while parent[vertex] != vertex:
            next_vertex = int(parent[vertex])
            parent[vertex] = root
            vertex = next_vertex
        return root

    def union(first: int, second: int) -> bool:
        first_root = find(first)
        second_root = find(second)
        if first_root == second_root:
            return False
        parent[second_root] = first_root
        return True

    welded_count = 0
    for first, first_side, second, second_side, reverse_second in FACE_SEAMS:
        first_grid = face_grids[first]
        second_grid = face_grids[second]
        first_ids = _face_edge(first_grid, first_side)
        second_ids = _face_edge(second_grid, second_side)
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
        for first_id, second_id in zip(first_ids[gaps <= tolerances], second_ids[gaps <= tolerances]):
            welded_count += int(union(int(first_id), int(second_id)))

    roots = np.fromiter((find(i) for i in range(len(points))), dtype=np.int64, count=len(points))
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

    point_sums = np.zeros((len(unique_roots), 3), dtype=np.float64)
    color_sums = np.zeros((len(unique_roots), 3), dtype=np.float64)
    counts = np.bincount(inverse, minlength=len(unique_roots)).astype(np.float64)
    np.add.at(point_sums, inverse, points)
    np.add.at(color_sums, inverse, colors.astype(np.float64))
    merged_points = (point_sums / counts[:, None]).astype(np.float32)
    merged_colors = np.clip(color_sums / counts[:, None], 0, 255).astype(np.uint8)

    used_vertices, compact_indices = np.unique(merged_triangles, return_inverse=True)
    compact_triangles = compact_indices.reshape(-1, 3).astype(np.int32)
    return (
        merged_points[used_vertices],
        merged_colors[used_vertices],
        compact_triangles,
        welded_count,
    )