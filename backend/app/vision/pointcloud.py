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
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Fit per-face scale corrections so shared cube edges agree in range.

    The six views share camera position and their edge pixels point in nearly
    the same world directions. Robust median range ratios at those edges let us
    reconcile independent monocular predictions before meshing. A geometric
    mean scale of one preserves the model's overall scale as far as possible.
    """
    expected = {name for name in ("front", "right", "back", "left", "up", "down")}
    if set(depth_maps) != expected:
        raise ValueError("Depth maps must contain all six panorama directions")
    if stride < 1 or isinstance(stride, bool):
        raise ValueError("stride must be a positive integer")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")

    radial_grids: dict[str, np.ndarray] = {}
    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))
    for direction, depth_map in depth_maps.items():
        depth = np.asarray(depth_map, dtype=np.float32)[::stride, ::stride]
        height, width = depth.shape
        rows = np.arange(0, np.asarray(depth_maps[direction]).shape[0], stride, dtype=np.float32)
        columns = np.arange(0, np.asarray(depth_maps[direction]).shape[1], stride, dtype=np.float32)
        x, y = np.meshgrid(
            (2.0 * (columns + 0.5) / np.asarray(depth_maps[direction]).shape[1] - 1.0) * tangent,
            (1.0 - 2.0 * (rows + 0.5) / np.asarray(depth_maps[direction]).shape[0]) * tangent,
        )
        radial_grids[direction] = depth * np.sqrt(1.0 + x * x + y * y)

    directions = ["front", "right", "back", "left", "up", "down"]
    equations: list[np.ndarray] = []
    targets: list[float] = []
    for first, first_side, second, second_side, reverse_second in FACE_SEAMS:
        first_range = _face_edge(radial_grids[first], first_side)
        second_range = _face_edge(radial_grids[second], second_side)
        if reverse_second:
            second_range = second_range[::-1]
        valid = (
            np.isfinite(first_range)
            & np.isfinite(second_range)
            & (first_range > 0.05)
            & (second_range > 0.05)
        )
        if np.count_nonzero(valid) < 8:
            continue
        log_ratio = np.log(second_range[valid] / first_range[valid])
        equations.append(
            np.asarray(
                [int(direction == first) - int(direction == second) for direction in directions],
                dtype=np.float64,
            )
        )
        targets.append(float(np.median(log_ratio)))

    if len(equations) < len(directions) - 1:
        raise ValueError("Too few valid shared edges to align the six depth maps")

    matrix = np.stack(equations)
    target = np.asarray(targets, dtype=np.float64)
    log_scales = np.linalg.lstsq(
        np.vstack((matrix, np.ones((1, len(directions)), dtype=np.float64))),
        np.concatenate((target, [0.0])),
        rcond=None,
    )[0]
    log_scales -= log_scales.mean()
    scale_factors = {direction: float(np.exp(log_scales[i])) for i, direction in enumerate(directions)}
    aligned = {
        direction: np.asarray(depth_map, dtype=np.float32) * scale_factors[direction]
        for direction, depth_map in depth_maps.items()
    }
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
    if isinstance(stride, bool) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")
    if not np.isfinite(max_depth_m) or max_depth_m <= 0:
        raise ValueError("max_depth_m must be positive and finite")

    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))
    point_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []

    for direction, image in views.items():
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        depth = np.asarray(depth_maps[direction], dtype=np.float32)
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


def save_ply(points: np.ndarray, colors: np.ndarray, output_path: Path) -> int:
    """Write an XYZRGB binary PLY file and return its vertex count."""
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if colors.shape != points.shape:
        raise ValueError("colors must have shape (N, 3) to match points")
    if len(points) == 0:
        raise ValueError("cannot write a PLY file with no vertices")
    if not np.isfinite(points).all():
        raise ValueError("points must all be finite")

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

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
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
    edge_threshold_m: float = 0.25,
    edge_threshold_ratio: float = 0.08,
    seam_tolerance_m: float = 0.15,
    seam_tolerance_ratio: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Create an edge-aware triangle mesh from the organized RGB-D face grids.

    Adjacent pixels are connected only when their depth difference is modest.
    This keeps triangles from stretching across likely object or wall edges.
    Face boundaries remain separate patches; this function does not claim to
    make a watertight volume.
    """
    if set(views) != set(depth_maps):
        raise ValueError("RGB views and depth maps must have matching directions")
    if isinstance(stride, bool) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")
    if not np.isfinite(max_depth_m) or max_depth_m <= 0:
        raise ValueError("max_depth_m must be positive and finite")
    if edge_threshold_m < 0 or edge_threshold_ratio < 0:
        raise ValueError("depth edge thresholds cannot be negative")

    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))
    point_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    triangle_parts: list[np.ndarray] = []
    face_grids: dict[str, np.ndarray] = {}
    vertex_offset = 0

    for direction, image in views.items():
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        depth = np.asarray(depth_maps[direction], dtype=np.float32)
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

        # The reconstruction is viewed from the panorama origin, inside the
        # room. Row indices increase downward, so this order points normals
        # away from the capture point and hides interior surfaces under
        # single-sided rendering. Reverse each triangle to face the camera.
        first = np.stack((top_left, bottom_right, bottom_left), axis=-1)
        second = np.stack((top_left, top_right, bottom_right), axis=-1)
        first_depth = np.stack((depth_tl, depth_bl, depth_br), axis=-1)
        second_depth = np.stack((depth_tl, depth_br, depth_tr), axis=-1)

        def keep_local_triangles(indices: np.ndarray, depths: np.ndarray) -> np.ndarray:
            all_vertices_valid = np.all(indices >= 0, axis=-1)
            finite_depths = np.all(np.isfinite(depths), axis=-1)
            in_range = np.all((depths > 0.05) & (depths <= max_depth_m), axis=-1)
            depth_span = np.max(depths, axis=-1) - np.min(depths, axis=-1)
            tolerance = np.maximum(
                edge_threshold_m,
                edge_threshold_ratio * np.min(depths, axis=-1),
            )
            keep = all_vertices_valid & finite_depths & in_range & (depth_span <= tolerance)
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
    """Merge only paired cube-edge samples whose reconstructed positions agree."""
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


def save_mesh_ply(
    points: np.ndarray,
    colors: np.ndarray,
    triangles: np.ndarray,
    output_path: Path,
) -> tuple[int, int]:
    """Write an indexed colored triangle mesh as a binary little-endian PLY."""
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    triangles = np.asarray(triangles, dtype=np.int32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if colors.shape != points.shape:
        raise ValueError("colors must have shape (N, 3) to match points")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (M, 3)")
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
    if max_points < 1:
        raise ValueError("max_points must be positive")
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
    if max_triangles < 1:
        raise ValueError("max_triangles must be positive")
    if len(points) != len(colors):
        raise ValueError("points and colors must contain the same number of items")
    if len(triangles) == 0:
        raise ValueError("mesh preview requires at least one triangle")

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
