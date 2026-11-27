"""Pre-optimization build_dense_point_cloud (sequential), kept as an exactness oracle."""
from __future__ import annotations

import numpy as np

from app.vision.panorama_projection import get_face_basis
from app.vision.pointcloud import _smooth_depth_mask, _validated_depth_map
from app.vision.room_shell import _face_rays


def build_dense_point_cloud_reference(
    views,
    depth_maps,
    *,
    fov_degrees=90.0,
    max_depth_m=20.0,
    max_neighbor_jump=0.05,
):
    if set(views) != set(depth_maps):
        raise ValueError("RGB views and depth maps must have matching directions")
    if not np.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("fov_degrees must be between 0 and 180 degrees")
    if not np.isfinite(max_neighbor_jump) or max_neighbor_jump <= 0:
        raise ValueError("max_neighbor_jump must be positive and finite")

    tangent = np.tan(np.deg2rad(fov_degrees / 2.0))

    def process_face(item):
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
        grid = depth[..., None] * _face_rays(direction, height, width, fov_degrees)
        if height >= 2:
            along_rows = np.gradient(grid, axis=0)
        else:
            along_rows = depth[..., None] * (-2.0 * tangent / height) * camera_up
        if width >= 2:
            along_columns = np.gradient(grid, axis=1)
        else:
            along_columns = depth[..., None] * (2.0 * tangent / width) * camera_right
        normals = np.cross(along_columns, along_rows)
        normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-12)
        facing_away = np.sum(normals * grid, axis=2) > 0
        normals[facing_away] *= -1.0

        return (
            grid[smooth].astype(np.float32, copy=False),
            rgb[smooth],
            normals[smooth].astype(np.float32, copy=False),
            removed_here,
        )

    faces = [process_face(item) for item in views.items()]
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