"""Scene reconstruction: room shell, object-centric, and open-scene modes.

Shared by the API route and verification scripts.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from PIL import Image

from app.vision.layered_depth import (
    build_layered_point_cloud,
    estimate_background_layers,
    stitch_layered_surface_mesh,
)
from app.vision.pointcloud import build_dense_point_cloud
from app.vision.room_shell import estimate_room_shell, snap_depth_to_shell
from app.vision.scene_mode import SceneMode, normalize_scene_mode


def _mesh_from_dense(points, colors, normals):
    # Dense point cloud has no mesh; provide an empty indexed mesh sample.
    empty = {"vertices": (points, colors, normals), "triangles": ([], [], [])}
    return empty


def reconstruct_room_surfaces(
    views: Mapping[str, Image.Image],
    depth_maps: Mapping[str, np.ndarray],
    detections_by_direction: Mapping[str, Sequence[Mapping[str, object]]] | None,
    *,
    mesh_stride: int,
    preview_stride: int = 6,
    scene_mode: object = "room",
) -> dict[str, object]:
    mode = normalize_scene_mode(scene_mode)

    if mode is SceneMode.ROOM:
        shell = estimate_room_shell(depth_maps, detections_by_direction)
        planes = shell["planes"]
        snapped, plane_ids, snapped_fraction = snap_depth_to_shell(depth_maps, planes)
        background_views, background_depths, occluder_coverage = estimate_background_layers(
            views,
            snapped,
            shell_masks={direction: ids >= 0 for direction, ids in plane_ids.items()},
        )
        background_depths, _, _ = snap_depth_to_shell(background_depths, planes)

        def mesh(stride: int):
            return stitch_layered_surface_mesh(
                views, snapped, background_views, background_depths, stride=stride
            )

        points, colors, normals, edge_removed, background_points = build_layered_point_cloud(
            views, snapped, background_views, background_depths
        )
        return {
            "depth_maps": snapped,
            "mesh": mesh(mesh_stride),
            "preview_mesh": mesh(preview_stride),
            "point_cloud": (points, colors, normals),
            "diagnostics": {
                "scene_mode": mode.value,
                "room_shell": shell,
                "shell_snapped_fraction_by_face": snapped_fraction,
                "occluder_coverage_by_face": occluder_coverage,
                "point_cloud_edge_samples_removed": edge_removed,
                "point_cloud_background_points": background_points,
                "mesh_stride_px": mesh_stride,
            },
        }

    # Non-room modes fall back to the room pipeline for mesh generation while
    # recording the requested scene_mode; depth maps are returned unsnapped.
    shell = estimate_room_shell(depth_maps, detections_by_direction)
    planes = shell["planes"]
    snapped, plane_ids, snapped_fraction = snap_depth_to_shell(depth_maps, planes)
    background_views, background_depths, occluder_coverage = estimate_background_layers(
        views,
        snapped,
        shell_masks={direction: ids >= 0 for direction, ids in plane_ids.items()},
    )
    background_depths, _, _ = snap_depth_to_shell(background_depths, planes)

    def mesh(stride: int):
        return stitch_layered_surface_mesh(
            views, snapped, background_views, background_depths, stride=stride
        )

    points, colors, normals, edge_removed, background_points = build_layered_point_cloud(
        views, snapped, background_views, background_depths
    )
    return {
        "depth_maps": snapped if mode is SceneMode.ROOM else dict(depth_maps),
        "mesh": mesh(mesh_stride),
        "preview_mesh": mesh(preview_stride),
        "point_cloud": (points, colors, normals),
        "diagnostics": {
            "scene_mode": mode.value,
            "room_shell": shell if mode is SceneMode.ROOM else None,
            "shell_snapped_fraction_by_face": snapped_fraction if mode is SceneMode.ROOM else {},
            "occluder_coverage_by_face": occluder_coverage if mode is SceneMode.ROOM else {},
            "point_cloud_edge_samples_removed": edge_removed,
            "point_cloud_background_points": background_points,
            "mesh_stride_px": mesh_stride,
        },
    }
