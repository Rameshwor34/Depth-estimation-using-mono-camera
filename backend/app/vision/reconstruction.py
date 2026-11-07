"""Room-surface reconstruction: shell planes + depth-derived details.

Shared by the API route and the verification scripts so that both run the
exact same steps.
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
from app.vision.room_shell import estimate_room_shell, snap_depth_to_shell


def reconstruct_room_surfaces(
    views: Mapping[str, Image.Image],
    depth_maps: Mapping[str, np.ndarray],
    detections_by_direction: Mapping[str, Sequence[Mapping[str, object]]] | None,
    *,
    mesh_stride: int,
    preview_stride: int = 6,
) -> dict[str, object]:
    """Fit the room shell, snap its inliers, then build mesh and point cloud.

    1. Fit supported floor/ceiling/wall planes (YOLO boxes excluded from fit).
    2. Snap coherent plane-inlier regions onto their planes along their rays.
    3. Estimate a background layer behind non-shell occluders (furniture).
    4. Mesh both layers with the depth-edge and stretch tests.
    """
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
            "room_shell": shell,
            "shell_snapped_fraction_by_face": snapped_fraction,
            "occluder_coverage_by_face": occluder_coverage,
            "point_cloud_edge_samples_removed": edge_removed,
            "point_cloud_background_points": background_points,
            "mesh_stride_px": mesh_stride,
        },
    }
