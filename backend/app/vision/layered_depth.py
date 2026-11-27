"""Background (occluded) depth layer for cube faces, for novel-view hole filling.

A single panorama has no samples behind foreground objects. When the
reconstruction is viewed from anywhere but the capture point, those regions
appear as holes. Following layered-depth-image practice, each face gets a
second layer: room-shell depth continued behind detected occluders, with
inpainted color. The capture-point view is unchanged because that layer lies
strictly behind the original surface.
"""

from __future__ import annotations

from typing import Mapping

import cv2
import numpy as np
from PIL import Image

from app.vision.parallel import map_ordered
from app.vision.morphology import morph_open
from app.vision.pointcloud import build_dense_point_cloud, stitch_surface_mesh


def _odd_reflect_pad(array: np.ndarray, pad: int) -> np.ndarray:
    """Pad so that affine ramps continue linearly past the border."""
    return np.pad(array, pad, mode="reflect", reflect_type="odd")


def _prepare_background_face(
    inputs: tuple[
        str,
        Image.Image,
        np.ndarray,
        np.ndarray | None,
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        int,
    ],
) -> tuple[str, Image.Image, np.ndarray, float]:
    (
        direction,
        image,
        depth,
        shell_mask,
        pad,
        disk,
        speck,
        ring,
        min_relief,
        inpaint_radius_px,
    ) = inputs

    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.05)
    inverse = np.where(valid, 1.0 / np.maximum(depth, 0.05), 0.0).astype(np.float32)
    opened = morph_open(_odd_reflect_pad(inverse, pad), disk)
    envelope = np.minimum(opened[pad:-pad, pad:-pad], inverse)
    occluder = valid & (envelope > 1e-6) & (inverse > envelope * (1.0 + min_relief))
    if shell_mask is not None:
        occluder &= ~np.asarray(shell_mask, dtype=bool)
    occluder = cv2.morphologyEx(occluder.astype(np.uint8), cv2.MORPH_OPEN, speck)
    layer = cv2.dilate(occluder, ring).astype(bool) & valid & (envelope > 1e-6)

    background = np.full(depth.shape, np.nan, dtype=np.float32)
    background[layer] = 1.0 / envelope[layer]
    rgb = np.asarray(image.convert("RGB"))
    filled = cv2.inpaint(
        rgb, layer.astype(np.uint8), inpaint_radius_px, cv2.INPAINT_TELEA
    )
    background_view = Image.fromarray(filled, mode="RGB")
    coverage = round(float(occluder.mean()), 4)

    return direction, background_view, background, coverage


def estimate_background_layers(
    views: Mapping[str, Image.Image],
    depth_maps: Mapping[str, np.ndarray],
    *,
    kernel_px: int = 101,
    min_relief: float = 0.08,
    overlap_px: int = 4,
    inpaint_radius_px: int = 7,
    shell_masks: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, Image.Image], dict[str, np.ndarray], dict[str, float]]:
    """Return per-face background colors, background depths and coverage.

    Inverse depth is affine over any plane in a pinhole image, so a grey-scale
    opening of inverse depth removes nearer objects narrower than
    ``kernel_px`` while leaving walls, floors and concave room corners intact.
    Pixels whose inverse depth exceeds that envelope by ``min_relief`` are
    occluders. ``shell_masks`` marks fitted room-shell pixels, which are never
    occluders: otherwise a narrow protruding wall would get a fake surface
    behind it, outside the room. Background depth is NaN outside the
    (slightly dilated) occluder mask so it can be meshed as a separate layer.
    """
    if kernel_px < 3 or kernel_px % 2 == 0:
        raise ValueError("kernel_px must be an odd integer of at least 3")
    if not 0 < min_relief < 1:
        raise ValueError("min_relief must be between 0 and 1")
    if overlap_px < 0 or inpaint_radius_px < 1:
        raise ValueError("overlap_px must be non-negative and inpaint_radius_px positive")

    pad = kernel_px // 2
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    speck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ring = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * overlap_px + 1, 2 * overlap_px + 1)
    )
    face_inputs = [
        (
            direction,
            image,
            depth_maps[direction],
            (
                shell_masks[direction]
                if shell_masks is not None and direction in shell_masks
                else None
            ),
            pad,
            disk,
            speck,
            ring,
            min_relief,
            inpaint_radius_px,
        )
        for direction, image in views.items()
    ]

    background_views: dict[str, Image.Image] = {}
    background_depths: dict[str, np.ndarray] = {}
    coverage: dict[str, float] = {}

    prepared_faces = map_ordered(_prepare_background_face, face_inputs)
    for direction, background_view, background, face_coverage in prepared_faces:
        background_views[direction] = background_view
        background_depths[direction] = background
        coverage[direction] = face_coverage

    return background_views, background_depths, coverage


def stitch_layered_surface_mesh(
    views: Mapping[str, Image.Image],
    depth_maps: Mapping[str, np.ndarray],
    background_views: Mapping[str, Image.Image],
    background_depths: Mapping[str, np.ndarray],
    *,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Mesh the visible surface plus the occluded background layer."""
    points, colors, triangles, welded = stitch_surface_mesh(views, depth_maps, stride=stride)
    if not any(np.isfinite(depth).any() for depth in background_depths.values()):
        return points, colors, triangles, welded
    try:
        back_points, back_colors, back_triangles, back_welded = stitch_surface_mesh(
            background_views, background_depths, stride=stride
        )
    except ValueError:
        return points, colors, triangles, welded
    return (
        np.concatenate((points, back_points)),
        np.concatenate((colors, back_colors)),
        np.concatenate((triangles, back_triangles + len(points))).astype(np.int32),
        welded + back_welded,
    )


def build_layered_point_cloud(
    views: Mapping[str, Image.Image],
    depth_maps: Mapping[str, np.ndarray],
    background_views: Mapping[str, Image.Image],
    background_depths: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Dense visible point cloud plus background-layer points.

    Returns points, colors, normals, depth-edge samples removed and the number
    of background points appended.
    """
    points, colors, normals, removed = build_dense_point_cloud(views, depth_maps)
    if not any(np.isfinite(depth).any() for depth in background_depths.values()):
        return points, colors, normals, removed, 0
    try:
        back_points, back_colors, back_normals, _ = build_dense_point_cloud(
            background_views, background_depths
        )
    except ValueError:
        return points, colors, normals, removed, 0
    return (
        np.concatenate((points, back_points)),
        np.concatenate((colors, back_colors)),
        np.concatenate((normals, back_normals)),
        removed,
        len(back_points),
    )
