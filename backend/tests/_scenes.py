"""Shared synthetic box-room scenes for equivalence tests (seams really coincide)."""

import numpy as np
from PIL import Image

from app.vision.room_shell import EXPECTED_DIRECTIONS, _face_rays

PLANES = [
    {"normal": [0.0, -1.0, 0.0], "offset": 1.6},
    {"normal": [0.0, 1.0, 0.0], "offset": 1.3},
    {"normal": [1.0, 0.0, 0.0], "offset": 2.1},
    {"normal": [-1.0, 0.0, 0.0], "offset": 1.9},
    {"normal": [0.0, 0.0, 1.0], "offset": 2.4},
    {"normal": [0.0, 0.0, -1.0], "offset": 2.2},
]


def room_scene(height, width, seed=0, noise=0.004, holes=True, far_patch=True):
    """Return (views, depth_maps) for an axis-aligned box room seen from its center."""
    rng = np.random.default_rng(seed)
    views, depths = {}, {}
    for direction in EXPECTED_DIRECTIONS:
        rays = _face_rays(direction, height, width, 90.0).astype(np.float64)
        distances = np.full((height, width), np.inf)
        for plane in PLANES:
            facing = rays @ np.asarray(plane["normal"], dtype=np.float64)
            with np.errstate(divide="ignore"):
                hit = np.where(facing > 1e-6, plane["offset"] / facing, np.inf)
            distances = np.minimum(distances, hit)
        depth = distances * (1.0 + rng.normal(0.0, noise, distances.shape))
        depth[height // 3 : height // 2, width // 3 : 2 * width // 3] *= 0.7  # depth jump
        if holes:
            depth[rng.random(depth.shape) < 0.02] = np.nan
        if far_patch:
            depth[:2, :3] = 25.0  # beyond max_depth_m
        depths[direction] = depth.astype(np.float32)
        views[direction] = Image.fromarray(
            rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        )
    return views, depths