from typing import Any

import numpy as np

from config import Intrinsics


MIN_VALID_PIXELS = 200


def measure_detection(
    detection: dict[str, Any], depth: np.ndarray, intrinsics: Intrinsics
) -> dict[str, Any] | None:
    mask = detection["mask"]
    valid = mask & np.isfinite(depth) & (depth > 0.1)
    v, u = np.nonzero(valid)
    if len(u) < MIN_VALID_PIXELS:
        return None

    z = depth[v, u]
    x = (u - intrinsics.cx) * z / intrinsics.fx
    y = (v - intrinsics.cy) * z / intrinsics.fy

    x2, x98 = np.percentile(x, [2, 98])
    y2, y98 = np.percentile(y, [2, 98])
    z2, z98 = np.percentile(z, [2, 98])
    distance = float(np.median(z))

    x1, y1, x2_box, y2_box = detection["box"]
    bbox_width = float(max(0.0, x2_box - x1) * distance / intrinsics.fx)
    bbox_height = float(max(0.0, y2_box - y1) * distance / intrinsics.fy)

    # TODO: apply floor-plane correction when camera pose and floor geometry are known.
    return {
        "class": detection["class"],
        "confidence": detection["confidence"],
        "distance_m": distance,
        "width_m": float(x98 - x2),
        "height_m": float(y98 - y2),
        "depth_m": float(z98 - z2),
        "bbox_width_m": bbox_width,
        "bbox_height_m": bbox_height,
        "box": detection["box"],
        "mask": mask,
    }
