"""Project an equirectangular panorama into six perspective cube faces.

The returned views use a right-handed world coordinate system: +X is right,
+Y is up, and +Z is forward. Each view is an RGB Pillow image keyed by its
direction (``front``, ``right``, ``back``, ``left``, ``up``, ``down``).
"""

from __future__ import annotations

import math
from typing import Final

import cv2
import numpy as np
from PIL import Image

FaceBasis = tuple[tuple[float, float, float], ...]

# Each basis is ordered as (forward, camera-right, camera-up). These choices
# keep the horizontal faces upright and give adjacent faces matching edges.
_FACE_BASES: Final[dict[str, FaceBasis]] = {
    "front": ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "right": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "back": ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    "left": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "up": ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    "down": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
}


def get_face_basis(direction: str) -> FaceBasis:
    """Return the (forward, camera-right, camera-up) basis for a cube face."""
    try:
        return _FACE_BASES[direction]
    except KeyError as exc:
        raise ValueError(f"Unknown panorama face direction: {direction}") from exc


def _face_maps(
    width: int,
    height: int,
    face_size: int,
    fov_degrees: float,
    basis: FaceBasis,
) -> tuple[np.ndarray, np.ndarray]:
    """Build source-image coordinates for one perspective face."""
    forward, camera_right, camera_up = (
        np.asarray(vector, dtype=np.float32) for vector in basis
    )

    # Pixel centers map symmetrically around the optical axis. A square output
    # uses the same focal length in both dimensions.
    pixel = np.arange(face_size, dtype=np.float32) + 0.5
    axis = (2.0 * pixel / face_size) - 1.0
    tangent = math.tan(math.radians(fov_degrees) / 2.0)
    horizontal, vertical = np.meshgrid(axis * tangent, -axis * tangent)

    rays = (
        forward[None, None, :]
        + horizontal[..., None] * camera_right[None, None, :]
        + vertical[..., None] * camera_up[None, None, :]
    )
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)

    longitude = np.arctan2(rays[..., 0], rays[..., 2])
    latitude = np.arcsin(np.clip(rays[..., 1], -1.0, 1.0))
    map_x = ((longitude / (2.0 * math.pi) + 0.5) * width - 0.5).astype(np.float32)
    map_y = ((0.5 - latitude / math.pi) * height - 0.5).astype(np.float32)

    # Horizontal panorama coordinates wrap at the 360-degree seam.
    map_x %= width
    return map_x, map_y


def project_equirectangular(
    panorama: Image.Image,
    face_size: int = 512,
    fov_degrees: float = 90.0,
) -> dict[str, Image.Image]:
    """Create six square perspective views from an equirectangular panorama.

    Args:
        panorama: Source image whose horizontal axis spans 360 degrees and
            vertical axis spans 180 degrees.
        face_size: Width and height, in pixels, of each returned view.
        fov_degrees: Horizontal and vertical field of view for each square
            view. Must be greater than 0 and less than 180 degrees.

    Returns:
        A dictionary of RGB Pillow images in the order front, right, back,
        left, up, down.

    Raises:
        TypeError: If ``panorama`` is not a Pillow image.
        ValueError: If the image or projection parameters are invalid.
    """
    if not isinstance(panorama, Image.Image):
        raise TypeError("panorama must be a Pillow Image")
    if isinstance(face_size, bool) or not isinstance(face_size, int) or face_size <= 0:
        raise ValueError("face_size must be a positive integer")
    if not math.isfinite(fov_degrees) or not 0.0 < fov_degrees < 180.0:
        raise ValueError("fov_degrees must be finite and between 0 and 180")

    width, height = panorama.size
    if width < 2 or height < 2:
        raise ValueError("panorama must be at least 2 pixels wide and high")

    source = np.asarray(panorama.convert("RGB"))
    # Replicate poles, but interpolate across the longitude seam.
    padded = np.concatenate((source[:, -1:], source, source[:, :1]), axis=1)
    views: dict[str, Image.Image] = {}
    for direction, basis in _FACE_BASES.items():
        map_x, map_y = _face_maps(
            width,
            height,
            face_size,
            fov_degrees,
            basis,
        )
        projected = cv2.remap(
            padded,
            map_x + 1.0,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        views[direction] = Image.fromarray(projected, mode="RGB")

    return views
