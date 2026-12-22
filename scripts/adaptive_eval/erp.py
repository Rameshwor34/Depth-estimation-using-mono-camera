"""Equirectangular (ERP) geometry for the benchmark.

Same convention as ``backend/app/hifi/sphere.py`` (full 360x180 panoramas only):
right-handed world, +X right, +Y up, +Z forward; lon = atan2(x, z) in [-pi, pi),
lat = asin(y); pixel (c, r) has its centre at
    lon = ((c + 0.5) / W - 0.5) * 2*pi,   lat = pi/2 - (r + 0.5) / H * pi.
Kept dependency-free (numpy + OpenCV) so the benchmark can score baselines that
never import the app.
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

CUBE_FACES = {  # name -> (forward, right, up), all unit vectors in world coordinates
    "front": ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "right": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "back": ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    "left": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "up": ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    "down": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
}


def lonlat_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    lon = ((np.arange(w) + 0.5) / w - 0.5) * 2 * math.pi
    lat = math.pi / 2 - (np.arange(h) + 0.5) / h * math.pi
    return np.meshgrid(lon, lat)


def lonlat_to_dirs(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    c = np.cos(lat)
    return np.stack([c * np.sin(lon), np.sin(lat), c * np.cos(lon)], axis=-1)


def dirs_to_lonlat(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.maximum(np.linalg.norm(d, axis=-1), 1e-12)
    return np.arctan2(d[..., 0], d[..., 2]), np.arcsin(np.clip(d[..., 1] / n, -1.0, 1.0))


def erp_dirs(h: int, w: int) -> np.ndarray:
    return lonlat_to_dirs(*lonlat_grid(h, w))


def area_weights(h: int, w: int) -> np.ndarray:
    """Solid angle of each ERP pixel (proportional to cos(lat)); sums to 1."""
    _, lat = lonlat_grid(h, w)
    wgt = np.cos(lat)
    return wgt / wgt.sum()


def lonlat_to_pixel(lon: np.ndarray, lat: np.ndarray, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Continuous pixel coordinates, pixel centres at integers (cv2 convention)."""
    x = (lon / (2 * math.pi) + 0.5) * w - 0.5
    y = (math.pi / 2 - lat) / math.pi * h - 0.5
    return x, y


def sample(img: np.ndarray, dirs: np.ndarray, nearest: bool = False) -> np.ndarray:
    """Sample an ERP image along directions, wrapping in longitude.

    ``nearest`` must be used for depth/range and masks (no blending across edges).
    """
    h, w = img.shape[:2]
    x, y = lonlat_to_pixel(*dirs_to_lonlat(dirs), h, w)
    pad = 2
    src = np.concatenate([img[:, -pad:], img, img[:, :pad]], axis=1)
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    out = cv2.remap(np.ascontiguousarray(src), (x + pad).astype(np.float32), y.astype(np.float32),
                    interp, borderMode=cv2.BORDER_REPLICATE)
    return out


def cube_face_dirs(face: str, size: int) -> np.ndarray:
    f, r, u = (np.asarray(v, dtype=np.float64) for v in CUBE_FACES[face])
    t = (np.arange(size) + 0.5) / size * 2 - 1
    xs, ys = np.meshgrid(t, -t)
    d = f + xs[..., None] * r + ys[..., None] * u
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


@lru_cache(maxsize=6)
def _maps(face, size, h, w):
    x, y = lonlat_to_pixel(*dirs_to_lonlat(cube_face_dirs(face, size)), h, w)
    return (x + 2).astype(np.float32), y.astype(np.float32)


def to_cube(img: np.ndarray, size: int, nearest: bool = True) -> dict[str, np.ndarray]:
    src = np.concatenate([img[:, -2:], img, img[:, :2]], axis=1)
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return {k: cv2.remap(src, *_maps(k, size, *img.shape[:2]), interp,
                         borderMode=cv2.BORDER_REPLICATE) for k in CUBE_FACES}


def resize_range(r: np.ndarray, h: int, w: int) -> np.ndarray:
    """Resize a range map to (h, w) with nearest sampling: never invents depths across edges."""
    if r.shape == (h, w):
        return r.astype(np.float32)
    out = cv2.resize(np.nan_to_num(r.astype(np.float32), nan=0.0), (w, h), interpolation=cv2.INTER_NEAREST)
    out[~(out > 0)] = np.nan
    return out
