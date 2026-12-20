"""Projection between equirectangular panoramas and perspective views.

Fixes over ``app.vision.panorama_projection`` (kept unchanged for quality=standard):
* face size follows the source (``analysis_face_size`` = min(ceil(W/π), 2048));
* pixel centres are handled exactly (no half-pixel shift);
* longitude wraps, latitude does not (the old ``BORDER_WRAP`` bled the nadir row
  into the zenith);
* non-2:1 inputs are mapped to their real vertical coverage instead of being
  stretched to 180°; rays outside the coverage are returned as unobserved;
* Lanczos sampling by default.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from app.hifi.sphere import ErpCoverage, dirs_to_lonlat

CUBE_BASES = {
    "front": ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "right": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "back": ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    "left": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "up": ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    "down": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
}
WRAP_PAD = 8  # columns copied from the opposite edge so kernels wrap in longitude


def analysis_face_size(width: int, cap: int = 2048) -> int:
    """Face edge giving the source's angular density at a 90° face centre."""
    return int(min(math.ceil(width / math.pi), cap))


def texture_face_size(width: int, cap: int = 4096) -> int:
    return int(min(math.ceil(width / math.pi), cap))


@dataclass(frozen=True)
class View:
    forward: tuple[float, float, float]
    right: tuple[float, float, float]
    up: tuple[float, float, float]
    fov_deg: float
    size: int

    def rays(self) -> np.ndarray:
        """Unit ray per pixel centre, shape (size, size, 3)."""
        f, r, u = (np.asarray(v, dtype=np.float64) for v in (self.forward, self.right, self.up))
        t = math.tan(math.radians(self.fov_deg) / 2)
        a = (2 * (np.arange(self.size) + 0.5) / self.size - 1) * t
        x, y = np.meshgrid(a, -a)
        d = f + x[..., None] * r + y[..., None] * u
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def project(self, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel coordinates (cv2 convention) of unit directions and an in-front mask."""
        f, r, u = (np.asarray(v, dtype=np.float64) for v in (self.forward, self.right, self.up))
        z = dirs @ f
        t = math.tan(math.radians(self.fov_deg) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (dirs @ r) / z / t
            y = (dirs @ u) / z / t
        px = (x + 1) * self.size / 2 - 0.5
        py = (1 - y) * self.size / 2 - 0.5
        return px, py, z > 1e-6


def cube_view(direction: str, size: int, fov_deg: float = 90.0) -> View:
    f, r, u = CUBE_BASES[direction]
    return View(f, r, u, fov_deg, size)


def look_view(lon_deg: float, lat_deg: float, fov_deg: float, size: int) -> View:
    """Perspective view centred on (lon, lat) with a level horizon (no roll)."""
    lon, lat = math.radians(lon_deg), math.radians(lat_deg)
    f = np.array([math.cos(lat) * math.sin(lon), math.sin(lat), math.cos(lat) * math.cos(lon)])
    # Longitude derivative yields the east tangent even at the poles.
    r = np.array([math.cos(lon), 0.0, -math.sin(lon)])
    u = np.cross(f, r)
    return View(tuple(f), tuple(r), tuple(u), fov_deg, size)


def _wrap_padded(source: np.ndarray) -> np.ndarray:
    return np.pad(source, [(0, 0), (WRAP_PAD, WRAP_PAD)] + [(0, 0)] * (source.ndim - 2), mode="wrap")


def sample_erp(source: np.ndarray, coverage: ErpCoverage, dirs: np.ndarray,
               interpolation: int = cv2.INTER_LANCZOS4) -> tuple[np.ndarray, np.ndarray]:
    """Sample an ERP image along unit directions; returns (values, observed mask)."""
    if source.ndim not in (2, 3) or source.shape[:2] != (coverage.height, coverage.width):
        raise ValueError("ERP source shape must match its coverage dimensions")
    lon, lat = dirs_to_lonlat(dirs)
    x, y = coverage.lonlat_to_pixel(lon, lat)
    x = np.mod(x + 0.5, coverage.width) - 0.5 + WRAP_PAD
    observed = coverage.observed(lat)
    # clamp rows at the poles instead of wrapping; outside coverage -> masked
    y = np.clip(y, -0.5, coverage.height - 0.5)
    padded = _wrap_padded(source)
    out = cv2.remap(padded, x.astype(np.float32), y.astype(np.float32), interpolation,
                    borderMode=cv2.BORDER_REPLICATE)
    if out.ndim == 3:
        out[~observed] = 0
    else:
        out = np.where(observed, out, np.nan if np.issubdtype(out.dtype, np.floating) else 0)
    return out, observed


def render_view(source: np.ndarray, coverage: ErpCoverage, view: View,
                interpolation: int = cv2.INTER_LANCZOS4) -> tuple[np.ndarray, np.ndarray]:
    return sample_erp(source, coverage, view.rays(), interpolation)


def project_cube(source: np.ndarray, coverage: ErpCoverage, size: int | None = None,
                 interpolation: int = cv2.INTER_LANCZOS4) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    size = size or analysis_face_size(coverage.width)
    return {name: render_view(source, coverage, cube_view(name, size), interpolation) for name in CUBE_BASES}


def view_to_erp(values: np.ndarray, view: View, erp_w: int, erp_h: int,
                coverage: ErpCoverage | None = None, interpolation: int = cv2.INTER_LINEAR
                ) -> tuple[np.ndarray, np.ndarray]:
    """Resample a perspective-view map onto an ERP grid (NaN where unseen)."""
    from app.hifi.sphere import erp_grid, lonlat_to_dirs

    lon, lat = erp_grid(erp_w, erp_h, coverage)
    dirs = lonlat_to_dirs(lon, lat)
    return sample_projected(values, view, *view.project(dirs), interpolation)


def sample_projected(values: np.ndarray, view: View, px: np.ndarray, py: np.ndarray,
                     front: np.ndarray, interpolation: int = cv2.INTER_LINEAR
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Sample a precomputed view projection without modifying its coordinates."""
    # half a pixel of tolerance so rays exactly on a shared view edge are seen by both views
    inside = front & (px >= -1.0) & (px <= view.size) & (py >= -1.0) & (py <= view.size)
    px = np.where(inside, np.clip(px, 0, view.size - 1), -10).astype(np.float32)
    py = np.where(inside, np.clip(py, 0, view.size - 1), -10).astype(np.float32)
    src = np.asarray(values, dtype=np.float32)
    out = cv2.remap(src, px, py, interpolation, borderMode=cv2.BORDER_REPLICATE)
    out[~inside] = np.nan
    return out, inside
