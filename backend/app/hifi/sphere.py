"""Spherical geometry shared by every HiFi stage.

Conventions match ``app.vision.panorama_projection``: right-handed world,
+X right, +Y up, +Z forward. Longitude is atan2(x, z) in [-π, π) increasing to
the right; latitude is asin(y) in [-π/2, π/2]. An equirectangular (ERP) pixel
(column c, row r) has its *centre* at
    lon = ((c + 0.5) / W - 0.5) · 2π
    lat = lat_top - (r + 0.5) / H · v_fov
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ErpCoverage:
    """Vertical coverage of an equirectangular image.

    A full panorama has ``v_fov_deg = 180`` and ``pitch_deg = 0``. A cropped one
    (e.g. 2047×708) covers ``360·H/W`` degrees if its horizontal span is 360°
    and its pixels are square in angle. ``pitch_deg`` moves the covered band up
    (positive) or down.
    """

    width: int
    height: int
    v_fov_deg: float = 180.0
    pitch_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("ERP coverage dimensions must be positive")
        if not 0 < self.v_fov_deg <= 180:
            raise ValueError("vertical field of view must be in (0, 180]")
        if not math.isfinite(self.pitch_deg) or not -90 <= self.pitch_deg <= 90:
            raise ValueError("pitch must be finite and in [-90, 90] degrees")

    @property
    def lat_top(self) -> float:
        return math.radians(min(90.0, self.v_fov_deg / 2 + self.pitch_deg))

    @property
    def lat_bottom(self) -> float:
        return math.radians(max(-90.0, -self.v_fov_deg / 2 + self.pitch_deg))

    @property
    def is_full(self) -> bool:
        return abs(self.v_fov_deg - 180.0) < 1e-6 and abs(self.pitch_deg) < 1e-6

    @property
    def pixels_per_degree(self) -> float:
        return self.width / 360.0

    def lonlat_to_pixel(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Continuous pixel coordinates (pixel centres at integers, cv2 convention)."""
        x = (np.asarray(lon) / (2 * math.pi) + 0.5) * self.width - 0.5
        span = self.lat_top - self.lat_bottom
        y = (self.lat_top - np.asarray(lat)) / span * self.height - 0.5
        return x, y

    def observed(self, lat: np.ndarray) -> np.ndarray:
        lat = np.asarray(lat)
        return (lat <= self.lat_top + 1e-9) & (lat >= self.lat_bottom - 1e-9)


def detect_coverage(width: int, height: int, v_fov_override: float | None = None,
                    pitch_deg: float = 0.0) -> ErpCoverage:
    """Infer vertical coverage without stretching: v_fov = 360·H/W (capped at 180)."""
    if width <= 0 or height <= 0:
        raise ValueError("ERP coverage dimensions must be positive")
    if v_fov_override is not None:
        v_fov = float(v_fov_override)
    else:
        v_fov = min(180.0, 360.0 * height / width)
        if abs(v_fov - 180.0) < 0.5:  # tolerate off-by-one sizes such as 8192×4095
            v_fov = 180.0
    if not 0 < v_fov <= 180:
        raise ValueError("vertical field of view must be in (0, 180]")
    return ErpCoverage(width, height, v_fov, pitch_deg)


def dirs_to_lonlat(dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(dirs, dtype=np.float64)
    n = np.linalg.norm(d, axis=-1)
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1] / np.maximum(n, 1e-12), -1, 1))
    return lon, lat


def lonlat_to_dirs(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    c = np.cos(lat)
    return np.stack((c * np.sin(lon), np.sin(lat), c * np.cos(lon)), axis=-1)


def erp_grid(width: int, height: int, coverage: ErpCoverage | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Longitude/latitude of every pixel centre of a width×height ERP grid."""
    lat_top = coverage.lat_top if coverage else math.pi / 2
    lat_bot = coverage.lat_bottom if coverage else -math.pi / 2
    lon = ((np.arange(width) + 0.5) / width - 0.5) * 2 * math.pi
    lat = lat_top - (np.arange(height) + 0.5) / height * (lat_top - lat_bot)
    return np.meshgrid(lon, lat)


def planar_to_radial(depth: np.ndarray, fov_x_deg: float, fov_y_deg: float | None = None) -> np.ndarray:
    """r = z·sqrt(1 + x² + y²) for a centred pinhole with pixel-centre sampling."""
    depth = np.asarray(depth, dtype=np.float64)
    h, w = depth.shape
    tx = math.tan(math.radians(fov_x_deg) / 2)
    ty = math.tan(math.radians(fov_y_deg if fov_y_deg else fov_x_deg) / 2)
    x = (2 * (np.arange(w) + 0.5) / w - 1) * tx
    y = (2 * (np.arange(h) + 0.5) / h - 1) * ty
    xx, yy = np.meshgrid(x, y)
    return depth * np.sqrt(1 + xx * xx + yy * yy)


def radial_to_planar(radial: np.ndarray, fov_x_deg: float, fov_y_deg: float | None = None) -> np.ndarray:
    ones = np.ones_like(np.asarray(radial, dtype=np.float64))
    return np.asarray(radial, dtype=np.float64) / planar_to_radial(ones, fov_x_deg, fov_y_deg)
