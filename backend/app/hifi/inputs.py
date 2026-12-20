"""Phase B input handling: keep original pixels, detect coverage, level the horizon."""
from __future__ import annotations

import io
import logging
import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.hifi.projection import cube_view, render_view
from app.hifi.sphere import ErpCoverage, detect_coverage

log = logging.getLogger("depthroom.hifi")
MAX_PIXELS = 16384 * 8192
LOW_RES_WIDTH = 6000


@dataclass
class PanoramaInput:
    rgb: np.ndarray                 # H×W×3 uint8, original pixels
    coverage: ErpCoverage
    gravity_rotation: np.ndarray    # 3×3, world = R @ camera
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def decode(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError(f"Panorama {im.width}x{im.height} exceeds 16384x8192")
        Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, MAX_PIXELS + 1)
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"))


def env_float(name: str) -> float | None:
    value = os.getenv(name)
    try:
        parsed = float(value) if value not in (None, "") else None
        return parsed if parsed is not None and math.isfinite(parsed) else None
    except ValueError:
        return None


def prepare(rgb: np.ndarray, v_fov_override: float | None = None, pitch_deg: float | None = None,
            level: bool = True) -> PanoramaInput:
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3
            or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 2):
        raise ValueError("panorama must be an HxWx3 uint8 image, at least 2x2")
    h, w = rgb.shape[:2]
    v_fov_override = v_fov_override if v_fov_override is not None else env_float("DEPTHROOM_VFOV_DEG")
    pitch = pitch_deg if pitch_deg is not None else (env_float("DEPTHROOM_PITCH_DEG") or 0.0)
    coverage = detect_coverage(w, h, v_fov_override, pitch)
    warnings = []
    if not coverage.is_full:
        warnings.append(f"Input {w}x{h} is not 2:1: mapped to {coverage.v_fov_deg:.1f} deg vertical "
                        f"coverage (pitch {pitch:+.1f}); latitudes outside are unobserved")
    if w < LOW_RES_WIDTH:
        warnings.append(f"Source resolution limits close-zoom clarity ({w / 360:.1f} px/deg)")
    for msg in warnings:
        log.warning(msg)
    R, ginfo = estimate_gravity(rgb, coverage) if level else (np.eye(3), {"applied": False})
    return PanoramaInput(rgb, coverage, R, warnings,
                         {"width": w, "height": h, "pixels_per_degree": w / 360, "v_fov_deg": coverage.v_fov_deg,
                          "pitch_deg": pitch, "gravity": ginfo})


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    sine = np.linalg.norm(v)
    if sine < 1e-12:
        if c >= 0:
            return np.eye(3)
        orthogonal = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
        orthogonal /= np.linalg.norm(orthogonal)
        return 2 * np.outer(orthogonal, orthogonal) - np.eye(3)
    x, y, z = v / sine
    axis = np.array([x, y, z])
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return c * np.eye(3) + (1 - c) * np.outer(axis, axis) + sine * skew


def estimate_gravity(rgb: np.ndarray, coverage: ErpCoverage, face: int = 768,
                     min_deg: float = 0.2, max_deg: float = 15.0) -> tuple[np.ndarray, dict]:
    """Vertical vanishing direction from near-vertical line segments in the side views.

    Each segment and the camera centre span a plane; the vertical direction is the
    vector most orthogonal to all those plane normals (smallest singular vector).
    Returns R with world = R @ camera so the estimated vertical maps to +Y.
    """
    gray_src = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    try:
        lsd = cv2.createLineSegmentDetector()
    except (AttributeError, cv2.error):
        return np.eye(3), {"applied": False, "reason": "LSD unavailable"}
    normals, weights = [], []
    for name in ("front", "right", "back", "left"):
        view = cube_view(name, face)
        img, observed = render_view(gray_src, coverage, view, cv2.INTER_LINEAR)
        lines = lsd.detect(cv2.GaussianBlur(img, (0, 0), 1.0))[0]
        if lines is None:
            continue
        f, r, u = (np.asarray(v, float) for v in (view.forward, view.right, view.up))
        tan = math.tan(math.radians(view.fov_deg) / 2)

        def ray(px: float, py: float) -> np.ndarray:  # continuous, sub-pixel
            d = f + (2 * (px + 0.5) / face - 1) * tan * r + (1 - 2 * (py + 0.5) / face) * tan * u
            return d / np.linalg.norm(d)

        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            length = math.hypot(x2 - x1, y2 - y1)
            if length < face * 0.04:
                continue
            if abs(x2 - x1) > 0.35 * abs(y2 - y1):  # within ~20 deg of image vertical
                continue
            p1, p2 = ray(x1, y1), ray(x2, y2)
            n = np.cross(p1, p2)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            normals.append(n / nn)
            weights.append(length)
    if len(normals) < 12:
        return np.eye(3), {"applied": False, "reason": f"only {len(normals)} vertical segments"}
    N = np.asarray(normals)
    wts = np.asarray(weights)
    v = np.array([0.0, 1.0, 0.0])
    for _ in range(5):  # IRLS: down-weight segments that are not truly vertical
        resid = np.abs(N @ v)
        wr = wts / np.maximum(resid, 0.01)
        _, _, vt = np.linalg.svd(N * np.sqrt(wr)[:, None], full_matrices=False)
        v = vt[-1]
        if v[1] < 0:
            v = -v
    tilt = math.degrees(math.acos(np.clip(v[1], -1, 1)))
    info = {"segments": len(normals), "tilt_deg": tilt, "vertical": v.tolist()}
    if tilt < min_deg or tilt > max_deg:
        info.update(applied=False, reason="tilt below threshold" if tilt < min_deg else "tilt implausible")
        return np.eye(3), info
    info["applied"] = True
    return _rotation_between(v, np.array([0.0, 1.0, 0.0])), info
