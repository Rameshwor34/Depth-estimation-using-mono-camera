"""Analytic validation of the six-view (cube) geometry (Duet directive 5A).

Pure NumPy, no model, no GPU. Provides:

* ray casters for scenes with known geometry (axis-aligned box room, sphere,
  vertical cylinder), giving exact radial range along any unit ray;
* ``face_depths``: exact planar z per cube face (z = r * (d . forward)), with
  optional per-face scale/shift, Gaussian noise and outliers injected;
* ``CUBE_ADJACENCY``: the 12 face pairs that share an edge (opposite faces never do);
* ``pair_disagreement``: for each adjacent pair, the relative range disagreement
  |r_i - r_j| / max(eps0, (r_i + r_j) / 2) sampled along the shared edge, with
  median / p95 / max and the fraction of edge samples that survived masking, so a
  statistic is never improved by masking more without that showing up.

Convention (pinned in tests, recorded in docs/hifi/DECISIONS.md): world +Y up,
+Z = front, +X = right; for every face ``right x up = forward`` (the same
left-handed camera frame for all six faces, as in OpenCV's x-right / z-forward
with image y flipped). Pixel centres sit at (i + 0.5) / N.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.hifi.projection import CUBE_BASES, View, cube_view

CUBE_ADJACENCY: tuple[tuple[str, str], ...] = (
    ("front", "right"), ("right", "back"), ("back", "left"), ("left", "front"),
    ("up", "front"), ("up", "right"), ("up", "back"), ("up", "left"),
    ("down", "front"), ("down", "right"), ("down", "back"), ("down", "left"),
)


# --------------------------------------------------------------------------- scenes
@dataclass(frozen=True)
class BoxRoom:
    """Axis-aligned box [lo, hi] (metres) containing the camera at the origin."""
    lo: tuple[float, float, float] = (-2.5, -1.5, -3.0)
    hi: tuple[float, float, float] = (3.5, 1.2, 4.0)

    def range(self, dirs: np.ndarray) -> np.ndarray:
        lo, hi = np.asarray(self.lo, float), np.asarray(self.hi, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dirs > 0, hi / dirs, np.where(dirs < 0, lo / dirs, np.inf))
        return np.min(t, axis=-1)


@dataclass(frozen=True)
class SphereRoom:
    """Sphere of radius ``radius`` centred at ``centre`` (camera inside)."""
    radius: float = 4.0
    centre: tuple[float, float, float] = (0.4, -0.2, 0.7)

    def range(self, dirs: np.ndarray) -> np.ndarray:
        c = np.asarray(self.centre, float)
        b = dirs @ c
        disc = b * b - (c @ c - self.radius ** 2)
        return b + np.sqrt(np.maximum(disc, 0.0))


@dataclass(frozen=True)
class CylinderRoom:
    """Vertical cylinder (axis +Y through ``axis_xz``) capped by floor and ceiling planes."""
    radius: float = 3.5
    axis_xz: tuple[float, float] = (0.5, -0.3)
    floor_y: float = -1.4
    ceiling_y: float = 1.6

    def range(self, dirs: np.ndarray) -> np.ndarray:
        dx, dy, dz = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        cx, cz = self.axis_xz
        a = dx * dx + dz * dz
        b = -2 * (dx * cx + dz * cz)
        cc = cx * cx + cz * cz - self.radius ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            t_side = np.where(a > 1e-12, (-b + np.sqrt(np.maximum(b * b - 4 * a * cc, 0))) / (2 * a), np.inf)
            t_cap = np.where(dy > 0, self.ceiling_y / dy, np.where(dy < 0, self.floor_y / dy, np.inf))
        return np.minimum(t_side, t_cap)


# --------------------------------------------------------------------------- faces
def face_depths(scene, size: int, *, scale: dict[str, float] | None = None,
                shift: dict[str, float] | None = None, noise: float = 0.0,
                outlier_fraction: float = 0.0, seed: int = 0) -> dict[str, np.ndarray]:
    """Planar z per cube face for ``scene``; corruptions are applied in depth space."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in CUBE_BASES:
        view = cube_view(name, size)
        rays = view.rays()
        z = scene.range(rays) * (rays @ np.asarray(view.forward, float))
        z = z * (scale or {}).get(name, 1.0) + (shift or {}).get(name, 0.0)
        if noise:
            z = z * np.exp(rng.normal(0.0, noise, z.shape))
        if outlier_fraction:
            bad = rng.random(z.shape) < outlier_fraction
            z = np.where(bad, z * rng.uniform(0.3, 3.0, z.shape), z)
        out[name] = z.astype(np.float64)
    return out


def _bilinear(img: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Bilinear sample; within half a pixel outside the grid it extrapolates linearly
    (the shared cube edge lies exactly on the outer pixel boundary, where clamping
    would bias the result by half a pixel's depth gradient)."""
    h, w = img.shape
    px = np.clip(px, -0.5, w - 0.5)
    py = np.clip(py, -0.5, h - 0.5)
    x0 = np.clip(np.floor(px).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(py).astype(int), 0, h - 2)
    fx, fy = px - x0, py - y0
    v00, v01 = img[y0, x0], img[y0, x0 + 1]
    v10, v11 = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy


def shared_edge_dirs(a: str, b: str, samples: int = 256) -> np.ndarray:
    """Unit directions along the cube edge shared by faces ``a`` and ``b`` (corners excluded)."""
    fa = np.asarray(CUBE_BASES[a][0], float)
    fb = np.asarray(CUBE_BASES[b][0], float)
    if abs(fa @ fb) > 1e-9:
        raise ValueError(f"{a} and {b} do not share an edge")
    axis = np.cross(fa, fb)
    t = (np.arange(samples) + 0.5) / samples * 2 - 1
    d = fa[None] + fb[None] + t[:, None] * axis[None]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def face_range_along(depth: np.ndarray, view: View, dirs: np.ndarray) -> np.ndarray:
    """Radial range a face's planar-z map assigns to ``dirs`` (r = z / (d . forward))."""
    px, py, front = view.project(dirs)
    z = _bilinear(depth, px, py)
    cos = dirs @ np.asarray(view.forward, float)
    return np.where(front & (cos > 1e-6), z / np.maximum(cos, 1e-12), np.nan)


def pair_disagreement(depths: dict[str, np.ndarray], *, valid: dict[str, np.ndarray] | None = None,
                      samples: int = 256, eps0: float = 1e-3) -> dict[str, dict]:
    """Relative range disagreement along each of the 12 shared edges.

    ``valid`` optionally masks pixels per face (False = rejected); a sample
    survives only if the nearest pixel is valid in both faces.
    """
    size = next(iter(depths.values())).shape[0]
    report = {}
    for a, b in CUBE_ADJACENCY:
        dirs = shared_edge_dirs(a, b, samples)
        va, vb = cube_view(a, size), cube_view(b, size)
        ra, rb = face_range_along(depths[a], va, dirs), face_range_along(depths[b], vb, dirs)
        ok = np.isfinite(ra) & np.isfinite(rb) & (ra > 0) & (rb > 0)
        if valid is not None:
            for name, view in ((a, va), (b, vb)):
                px, py, _ = view.project(dirs)
                ix = np.clip(np.rint(px).astype(int), 0, size - 1)
                iy = np.clip(np.rint(py).astype(int), 0, size - 1)
                ok &= valid[name][iy, ix]
        rel = np.abs(ra - rb) / np.maximum(eps0, (ra + rb) / 2)
        rel = rel[ok]
        report[f"{a}-{b}"] = {
            "median": float(np.median(rel)) if rel.size else None,
            "p95": float(np.percentile(rel, 95)) if rel.size else None,
            "max": float(rel.max()) if rel.size else None,
            "coverage": float(ok.mean()),
            "n": int(ok.sum()),
        }
    return report


def summarize(report: dict[str, dict]) -> dict:
    meds = [v["median"] for v in report.values() if v["median"] is not None]
    p95 = [v["p95"] for v in report.values() if v["p95"] is not None]
    return {"pairs": len(report), "worst_median": max(meds) if meds else None,
            "worst_p95": max(p95) if p95 else None,
            "worst_max": max((v["max"] for v in report.values() if v["max"] is not None), default=None),
            "min_coverage": min(v["coverage"] for v in report.values())}


def handedness() -> dict[str, float]:
    """(right x up) . forward per face: +1 for every face under the repo convention."""
    return {name: float(np.cross(np.asarray(r, float), np.asarray(u, float)) @ np.asarray(f, float))
            for name, (f, r, u) in CUBE_BASES.items()}


def erp_round_trip_error(width: int = 512, face: int = 256) -> dict:
    """ERP -> cube -> ERP on a smooth longitude/latitude-encoded panorama, in source pixels.

    A smooth field (unit direction components) is sampled to faces and back; the
    returned error is the angular error converted to ERP pixels, weighted by
    cos(latitude) as the directive asks for equirect statistics.
    """
    import cv2

    from app.hifi.projection import project_cube, view_to_erp
    from app.hifi.sphere import detect_coverage, dirs_to_lonlat, erp_grid, lonlat_to_dirs

    height = width // 2
    cov = detect_coverage(width, height)
    lon, lat = erp_grid(width, height)
    src = lonlat_to_dirs(lon, lat).astype(np.float32)
    faces = project_cube(src, cov, size=face, interpolation=cv2.INTER_LINEAR)
    acc = np.zeros((height, width, 3)); cnt = np.zeros((height, width))
    for name, (img, _) in faces.items():
        chans = []
        seen = None
        for c in range(3):
            back, seen = view_to_erp(img[..., c], cube_view(name, face), width, height, cov)
            chans.append(back)
        back = np.stack(chans, -1)
        ok = seen & np.isfinite(back).all(-1)
        acc[ok] += back[ok]; cnt[ok] += 1
    got = acc / np.maximum(cnt, 1)[..., None]
    got /= np.maximum(np.linalg.norm(got, axis=-1, keepdims=True), 1e-12)
    ang = np.arccos(np.clip(np.sum(got * src, -1), -1, 1))
    px = ang / (2 * math.pi / width)
    w = np.cos(lat)
    ok = cnt > 0
    order = np.argsort(px[ok]); cw = np.cumsum(w[ok][order]) / w[ok].sum()
    return {"width": width, "face": face, "coverage": float(ok.mean()),
            "mean_px": float(np.sum(px[ok] * w[ok]) / w[ok].sum()),
            "p95_px": float(px[ok][order][np.searchsorted(cw, 0.95)]),
            "max_px": float(px[ok].max())}
