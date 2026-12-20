"""Sphere-grid surface mesh driven by an ERP range map.

Vertices sit on latitude rings whose vertex count follows cos(latitude), so the
poles do not collapse into slivers. UVs are the vertex's ERP coordinate in the
*original* panorama, so texture sharpness no longer depends on mesh density (H1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.hifi.sphere import ErpCoverage, lonlat_to_dirs


@dataclass
class SphereMesh:
    positions: np.ndarray            # (N, 3) float32, metres
    uv: np.ndarray                   # (N, 2) float32 ERP coords in [0, 1] (v down)
    triangles: np.ndarray            # (M, 3) uint32
    ring_of_vertex: np.ndarray       # (N,) int32
    stats: dict = field(default_factory=dict)


def _ring_counts(rows: int, width: int, lats: np.ndarray, min_count: int = 6) -> np.ndarray:
    return np.maximum(min_count, np.round(width * np.cos(lats))).astype(np.int64)


def _zip_rings(a0: int, ua: np.ndarray, b0: int, ub: np.ndarray) -> np.ndarray:
    """Triangulate the band between two rings given vertex u (both include u=0 and u=1)."""
    na, nb = len(ua) - 1, len(ub) - 1
    events_u = np.concatenate((ua[1:], ub[1:]))
    is_a = np.concatenate((np.ones(na, bool), np.zeros(nb, bool)))
    order = np.lexsort((~is_a, events_u))  # ties: advance A first
    is_a = is_a[order]
    ia = np.concatenate(([0], np.cumsum(is_a)[:-1]))
    ib = np.concatenate(([0], np.cumsum(~is_a)[:-1]))
    tri = np.empty((na + nb, 3), np.int64)
    tri[is_a] = np.stack((a0 + ia[is_a], a0 + ia[is_a] + 1, b0 + ib[is_a]), 1)
    tri[~is_a] = np.stack((a0 + ia[~is_a], b0 + ib[~is_a] + 1, b0 + ib[~is_a]), 1)
    return tri


def _pad_longitude(grid: np.ndarray) -> np.ndarray:
    """Prepare once per map. Rebuilding this array per ring copies gigabytes."""
    return np.pad(grid.astype(np.float32, copy=False), ((0, 0), (2, 2)), mode="wrap")


def _sample_wrapped(padded: np.ndarray, x: np.ndarray, y: np.ndarray, interp=cv2.INTER_LINEAR) -> np.ndarray:
    pad = 2
    width = padded.shape[1] - 2 * pad
    return cv2.remap(padded, (np.mod(x + 0.5, width) - 0.5 + pad).astype(np.float32).reshape(1, -1),
                     np.clip(y, 0, padded.shape[0] - 1).astype(np.float32).reshape(1, -1), interp,
                     borderMode=cv2.BORDER_REPLICATE).reshape(-1)


def build_sphere_mesh(range_map: np.ndarray, coverage: ErpCoverage, rows: int | None = None,
                      ring_width: int | None = None) -> SphereMesh:
    """Mesh an ERP range map (H×W metres, NaN = unknown) covering ``coverage``.

    ``rows`` rings span the covered latitudes; the equator ring has ``ring_width``
    segments. Vertices with unknown range are kept out of all triangles.
    """
    H, W = range_map.shape
    rows = H if rows is None else rows
    ring_width = W if ring_width is None else ring_width
    if min(H, W, rows, ring_width) < 1:
        raise ValueError('Mesh grid dimensions must be positive')
    lat_top, lat_bot = coverage.lat_top, coverage.lat_bottom
    lats = lat_top - (np.arange(rows) + 0.5) / rows * (lat_top - lat_bot)
    counts = _ring_counts(rows, ring_width, lats)
    # range-map sampling coordinates use the map's own grid over the same coverage
    valid_map = np.isfinite(range_map) & (range_map > 0)
    log_r = np.log(np.where(valid_map, np.maximum(range_map, 1e-3), 1.0)).astype(np.float32)
    if not valid_map.all() and valid_map.any():
        # extend valid values into holes so interpolation at hole borders never mixes in a fake value
        log_r = cv2.inpaint(log_r, (~valid_map).astype(np.uint8), 3, cv2.INPAINT_NS)
    padded_range = _pad_longitude(log_r)
    padded_valid = _pad_longitude(valid_map) if not valid_map.all() else None
    pos_l, uv_l, ring_l, tris = [], [], [], []
    offset = 0
    ring_starts, ring_us = [], []
    for i, (lat, n) in enumerate(zip(lats, counts)):
        u = np.arange(n + 1) / n                       # duplicate seam vertex at u=1
        lon = (u - 0.5) * 2 * math.pi
        x = u * W - 0.5
        y = np.full_like(x, (lat_top - lat) / (lat_top - lat_bot) * H - 0.5)
        r = np.exp(_sample_wrapped(padded_range, x, y))
        if padded_valid is not None:
            ok = _sample_wrapped(padded_valid, x, y, cv2.INTER_NEAREST) > 0.5
            r = np.where(ok, r, np.nan)
        dirs = lonlat_to_dirs(lon, np.full_like(lon, lat))
        pos_l.append((dirs * r[:, None]).astype(np.float32))
        v_img = (coverage.lat_top - lat) / (coverage.lat_top - coverage.lat_bottom)
        uv_l.append(np.stack((u, np.full_like(u, v_img)), 1).astype(np.float32))
        ring_l.append(np.full(n + 1, i, np.int32))
        ring_starts.append(offset)
        ring_us.append(u)
        offset += n + 1
    for i in range(rows - 1):
        tris.append(_zip_rings(ring_starts[i], ring_us[i], ring_starts[i + 1], ring_us[i + 1]))
    positions = np.concatenate(pos_l)
    uv = np.concatenate(uv_l)
    ring = np.concatenate(ring_l)
    # pole caps when the panorama reaches the pole
    for at_top in (True, False):
        reaches = coverage.lat_top >= math.pi / 2 - 1e-9 if at_top else coverage.lat_bottom <= -math.pi / 2 + 1e-9
        if not reaches:
            continue
        ri = 0 if at_top else rows - 1
        start, n = ring_starts[ri], counts[ri]
        ring_pos = positions[start:start + n]
        rr = np.linalg.norm(ring_pos, axis=1)
        r_pole = float(np.nanmedian(rr)) if np.isfinite(rr).any() else np.nan
        pole = np.array([[0, r_pole if at_top else -r_pole, 0]], np.float32)
        pi = len(positions)
        positions = np.concatenate((positions, pole))
        uv = np.concatenate((uv, np.array([[0.5, 0.0 if at_top else 1.0]], np.float32)))
        ring = np.concatenate((ring, [ri]))
        k = np.arange(n)
        fan = np.stack((np.full(n, pi), start + k + 1, start + k), 1) if at_top else \
            np.stack((np.full(n, pi), start + k, start + k + 1), 1)
        tris.append(fan)
    triangles = np.concatenate(tris) if tris else np.empty((0, 3), dtype=np.int64)
    good = np.isfinite(positions).all(1)
    triangles = triangles[good[triangles].all(1)]
    mesh = SphereMesh(positions, uv, triangles.astype(np.uint32), ring)
    mesh.stats = {"rings": int(rows), "equator_segments": int(ring_width),
                  "vertices": int(len(positions)), "triangles": int(len(triangles))}
    return mesh


def cut_discontinuities(mesh: SphereMesh, tau: float = 0.06, grazing_deg: float = 78.0
                        ) -> tuple[np.ndarray, dict]:
    """Keep-mask for triangles: cut only with a range jump AND a grazing view angle.

    ``tau`` is the max |ln r_a - ln r_b| over the triangle's edges. A slanted
    floor has a large range change across a triangle but its normal is not
    perpendicular to the view ray, so it survives.
    """
    p = mesh.positions.astype(np.float64)
    t = mesh.triangles.astype(np.int64)
    r = np.linalg.norm(p, axis=1)
    lr = np.log(np.maximum(r, 1e-6))
    jump = np.max(np.abs(np.stack((lr[t[:, 0]] - lr[t[:, 1]], lr[t[:, 1]] - lr[t[:, 2]],
                                    lr[t[:, 2]] - lr[t[:, 0]]), 1)), 1)
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    centroid = (a + b + c) / 3
    view = centroid / np.maximum(np.linalg.norm(centroid, axis=1, keepdims=True), 1e-12)
    cos_angle = np.abs(np.sum(n * view, axis=1))
    grazing = cos_angle < math.cos(math.radians(grazing_deg))
    cut = (jump > tau) & grazing
    return ~cut, {"tau": tau, "grazing_deg": grazing_deg, "cut_triangles": int(cut.sum()),
                  "jump_only": int(((jump > tau) & ~grazing).sum()), "grazing_only": int((grazing & ~(jump > tau)).sum())}
