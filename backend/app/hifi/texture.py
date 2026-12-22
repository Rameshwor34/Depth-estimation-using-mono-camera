"""Split the original panorama into texture tiles and assign mesh triangles to them.

Each tile is a crop of the ORIGINAL pixels (no resampling) plus a ``gutter`` of
neighbouring pixels on every side (wrapping in longitude), so mipmapping and
bilinear filtering never read across a tile edge.

Polar caps (|lat| > 90° − ``cap_deg``) are NOT textured through ERP coordinates: there
the ERP is stretched horizontally by 1/cos(lat), so the GPU's mip selection exceeds the
16× anisotropy limit and blurs (the down view lost ~5 dB to this). Each cap gets its own
gnomonic texture (a straight-down / straight-up view of the source, sampled at ≥ the
source's angular resolution) and UVs from that projection. Triangles that still do not
fit one tile go to a fallback primitive textured with the whole panorama, downscaled.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.hifi.glb import Primitive
from app.hifi.mesh import SphereMesh
from app.hifi.projection import look_view, render_view
from app.hifi.sphere import ErpCoverage, detect_coverage, lonlat_to_dirs

Image.MAX_IMAGE_PIXELS = None


@dataclass(frozen=True)
class Tile:
    x0: int
    x1: int
    y0: int
    y1: int
    gutter: int

    def crop(self, src: np.ndarray) -> np.ndarray:
        h, w = src.shape[:2]
        cols = np.arange(self.x0 - self.gutter, self.x1 + self.gutter) % w
        rows = np.clip(np.arange(self.y0 - self.gutter, self.y1 + self.gutter), 0, h - 1)
        return src[rows][:, cols]

    def to_tile_uv(self, uv: np.ndarray, w: int, h: int) -> np.ndarray:
        tw, th = self.x1 - self.x0 + 2 * self.gutter, self.y1 - self.y0 + 2 * self.gutter
        u = (uv[:, 0] * w - (self.x0 - self.gutter)) / tw
        v = (uv[:, 1] * h - (self.y0 - self.gutter)) / th
        return np.stack((u, v), 1).astype(np.float32)

    def fits(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """px/py: (M,3) source pixel-edge coords of triangle vertices."""
        g = self.gutter - 1
        return ((px.min(1) >= self.x0 - g) & (px.max(1) <= self.x1 + g)
                & (py.min(1) >= self.y0 - g) & (py.max(1) <= self.y1 + g))


def make_tiles(width: int, height: int, tile_px: int, gutter: int = 8) -> list[Tile]:
    if min(width, height) < 1 or gutter < 0 or tile_px <= 2 * gutter:
        raise ValueError("Positive image dimensions and a tile larger than its gutters are required")
    inner = tile_px - 2 * gutter
    nx, ny = math.ceil(width / inner), math.ceil(height / inner)
    xs = np.linspace(0, width, nx + 1).round().astype(int)
    ys = np.linspace(0, height, ny + 1).round().astype(int)
    return [Tile(int(xs[i]), int(xs[i + 1]), int(ys[j]), int(ys[j + 1]), gutter) for j in range(ny) for i in range(nx)]


def textured_primitives(mesh: SphereMesh, keep: np.ndarray, source: np.ndarray, tile_px: int,
                        gutter: int = 8, name: str = "observed", sharpen: float = 0.0,
                        coverage: ErpCoverage | None = None, cap_deg: float = 35.0) -> tuple[list[Primitive], dict]:
    h, w = source.shape[:2]
    if sharpen > 0:
        source = _unsharp(source, sharpen)
    # The background atlas can be downsampled from an 8K source. Keep
    # its angular extent and pitch, but sample in the atlas pixel grid.
    cov = (ErpCoverage(w, h, coverage.v_fov_deg, coverage.pitch_deg)
           if coverage is not None else detect_coverage(w, h))
    tris = mesh.triangles[keep].astype(np.int64)
    uv = mesh.uv
    prims: list[Primitive] = []
    cap_info: dict = {}
    if cap_deg > 0:
        lat_v = cov.lat_top - uv[:, 1].astype(np.float64) * (cov.lat_top - cov.lat_bottom)
        lat_t = lat_v[tris].mean(1)
        edge = math.radians(90.0 - cap_deg)
        in_cap = np.zeros(len(tris), bool)
        for top in (True, False):
            sel_t = lat_t > edge if top else lat_t < -edge
            reaches = cov.lat_top > edge if top else cov.lat_bottom < -edge
            if not reaches or not sel_t.any():
                continue
            prim, n = _cap_primitive(mesh, tris[sel_t], source, cov, top, cap_deg, tile_px, name)
            prims.append(prim)
            in_cap |= sel_t
            cap_info["cap_top" if top else "cap_bottom"] = n
        tris = tris[~in_cap]
    px = uv[tris, 0] * w
    py = uv[tris, 1] * h
    # a triangle crossing the u=1 seam cannot exist (seam vertices are duplicated)
    cx, cy = px.mean(1), py.mean(1)
    tiles = make_tiles(w, h, tile_px, gutter)
    assigned = np.full(len(tris), -1, np.int64)
    for ti, tile in enumerate(tiles):
        inside = (cx >= tile.x0) & (cx < tile.x1) & (cy >= tile.y0) & (cy < tile.y1) & (assigned < 0)
        ok = inside & tile.fits(px, py)
        assigned[ok] = ti
        sel = tris[ok]
        if len(sel) == 0:
            continue
        verts, inv = np.unique(sel.reshape(-1), return_inverse=True)
        prims.append(Primitive(mesh.positions[verts], tile.to_tile_uv(uv[verts], w, h),
                               inv.reshape(-1, 3).astype(np.uint32), Image.fromarray(tile.crop(source)),
                               f"{name}_tile_{ti}"))
    rest = tris[assigned < 0]
    if len(rest):
        scale = min(1.0, tile_px / w)
        full = Image.fromarray(source).resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        verts, inv = np.unique(rest.reshape(-1), return_inverse=True)
        prims.append(Primitive(mesh.positions[verts], uv[verts].astype(np.float32),
                               inv.reshape(-1, 3).astype(np.uint32), full, f"{name}_polar"))
    info = {"tiles": len(tiles), "tile_px": tile_px, "gutter_px": gutter, "cap_deg": cap_deg, **cap_info,
            "fallback_triangles": int(len(rest)), "fallback_fraction": float(len(rest) / max(1, len(tris)))}
    return prims, info


def _cap_primitive(mesh: SphereMesh, tris: np.ndarray, source: np.ndarray, cov: ErpCoverage, top: bool,
                   cap_deg: float, tile_px: int, name: str) -> tuple[Primitive, dict]:
    """Gnomonic texture for one polar cap; UVs are the projection of each vertex direction."""
    verts, inv = np.unique(tris.reshape(-1), return_inverse=True)
    uv = mesh.uv[verts].astype(np.float64)
    lon = (uv[:, 0] - 0.5) * 2 * math.pi
    lat = cov.lat_top - uv[:, 1] * (cov.lat_top - cov.lat_bottom)
    dirs = lonlat_to_dirs(lon, lat)
    fov = 2 * cap_deg + 4.0                      # small margin so edge triangles stay inside
    # source angular resolution, so the cap texture never undersamples it (capped at tile_px)
    src_px_per_rad = source.shape[1] / (2 * math.pi)
    size = int(min(tile_px, max(256, math.ceil(2 * math.tan(math.radians(fov / 2)) * src_px_per_rad))))
    view = look_view(0.0, 90.0 if top else -90.0, fov, size)
    img, _ = render_view(source, cov, view)
    px, py, _front = view.project(dirs)
    cuv = np.stack(((px + 0.5) / size, (py + 0.5) / size), 1).astype(np.float32)
    prim = Primitive(mesh.positions[verts], cuv, inv.reshape(-1, 3).astype(np.uint32), Image.fromarray(img),
                     f"{name}_cap_{'top' if top else 'bottom'}")
    return prim, {"triangles": int(len(tris)), "texture_px": size, "fov_deg": fov}


def _unsharp(src: np.ndarray, amount: float) -> np.ndarray:
    """Mild, halo-limited unsharp mask (off by default)."""
    import cv2

    blur = cv2.GaussianBlur(src, (0, 0), 1.0)
    sharp = cv2.addWeighted(src, 1 + amount, blur, -amount, 0)
    lo = cv2.erode(src, np.ones((3, 3), np.uint8))
    hi = cv2.dilate(src, np.ones((3, 3), np.uint8))
    return np.clip(sharp, lo, hi)
