"""Split the original panorama into texture tiles and assign mesh triangles to them.

Each tile is a crop of the ORIGINAL pixels (no resampling) plus a ``gutter`` of
neighbouring pixels on every side (wrapping in longitude), so mipmapping and
bilinear filtering never read across a tile edge. Triangles whose UV footprint
does not fit one tile (only the narrow polar rings, where ERP is horizontally
oversampled by 1/cos(lat)) go to one fallback primitive textured with the whole
panorama, downscaled to the tile limit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.hifi.glb import Primitive
from app.hifi.mesh import SphereMesh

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
    inner = tile_px - 2 * gutter
    nx, ny = math.ceil(width / inner), math.ceil(height / inner)
    xs = np.linspace(0, width, nx + 1).round().astype(int)
    ys = np.linspace(0, height, ny + 1).round().astype(int)
    return [Tile(int(xs[i]), int(xs[i + 1]), int(ys[j]), int(ys[j + 1]), gutter) for j in range(ny) for i in range(nx)]


def textured_primitives(mesh: SphereMesh, keep: np.ndarray, source: np.ndarray, tile_px: int,
                        gutter: int = 8, name: str = "observed", sharpen: float = 0.0) -> tuple[list[Primitive], dict]:
    h, w = source.shape[:2]
    if sharpen > 0:
        source = _unsharp(source, sharpen)
    tris = mesh.triangles[keep].astype(np.int64)
    uv = mesh.uv
    px = uv[tris, 0] * w
    py = uv[tris, 1] * h
    # a triangle crossing the u=1 seam cannot exist (seam vertices are duplicated)
    cx, cy = px.mean(1), py.mean(1)
    tiles = make_tiles(w, h, tile_px, gutter)
    assigned = np.full(len(tris), -1, np.int64)
    prims: list[Primitive] = []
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
    info = {"tiles": len(tiles), "tile_px": tile_px, "gutter_px": gutter,
            "fallback_triangles": int(len(rest)), "fallback_fraction": float(len(rest) / max(1, len(tris)))}
    return prims, info


def _unsharp(src: np.ndarray, amount: float) -> np.ndarray:
    """Mild, halo-limited unsharp mask (off by default)."""
    import cv2

    blur = cv2.GaussianBlur(src, (0, 0), 1.0)
    sharp = cv2.addWeighted(src, 1 + amount, blur, -amount, 0)
    lo = cv2.erode(src, np.ones((3, 3), np.uint8))
    hi = cv2.dilate(src, np.ones((3, 3), np.uint8))
    return np.clip(sharp, lo, hi)
