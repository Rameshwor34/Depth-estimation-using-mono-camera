"""Phase E: clean, crisp geometry on the ERP range grid.

All operations change only the RANGE of a pixel (vertices move along their view
ray), so the texture stays registered by construction.
* remove_spikes: range outliers against a robust 3x3 neighbourhood (MAD rule)
* bilateral_normal_filter: feature-preserving denoising — each pixel takes a
  weighted vote of where its neighbours' tangent planes cut its own ray, weighted
  by normal similarity, so creases and depth edges survive
* regularise_planes: RANSAC floor / ceiling / vertical walls; pixels are pulled
  onto a plane only when that plane's own residual RMS is small and the pixel's
  normal agrees (no box prior on vaults and arches)
* drop_small_components: connected pieces of the cut grid below a size threshold
All thresholds are returned for logging.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from app.hifi.sphere import ErpCoverage, erp_grid, lonlat_to_dirs


def _dirs(shape, coverage: ErpCoverage) -> np.ndarray:
    lon, lat = erp_grid(shape[1], shape[0], coverage)
    return lonlat_to_dirs(lon, lat)


def grid_normals(points: np.ndarray) -> np.ndarray:
    """Normals of an organised H×W×3 point grid (longitude wraps)."""
    dx = np.roll(points, -1, 1) - np.roll(points, 1, 1)
    dy = np.zeros_like(points)
    dy[1:-1] = points[2:] - points[:-2]
    if len(points) > 1:
        dy[0] = points[1] - points[0]; dy[-1] = points[-1] - points[-2]
    n = np.cross(dx, dy)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    flip = np.sum(n * points, -1) > 0          # face the camera
    n[flip] *= -1
    return n


def remove_spikes(r: np.ndarray, k: float = 6.0) -> tuple[np.ndarray, dict]:
    valid = np.isfinite(r) & (r > 0)
    if not valid.any():
        return r.copy(), {"spike_k_mad": k, "spikes_replaced": 0, "mad_log": None}
    lr = np.log(np.where(valid, r, np.nan)).astype(np.float32)
    filled = np.where(np.isfinite(lr), lr, np.nanmedian(lr)).astype(np.float32)
    med = cv2.medianBlur(filled, 3) if filled.dtype == np.uint8 else _median3(filled)
    dev = np.abs(filled - med)
    mad = float(np.nanmedian(dev[np.isfinite(lr)])) + 1e-6
    spikes = np.isfinite(lr) & (dev > k * 1.4826 * mad) & (dev > 0.05)
    out = r.copy()
    out[spikes] = np.exp(med[spikes])
    return out, {"spike_k_mad": k, "spikes_replaced": int(spikes.sum()), "mad_log": mad}


def _median3(a: np.ndarray) -> np.ndarray:
    pad = np.pad(a, 1, mode="edge")
    pad[:, 0] = pad[:, -2]; pad[:, -1] = pad[:, 1]
    stack = np.stack([pad[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3)])
    return np.median(stack, axis=0)


def bilateral_normal_filter(r: np.ndarray, coverage: ErpCoverage, iterations: int = 2,
                            sigma_n: float = 0.15, sigma_r: float = 0.03) -> tuple[np.ndarray, dict]:
    d = _dirs(r.shape, coverage)
    out = r.astype(np.float64).copy()
    valid = np.isfinite(out)
    for _ in range(iterations):
        p = d * np.nan_to_num(out)[..., None]
        n = grid_normals(p)
        num = np.zeros_like(out); den = np.zeros_like(out)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            pn = np.roll(np.roll(p, dy, 0), dx, 1)
            nn = np.roll(np.roll(n, dy, 0), dx, 1)
            rn = np.roll(np.roll(out, dy, 0), dx, 1)
            vn = np.roll(np.roll(valid, dy, 0), dx, 1)
            # where the neighbour's tangent plane cuts this pixel's ray
            denom = np.sum(nn * d, -1)
            t = np.sum(nn * pn, -1) / np.where(np.abs(denom) > 0.15, denom, np.nan)
            w_n = np.exp(-((1 - np.clip(np.sum(nn * n, -1), -1, 1)) / sigma_n) ** 2)
            w_r = np.exp(-((np.log(np.maximum(rn, 1e-6)) - np.log(np.maximum(out, 1e-6))) / sigma_r) ** 2)
            w = np.where(vn & valid & np.isfinite(t) & (t > 0), w_n * w_r, 0.0)
            if dy != 0:     # rows do not wrap
                edge = 0 if dy == 1 else -1
                w[edge] = 0
            num += w * np.where(np.isfinite(t), t, 0.0); den += w
        upd = den > 0.5
        out = np.where(upd, (out + num) / (1 + den), out)
    out[~valid] = np.nan
    return out.astype(np.float32), {"bnf_iterations": iterations, "sigma_n": sigma_n, "sigma_r": sigma_r}


def _ransac_plane(P: np.ndarray, hint: np.ndarray, rng, band: float, iters: int = 400, min_dot: float = 0.95):
    best = None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if abs(n @ hint) < min_dot:
            continue
        inl = np.abs((P - s[0]) @ n) < band
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 50:
        return None
    Q = P[best]; c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
    n = vt[-1]
    return n, float(n @ c), best


def regularise_planes(r: np.ndarray, coverage: ErpCoverage, rms_max: float = 0.012, band_rel: float = 0.015,
                      normal_tol_deg: float = 12.0, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Planar regularisation gated by residuals; returns new ranges and per-plane stats."""
    rng = np.random.default_rng(seed)
    d = _dirs(r.shape, coverage)
    p = d * np.nan_to_num(r)[..., None]
    valid = np.isfinite(r)
    n = grid_normals(p)
    out = r.copy()
    stats = []
    cos_tol = math.cos(math.radians(normal_tol_deg))
    scale = float(np.nanmedian(r))
    band = band_rel * scale
    candidates = [("floor", np.array([0, 1.0, 0]), valid & (n[..., 1] > cos_tol) & (p[..., 1] < 0)),
                  ("ceiling", np.array([0, 1.0, 0]), valid & (n[..., 1] < -cos_tol) & (p[..., 1] > 0))]
    vert = valid & (np.abs(n[..., 1]) < 0.15)
    az = np.degrees(np.arctan2(n[..., 0], n[..., 2]))
    hist, edges = np.histogram(az[vert], bins=72, range=(-180, 180))
    for k in np.argsort(hist)[::-1][:4]:
        if hist[k] < 0.01 * vert.sum():
            break
        a0 = math.radians((edges[k] + edges[k + 1]) / 2)
        hint = np.array([math.sin(a0), 0.0, math.cos(a0)])
        sel = vert & (np.abs(az - math.degrees(a0)) < 10)
        candidates.append((f"wall_{k}", hint, sel))
    for name, hint, sel in candidates:
        idx = np.flatnonzero(sel)
        if len(idx) < 500:
            continue
        sample = idx[rng.choice(len(idx), min(len(idx), 40000), replace=False)]
        fit = _ransac_plane(p.reshape(-1, 3)[sample], hint, rng, band)
        if fit is None:
            continue
        pn, off, inl = fit
        P_sel = p.reshape(-1, 3)[idx]
        dist = P_sel @ pn - off
        near = np.abs(dist) < band
        rms = float(np.sqrt(np.mean(dist[near] ** 2))) if near.any() else float("inf")
        rec = {"plane": name, "normal": np.round(pn, 4).tolist(), "offset_m": round(off, 4),
               "support_px": int(near.sum()), "rms_m_before": rms, "applied": False}
        if rms <= rms_max * max(scale / 3.0, 1.0):
            # move only agreeing pixels onto the plane along their rays
            dd = d.reshape(-1, 3)[idx[near]]
            denom = dd @ pn
            t = off / np.where(np.abs(denom) > 0.2, denom, np.nan)
            ok = np.isfinite(t) & (t > 0) & (np.abs(t - r.reshape(-1)[idx[near]]) < band * 1.5)
            flat = out.reshape(-1)
            flat[idx[near][ok]] = t[ok]
            rec.update(applied=True, pixels_moved=int(ok.sum()), rms_m_after=0.0)
        stats.append(rec)
    return out, {"planes": stats, "rms_gate_m": rms_max, "band_rel": band_rel}


def drop_small_components(keep_vertex: np.ndarray, open_h: np.ndarray, open_v: np.ndarray,
                          min_fraction: float = 2e-4) -> tuple[np.ndarray, dict]:
    """Connected components on the grid with cut edges removed (2x lattice trick).

    keep_vertex: H×W bool; open_h[i, j] = edge (i,j)-(i,j+1) kept; open_v[i, j] = edge (i,j)-(i+1,j).
    """
    H, W = keep_vertex.shape
    lat = np.zeros((2 * H, 2 * W + 2), np.uint8)
    lat[0::2, 0:2 * W:2] = keep_vertex
    lat[0::2, 1:2 * W:2] = open_h & keep_vertex & np.roll(keep_vertex, -1, 1)
    lat[1:2 * H - 1:2, 0:2 * W:2] = (open_v & keep_vertex & np.roll(keep_vertex, -1, 0))[:-1]
    n, labels = cv2.connectedComponents(lat, connectivity=4)
    lab = labels[0::2, 0:2 * W:2]
    # longitude wrap: merge labels across the seam
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in np.flatnonzero(keep_vertex[:, -1] & keep_vertex[:, 0] & open_h[:, -1]):
        a, b = find(lab[i, -1]), find(lab[i, 0])
        if a != b:
            parent[a] = b
    roots = np.array([find(x) for x in range(n)])
    lab = roots[lab]
    sizes = np.bincount(lab[keep_vertex], minlength=n)
    min_size = max(50, int(min_fraction * keep_vertex.sum()))
    small = (sizes < min_size) & (sizes > 0)
    drop = keep_vertex & small[lab]
    return keep_vertex & ~drop, {"components": int((sizes > 0).sum()), "min_component_vertices": min_size,
                                 "components_dropped": int(small.sum()), "vertices_dropped": int(drop.sum())}


def mesh_components(n_vertices: int, tris: np.ndarray) -> np.ndarray:
    """Vertex component labels via min-label propagation with pointer jumping."""
    lab = np.arange(n_vertices)
    e = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    for _ in range(200):
        old = lab
        m = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        new = lab.copy()
        np.minimum.at(new, e[:, 0], m)
        np.minimum.at(new, e[:, 1], m)
        np.minimum.at(new, new.copy(), new)          # hook roots
        for _ in range(8):
            new = new[new]                           # pointer jumping
        lab = new
        if np.array_equal(lab, old):
            break
    return lab


def drop_small_mesh_components(n_vertices: int, tris: np.ndarray, keep: np.ndarray,
                               min_fraction: float = 5e-4) -> tuple[np.ndarray, dict]:
    t = tris[keep].astype(np.int64)
    if len(t) == 0:
        return keep, {"components": 0}
    lab = mesh_components(n_vertices, t)
    tri_lab = lab[t[:, 0]]
    sizes = np.bincount(tri_lab, minlength=n_vertices)
    min_size = max(30, int(min_fraction * len(t)))
    small = sizes[tri_lab] < min_size
    out = keep.copy()
    idx = np.flatnonzero(keep)
    out[idx[small]] = False
    return out, {"components": int((sizes > 0).sum()), "min_component_triangles": min_size,
                 "components_dropped": int(((sizes > 0) & (sizes < min_size)).sum()),
                 "triangles_dropped": int(small.sum())}


def smooth_silhouettes(positions: np.ndarray, uv: np.ndarray, tris: np.ndarray, keep: np.ndarray,
                       coverage: ErpCoverage, iterations: int = 2, step: float = 0.5
                       ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Tangential Laplacian smoothing of cut boundaries (removes stair steps).

    Vertices keep their range and move only around the capture centre, so the
    UV (= ERP coordinate of the direction) is recomputed exactly.
    """
    t = tris[keep].astype(np.int64)
    e = np.sort(np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    b = uniq[counts == 1]
    if len(b) == 0:
        return positions, uv, {"boundary_vertices": 0}
    bv = np.unique(b)
    safe = (uv[bv, 0] > 0.005) & (uv[bv, 0] < 0.995)       # leave the u-seam duplicates alone
    pos = positions.astype(np.float64).copy()
    r = np.linalg.norm(pos, axis=1)
    for _ in range(iterations):
        d = pos / np.maximum(np.linalg.norm(pos, axis=1, keepdims=True), 1e-12)
        acc = np.zeros_like(d); cnt = np.zeros(len(d))
        np.add.at(acc, b[:, 0], d[b[:, 1]]); np.add.at(acc, b[:, 1], d[b[:, 0]])
        np.add.at(cnt, b[:, 0], 1); np.add.at(cnt, b[:, 1], 1)
        v = bv[safe & (cnt[bv] == 2)]                         # simple boundary curve points only
        target = acc[v] / 2
        nd = d[v] + step * (target - d[v])
        nd /= np.linalg.norm(nd, axis=1, keepdims=True)
        pos[v] = nd * r[v, None]
    new_uv = uv.copy()
    d = pos[bv] / np.maximum(np.linalg.norm(pos[bv], axis=1, keepdims=True), 1e-12)
    lon = np.arctan2(d[:, 0], d[:, 2]); lat = np.arcsin(np.clip(d[:, 1], -1, 1))
    u = lon / (2 * math.pi) + 0.5
    v_img = (coverage.lat_top - lat) / (coverage.lat_top - coverage.lat_bottom)
    new_uv[bv[safe], 0] = u[safe]
    new_uv[bv[safe], 1] = v_img[safe]
    return pos.astype(np.float32), new_uv, {"boundary_vertices": int(len(bv)), "smoothing_iterations": iterations}


def decimate(positions: np.ndarray, uv: np.ndarray, tris: np.ndarray, target: int, coverage: ErpCoverage
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Quadric-error decimation (pyfqmr) with borders locked; UVs recomputed from directions."""
    try:
        import pyfqmr
    except ImportError:
        return positions, uv, tris, {"decimation": "skipped (pyfqmr not installed)"}
    if len(tris) <= target:
        return positions, uv, tris, {"decimation": "not needed"}
    simp = pyfqmr.Simplify()
    simp.setMesh(positions.astype(np.float64), tris.astype(np.int32))
    simp.simplify_mesh(target_count=int(target), aggressiveness=5, preserve_border=True, verbose=False)
    v, f, _ = simp.getMesh()
    d = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    lon = np.arctan2(d[:, 0], d[:, 2]); lat = np.arcsin(np.clip(d[:, 1], -1, 1))
    new_uv = np.stack((lon / (2 * math.pi) + 0.5,
                       (coverage.lat_top - lat) / (coverage.lat_top - coverage.lat_bottom)), 1).astype(np.float32)
    v, new_uv, f = fix_u_seam(v.astype(np.float32), new_uv, f.astype(np.int64))
    return v, new_uv, f.astype(np.uint32), {"decimation": "pyfqmr", "triangles_after": int(len(f))}


def fix_u_seam(v: np.ndarray, uv: np.ndarray, f: np.ndarray):
    """Triangles spanning the u=0/1 seam get duplicated vertices with u+1."""
    span = uv[f, 0].max(1) - uv[f, 0].min(1)
    bad = np.flatnonzero(span > 0.5)
    if len(bad) == 0:
        return v, uv, f
    low = uv[f[bad], 0] < 0.5
    need = np.unique(f[bad][low])
    new_ids = np.arange(len(v), len(v) + len(need))
    remap = dict(zip(need.tolist(), new_ids.tolist()))
    v = np.concatenate((v, v[need]))
    add = uv[need].copy(); add[:, 0] += 1.0
    uv = np.concatenate((uv, add))
    fb = f[bad]
    for c in range(3):
        col = fb[:, c]
        m = low[:, c]
        col[m] = [remap[x] for x in col[m].tolist()]
        fb[:, c] = col
    f = f.copy(); f[bad] = fb
    return v, uv, f
