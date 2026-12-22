"""Phase D: globally consistent, locally detailed spherical depth.

1. Local: tangent views (overlapping, FOV ~105°) through a perspective depth model.
2. Every prediction becomes RADIAL range r = z·sqrt(1+x²+y²); work in disparity q = 1/r.
3. Joint per-view affine corrections (a_i, b_i) solved together by IRLS/Huber over
   all pairwise overlaps, a weak pull to a global prior q_g and a ridge to (1, 0).
4. Gradient-domain merge on the ERP grid (cos-latitude metric, longitude wrap,
   pole-safe weights) solved with conjugate gradients.
5. Optional edge-aware refinement guided by the RGB (only near depth edges).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from app.hifi.projection import View, look_view, render_view, sample_projected
from app.hifi.sphere import ErpCoverage, erp_grid, lonlat_to_dirs, planar_to_radial

DepthFn = Callable[[np.ndarray], np.ndarray]   # RGB uint8 HxWx3 -> planar z (HxW, metres)


def tangent_layout(count: int = 18, fov_deg: float = 105.0) -> list[tuple[float, float]]:
    """(lon, lat) centres: 8 on the horizon, 4 at ±50° (offset 45°), zenith and nadir."""
    if count == 18:
        centres = [(lon, 0.0) for lon in range(0, 360, 45)]
        centres += [(lon, 50.0) for lon in range(22, 360, 90)] + [(lon, -50.0) for lon in range(22, 360, 90)]
        centres += [(0.0, 90.0), (0.0, -90.0)]
        return [((lon + 180) % 360 - 180, lat) for lon, lat in centres]
    if count == 14:
        centres = [(lon, 0.0) for lon in range(0, 360, 60)]
        centres += [(lon, 55.0) for lon in range(30, 360, 120)] + [(lon, -55.0) for lon in range(30, 360, 120)]
        centres += [(0.0, 90.0), (0.0, -90.0)]
        return [((lon + 180) % 360 - 180, lat) for lon, lat in centres]
    raise ValueError("count must be 14 or 18")


@dataclass
class ViewPrediction:
    view: View
    q_erp: np.ndarray          # disparity resampled to the ERP grid (NaN outside)
    w_erp: np.ndarray          # confidence weights on the ERP grid
    observed: np.ndarray       # view pixels that see the panorama
    uv_erp: np.ndarray | None = None   # (2, H, W) normalised view-plane coords in [0, 1]


@dataclass
class FusionResult:
    range_erp: np.ndarray      # fused radial range on the ERP grid, metres (NaN = unobserved)
    q_erp: np.ndarray
    confidence: np.ndarray
    affine: list[tuple[float, float]]
    diagnostics: dict = field(default_factory=dict)


def _view_weights(size: int, fov_deg: float, depth: np.ndarray) -> np.ndarray:
    """Down-weight view borders and depth edges."""
    t = math.tan(math.radians(fov_deg) / 2)
    a = (2 * (np.arange(size) + 0.5) / size - 1) * t
    x, y = np.meshgrid(a, a)
    cos_off = 1 / np.sqrt(1 + x * x + y * y)                 # cosine of angle from the axis
    border = np.clip((cos_off - math.cos(math.radians(fov_deg / 2))) /
                     (1 - math.cos(math.radians(fov_deg / 2))), 0, 1) ** 1.5
    lq = np.log(np.maximum(depth, 1e-3)).astype(np.float32)
    gx = cv2.Sobel(lq, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(lq, cv2.CV_32F, 0, 1, ksize=3) / 8
    edge = np.exp(-(np.hypot(gx, gy) / 0.02) ** 2)
    return (border * edge).astype(np.float32)


def coverage_layout(coverage: ErpCoverage, count: int, fov_deg: float) -> list[tuple[float, float]]:
    """Tangent-view centres that stay inside the captured latitudes of a partial panorama."""
    if coverage.is_full:
        return tangent_layout(count, fov_deg)
    top = math.degrees(coverage.lat_top); bot = math.degrees(coverage.lat_bottom)
    centres = [(lon, (top + bot) / 2) for lon in range(0, 360, 45)]
    for lat in (top - fov_deg / 2 + 12, bot + fov_deg / 2 - 12):
        if abs(lat - (top + bot) / 2) > 8:
            centres += [(lon, lat) for lon in range(22, 360, 60)]
    return [((lon + 180) % 360 - 180, float(np.clip(lat, -89, 89))) for lon, lat in centres]


def predict_views(rgb: np.ndarray, coverage: ErpCoverage, depth_fn: DepthFn, centres, fov_deg: float,
                  size: int, erp_w: int, erp_h: int, rotation: np.ndarray | None = None,
                  progress: Callable[[str], None] | None = None) -> list[ViewPrediction]:
    preds = []
    # Every tangent view targets the same panorama. Keep one ray grid for
    # this request and share each projection across depth, weights and UVs.
    directions = lonlat_to_dirs(*erp_grid(erp_w, erp_h, coverage))
    for k, (lon, lat) in enumerate(centres):
        view = look_view(lon, lat, fov_deg, size)
        if rotation is not None:   # views level in the world frame, expressed in camera frame
            Rt = rotation.T
            view = View(tuple(Rt @ np.array(view.forward)), tuple(Rt @ np.array(view.right)),
                        tuple(Rt @ np.array(view.up)), view.fov_deg, view.size)
        img, observed = render_view(rgb, coverage, view, cv2.INTER_AREA if size < rgb.shape[1] / 4 else cv2.INTER_LINEAR)
        if observed.mean() < 0.6:     # mostly outside the captured latitudes: the model would hallucinate
            continue
        if not observed.all():        # fill the small unobserved band so the model sees no hard black edge
            img = cv2.inpaint(img, (~observed).astype(np.uint8), 7, cv2.INPAINT_TELEA)
        z = np.asarray(depth_fn(img), np.float64)
        r = planar_to_radial(z, fov_deg)
        q = (1.0 / np.maximum(r, 1e-3)).astype(np.float32)
        w = _view_weights(size, fov_deg, z) * observed
        px, py, front = view.project(directions)
        q_erp, seen = sample_projected(q, view, px, py, front)
        w_erp, _ = sample_projected(w, view, px, py, front)
        w_erp = np.where(seen & np.isfinite(q_erp), np.nan_to_num(w_erp), 0).astype(np.float32)
        uv = np.stack(((px + 0.5) / size, (py + 0.5) / size)).astype(np.float32)
        preds.append(ViewPrediction(view, q_erp, w_erp, observed, np.clip(uv, 0, 1)))
        if progress:
            progress(f"depth view {k + 1}/{len(centres)}")
    return preds


def _huber_w(res: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(res)
    return np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-12))


def _node_weights(uv: np.ndarray, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear weights of (u, v) in [0,1]² over a grid×grid lattice: (M,4) node ids and weights."""
    if grid == 1:
        return np.zeros((uv.shape[1], 1), np.int64), np.ones((uv.shape[1], 1))
    x = uv[0] * (grid - 1); y = uv[1] * (grid - 1)
    x0 = np.clip(np.floor(x), 0, grid - 2).astype(np.int64); y0 = np.clip(np.floor(y), 0, grid - 2).astype(np.int64)
    fx = x - x0; fy = y - y0
    ids = np.stack((y0 * grid + x0, y0 * grid + x0 + 1, (y0 + 1) * grid + x0, (y0 + 1) * grid + x0 + 1), 1)
    w = np.stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), 1)
    return ids, w


class _Normal:
    """Accumulates weighted least-squares normal equations with bincount (fast, dense N)."""

    def __init__(self, n: int):
        self.n = n
        self.A = np.zeros(n * n)
        self.b = np.zeros(n)

    def add(self, terms: list[tuple[np.ndarray, np.ndarray]], weight: np.ndarray, target) -> None:
        n = self.n
        for ia, ca in terms:
            wa = weight * ca
            self.b += np.bincount(ia, weights=wa * target, minlength=n)
            for ib, cb in terms:
                self.A += np.bincount(ia * n + ib, weights=wa * cb, minlength=n * n)

    def matrix(self) -> np.ndarray:
        return self.A.reshape(self.n, self.n)


def solve_affine(preds: list[ViewPrediction], q_global: np.ndarray | None, alpha: float = 0.3,
                 lam: float = 1e-6, iters: int = 8, stride: int = 2, max_pairs: int = 300_000,
                 grid: int = 1, smooth: float = 0.05, seed: int = 0) -> tuple[list, dict]:
    """Joint IRLS for per-view disparity corrections a_i(u,v)·q_i + b_i(u,v).

    ``grid=1`` is one affine pair per view; ``grid=g`` uses a g×g bilinear lattice of
    (a, b) per view with a smoothness penalty between neighbouring nodes, which absorbs
    low-frequency (non-affine) errors of the perspective model. Returns per-view
    corrections as (a_nodes, b_nodes) arrays of shape (g, g).
    """
    n = len(preds)
    G = grid * grid
    N = 2 * n * G                                   # unknowns: a nodes then b nodes per view
    ia_ = lambda v, k: v * G + k                    # noqa: E731
    ib_ = lambda v, k: n * G + v * G + k            # noqa: E731
    Q = np.stack([p.q_erp[::stride, ::stride] for p in preds]).reshape(n, -1)
    Wt = np.stack([p.w_erp[::stride, ::stride] for p in preds]).reshape(n, -1)
    UV = [p.uv_erp[:, ::stride, ::stride].reshape(2, -1) if p.uv_erp is not None else np.full((2, Q.shape[1]), 0.5)
          for p in preds]
    valid = np.isfinite(Q) & (Wt > 1e-3)
    Q = np.nan_to_num(Q)
    rng = np.random.default_rng(seed)
    I_l, J_l, P_l = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            both = np.flatnonzero(valid[i] & valid[j])
            if len(both) >= 50:
                I_l.append(np.full(len(both), i)); J_l.append(np.full(len(both), j)); P_l.append(both)
    if not P_l:
        return [(np.ones((grid, grid)), np.zeros((grid, grid)))] * n, {"pairs": 0}
    I = np.concatenate(I_l); J = np.concatenate(J_l); P = np.concatenate(P_l)
    if len(P) > max_pairs:
        keep = rng.choice(len(P), max_pairs, replace=False)
        I, J, P = I[keep], J[keep], P[keep]

    def nodes(view_idx: np.ndarray, pix: np.ndarray):
        ids = np.zeros((len(pix), 1 if grid == 1 else 4), np.int64); w = np.zeros_like(ids, dtype=np.float64)
        for v in np.unique(view_idx):
            sel = view_idx == v
            k, wk = _node_weights(UV[v][:, pix[sel]], grid)
            ids[sel] = k; w[sel] = wk
        return ids, w

    ki, wi = nodes(I, P); kj, wj = nodes(J, P)
    qi, qj = Q[I, P], Q[J, P]
    wpair = np.sqrt(Wt[I, P] * Wt[J, P])
    has_g = q_global is not None
    if has_g:
        Gm = q_global[::stride, ::stride].reshape(-1)
        gi, gp = np.nonzero(valid & np.isfinite(Gm)[None, :])
        if len(gp) > max_pairs:
            keep = rng.choice(len(gp), max_pairs, replace=False)
            gi, gp = gi[keep], gp[keep]
        kg, wg_n = nodes(gi, gp)
        qg_v, qg_t, wg = Q[gi, gp], Gm[gp], Wt[gi, gp]
    scale = float(np.median(Q[valid]))
    x = np.concatenate((np.ones(n * G), np.zeros(n * G)))

    def evaluate(view_idx, k, w, q):
        a = (x[ia_(view_idx[:, None], k)] * w).sum(1)
        b = (x[ib_(view_idx[:, None], k)] * w).sum(1)
        return a * q + b

    hist = []
    for _ in range(iters):
        r_pair = evaluate(I, ki, wi, qi) - evaluate(J, kj, wj, qj)
        delta = 1.345 * 1.4826 * max(np.median(np.abs(r_pair)), 1e-4 * scale)
        w1 = wpair * _huber_w(r_pair, delta)
        ne = _Normal(N)
        terms = []
        for c in range(ki.shape[1]):
            terms += [(ia_(I, ki[:, c]), wi[:, c] * qi), (ib_(I, ki[:, c]), wi[:, c])]
        for c in range(kj.shape[1]):
            terms += [(ia_(J, kj[:, c]), -wj[:, c] * qj), (ib_(J, kj[:, c]), -wj[:, c])]
        ne.add(terms, w1, 0.0)
        total_w = float(w1.sum())
        if has_g:
            r_g = evaluate(gi, kg, wg_n, qg_v) - qg_t
            w2 = alpha * wg * _huber_w(r_g, delta)
            gterms = []
            for c in range(kg.shape[1]):
                gterms += [(ia_(gi, kg[:, c]), wg_n[:, c] * qg_v), (ib_(gi, kg[:, c]), wg_n[:, c])]
            ne.add(gterms, w2, qg_t)
            total_w += float(w2.sum())
        A = ne.matrix(); rhs = ne.b
        reg = lam * total_w / (n * G)
        idx_a = np.arange(n * G); idx_b = n * G + idx_a
        A[idx_a, idx_a] += reg; rhs[idx_a] += reg
        A[idx_b, idx_b] += reg / max(scale, 1e-6) ** 2
        if grid > 1:   # smoothness between lattice neighbours of the same view
            s_w = smooth * total_w / (n * G)
            for v in range(n):
                for r in range(grid):
                    for c in range(grid):
                        k = r * grid + c
                        for k2 in ([k + 1] if c + 1 < grid else []) + ([k + grid] if r + 1 < grid else []):
                            for base, sw in ((0, s_w * scale ** 2), (n * G, s_w)):
                                p1, p2 = base + v * G + k, base + v * G + k2
                                A[p1, p1] += sw; A[p2, p2] += sw; A[p1, p2] -= sw; A[p2, p1] -= sw
        if not has_g:   # gauge: mean scale 1
            A[np.ix_(idx_a, idx_a)] += total_w / (n * G) ** 2; rhs[idx_a] += total_w / (n * G)
        x = np.linalg.solve(A, rhs)
        hist.append(float(np.average(np.abs(r_pair), weights=wpair) / scale))
    a_nodes = x[:n * G].reshape(n, grid, grid); b_nodes = x[n * G:].reshape(n, grid, grid)
    bad = (a_nodes <= 0).any(axis=(1, 2))
    a_nodes[bad], b_nodes[bad] = 1.0, 0.0
    return list(zip(a_nodes, b_nodes)), {"pairs": int(len(P)), "grid": grid, "rejected_views": int(bad.sum()),
                                         "relative_pair_residual_by_iter": hist}


def apply_correction(p: ViewPrediction, corr) -> np.ndarray:
    """Corrected disparity of one view on the ERP grid."""
    a_n, b_n = (np.asarray(c, dtype=np.float64) for c in corr)
    a_n = np.atleast_2d(a_n); b_n = np.atleast_2d(b_n)
    g = a_n.shape[0]
    if g == 1:
        return float(a_n[0, 0]) * p.q_erp.astype(np.float64) + float(b_n[0, 0])
    uv = p.uv_erp.reshape(2, -1)
    k, w = _node_weights(uv, g)
    a = (a_n.reshape(-1)[k] * w).sum(1).reshape(p.q_erp.shape)
    b = (b_n.reshape(-1)[k] * w).sum(1).reshape(p.q_erp.shape)
    return a * p.q_erp.astype(np.float64) + b


def poisson_merge(gx: np.ndarray, gy: np.ndarray, data: np.ndarray, data_w: np.ndarray,
                  coverage: ErpCoverage, mu: float = 0.02, iters: int = 400, tol: float = 1e-6
                  ) -> tuple[np.ndarray, dict]:
    """Solve min Σ w_x(D_x q - gx)² + w_y(D_y q - gy)² + μ·w_d(q - data)² on the ERP grid.

    D_x is the forward difference in longitude with wrap-around, D_y in latitude.
    With pixel-unit differences, the spherical metric gives w_x = 1/cos(lat) and
    w_y = cos(lat) (cos clamped near the poles), w_d = cos(lat)·data_w.
    """
    H, W = data.shape
    _, lat = erp_grid(W, H, coverage)
    c = np.maximum(np.cos(lat), 0.05)
    wx = (1.0 / c).astype(np.float64)
    wy = np.zeros_like(wx); wy[:-1] = 0.5 * (c[:-1] + c[1:])     # no edge past the last row
    # Missing gradient samples carry no evidence of a flat edge.
    good_x, good_y = np.isfinite(gx), np.isfinite(gy)
    wx *= good_x; wy *= good_y
    anchored = np.isfinite(data) & np.isfinite(data_w) & (data_w > 0)
    wd = (mu * c * np.where(anchored, data_w, 0.0)).astype(np.float64)
    gx = np.where(good_x, gx, 0.0); gy = np.where(good_y, gy, 0.0)
    d0 = np.where(anchored, data, 0.0).astype(np.float64)

    def Dx(q): return np.roll(q, -1, axis=1) - q
    def DxT(v): return np.roll(v, 1, axis=1) - v
    def Dy(q):
        out = np.zeros_like(q); out[:-1] = q[1:] - q[:-1]; return out
    def DyT(v):
        out = np.zeros_like(v); out[1:] += v[:-1]; out[:-1] -= v[:-1]; return out

    def apply(q): return DxT(wx * Dx(q)) + DyT(wy * Dy(q)) + wd * q
    b = DxT(wx * gx) + DyT(wy * gy) + wd * d0
    x = d0
    del gx, gy, good_x, good_y, anchored, lat, c, _
    r = b - apply(x)
    diag = wx + np.roll(wx, 1, axis=1) + wy + np.vstack((np.zeros((1, W)), wy[:-1])) + wd
    M = 1.0 / np.maximum(diag, 1e-12)
    z = M * r; p = z.copy(); rz = float((r * z).sum()); b_norm = float(np.linalg.norm(b)) or 1.0
    del diag, b
    it = 0
    for it in range(1, iters + 1):
        Ap = apply(p)
        alpha = rz / max(float((p * Ap).sum()), 1e-30)
        x += alpha * p; r -= alpha * Ap
        if np.linalg.norm(r) / b_norm < tol:
            break
        z = M * r; rz_new = float((r * z).sum()); p = z + (rz_new / rz) * p; rz = rz_new
    return x, {"cg_iterations": it, "relative_residual": float(np.linalg.norm(r) / b_norm)}


def merge_views(preds: list[ViewPrediction], affine, coverage: ErpCoverage, q_global: np.ndarray | None,
                mu: float = 0.02) -> tuple[np.ndarray, np.ndarray, dict]:
    H, W = preds[0].q_erp.shape
    num_q = np.zeros((H, W)); den = np.zeros((H, W))
    num_gx = np.zeros((H, W)); den_gx = np.zeros((H, W))
    num_gy = np.zeros((H, W)); den_gy = np.zeros((H, W))
    for p, corr in zip(preds, affine):
        q = apply_correction(p, corr)
        w = p.w_erp.astype(np.float64)
        ok = np.isfinite(q) & np.isfinite(w) & (w > 0)
        num_q[ok] += w[ok] * q[ok]; den[ok] += w[ok]
        gx = np.roll(q, -1, 1) - q; wgx = np.minimum(w, np.roll(w, -1, 1))
        okx = np.isfinite(gx) & np.isfinite(wgx) & (wgx > 0)
        num_gx[okx] += wgx[okx] * gx[okx]; den_gx[okx] += wgx[okx]
        gy = np.full_like(q, np.nan); gy[:-1] = q[1:] - q[:-1]
        wgy = np.zeros_like(w); wgy[:-1] = np.minimum(w[:-1], w[1:])
        oky = np.isfinite(gy) & np.isfinite(wgy) & (wgy > 0)
        num_gy[oky] += wgy[oky] * gy[oky]; den_gy[oky] += wgy[oky]
    # Release the final view and reuse accumulator storage before the solver.
    del q, w, ok, gx, gy, wgx, wgy, okx, oky
    for numerator, weight in ((num_q, den), (num_gx, den_gx), (num_gy, den_gy)):
        np.divide(numerator, np.maximum(weight, 1e-12), out=numerator)
        numerator[weight <= 0] = np.nan
    blend, gx, gy = num_q, num_gx, num_gy
    del den_gx, den_gy, numerator, weight
    seen = np.isfinite(blend)
    data = blend
    data_w = np.clip(den, 0, 1)
    if q_global is not None:  # fill holes in the blend with the global prior (weakly)
        hole = ~np.isfinite(data) & np.isfinite(q_global)
        data[hole] = q_global[hole]; data_w = np.where(hole, 0.05, data_w)
    q, info = poisson_merge(gx, gy, data, data_w, coverage, mu=mu)
    if q_global is not None:
        seen |= np.isfinite(q_global)
    q = np.where(seen, q, np.nan)
    return q, den, info


def guided_refine(q: np.ndarray, guide_rgb: np.ndarray, radius: int = 4, eps: float = 1e-3,
                  edge_thresh: float = 0.03) -> np.ndarray:
    """Guided filter on log-disparity, applied only near depth edges so painted
    texture (frescoes, tiles) is not copied into flat surfaces."""
    g = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lq = np.log(np.maximum(np.nan_to_num(q, nan=np.nanmedian(q)), 1e-6)).astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)
    mg, mq = mean(g), mean(lq)
    a = (mean(g * lq) - mg * mq) / (mean(g * g) - mg * mg + eps)
    b = mq - a * mg
    filtered = mean(a) * g + mean(b)
    gx = np.abs(np.roll(lq, -1, 1) - lq); gy = np.abs(np.diff(lq, axis=0, append=lq[-1:]))
    near_edge = cv2.dilate(((gx > edge_thresh) | (gy > edge_thresh)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out = np.where(near_edge, filtered, lq)
    return np.where(np.isfinite(q), np.exp(out), np.nan)


def fuse(rgb: np.ndarray, coverage: ErpCoverage, depth_fn: DepthFn, erp_w: int, *, views: int = 18,
         fov_deg: float = 105.0, view_size: int = 518, rotation: np.ndarray | None = None,
         global_fn: Callable[[], np.ndarray] | None = None, refine: bool = True, grid: int = 3,
         progress: Callable[[str], None] | None = None) -> FusionResult:
    erp_h = max(2, int(round(erp_w * (coverage.lat_top - coverage.lat_bottom) / (2 * math.pi))))
    # Load the global model before retaining a full ERP grid per view.
    q_global = global_fn() if global_fn else None
    preds = predict_views(rgb, coverage, depth_fn, coverage_layout(coverage, views, fov_deg), fov_deg, view_size,
                          erp_w, erp_h, rotation, progress)
    if q_global is not None and q_global.shape != (erp_h, erp_w):
        q_global = cv2.resize(q_global.astype(np.float32), (erp_w, erp_h), interpolation=cv2.INTER_LINEAR)
    affine, ainfo = solve_affine(preds, q_global, grid=grid)
    q, conf, minfo = merge_views(preds, affine, coverage, q_global)
    if refine:
        guide = cv2.resize(rgb, (erp_w, erp_h), interpolation=cv2.INTER_AREA)
        q = guided_refine(q, guide)
    q = np.where(np.isfinite(q) & (q > 1e-4), q, np.nan)
    diag = {"views": len(preds), "fov_deg": fov_deg, "view_size": view_size, "erp": [erp_w, erp_h],
            "affine": ainfo, "merge": minfo, "consistency": view_consistency(preds, affine)}
    return FusionResult(1.0 / q, q, conf, affine, diag)


def view_consistency(preds: list[ViewPrediction], affine, stride: int = 2) -> dict:
    """Relative range disagreement between overlapping aligned views (acceptance #3)."""
    rel = []
    n = len(preds)
    Q = [apply_correction(p, c)[::stride, ::stride].copy() for p, c in zip(preds, affine)]
    Wt = [p.w_erp[::stride, ::stride] for p in preds]
    for i in range(n):
        for j in range(i + 1, n):
            ok = np.isfinite(Q[i]) & np.isfinite(Q[j]) & (Wt[i] > 0.05) & (Wt[j] > 0.05) & (Q[i] > 0) & (Q[j] > 0)
            if ok.sum() < 50:
                continue
            rel.append(np.abs(Q[i][ok] / Q[j][ok] - 1))     # |r_j/r_i - 1|
    if not rel:
        return {"median": None, "p95": None}
    r = np.concatenate(rel)
    return {"median": float(np.median(r)), "p95": float(np.percentile(r, 95)), "samples": int(r.size)}
