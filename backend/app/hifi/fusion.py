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

from app.hifi.projection import View, look_view, render_view, view_to_erp
from app.hifi.sphere import ErpCoverage, erp_grid, planar_to_radial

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


def predict_views(rgb: np.ndarray, coverage: ErpCoverage, depth_fn: DepthFn, centres, fov_deg: float,
                  size: int, erp_w: int, erp_h: int, rotation: np.ndarray | None = None,
                  progress: Callable[[str], None] | None = None) -> list[ViewPrediction]:
    preds = []
    for k, (lon, lat) in enumerate(centres):
        view = look_view(lon, lat, fov_deg, size)
        if rotation is not None:   # views level in the world frame, expressed in camera frame
            Rt = rotation.T
            view = View(tuple(Rt @ np.array(view.forward)), tuple(Rt @ np.array(view.right)),
                        tuple(Rt @ np.array(view.up)), view.fov_deg, view.size)
        img, observed = render_view(rgb, coverage, view, cv2.INTER_AREA if size < rgb.shape[1] / 4 else cv2.INTER_LINEAR)
        if observed.mean() < 0.05:
            continue
        z = np.asarray(depth_fn(img), np.float64)
        r = planar_to_radial(z, fov_deg)
        q = (1.0 / np.maximum(r, 1e-3)).astype(np.float32)
        w = _view_weights(size, fov_deg, z) * observed
        q_erp, seen = view_to_erp(q, view, erp_w, erp_h, coverage)
        w_erp, _ = view_to_erp(w, view, erp_w, erp_h, coverage)
        w_erp = np.where(seen & np.isfinite(q_erp), np.nan_to_num(w_erp), 0).astype(np.float32)
        preds.append(ViewPrediction(view, q_erp, w_erp, observed))
        if progress:
            progress(f"depth view {k + 1}/{len(centres)}")
    return preds


def _huber_w(res: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(res)
    return np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-12))


def solve_affine(preds: list[ViewPrediction], q_global: np.ndarray | None, alpha: float = 0.3,
                 lam: float = 1e-6, iters: int = 8, stride: int = 2, max_pairs: int = 400_000,
                 seed: int = 0) -> tuple[list[tuple[float, float]], dict]:
    """Joint IRLS for per-view disparity affine maps a_i q_i + b_i."""
    n = len(preds)
    Q = np.stack([p.q_erp[::stride, ::stride] for p in preds]).reshape(n, -1)
    Wt = np.stack([p.w_erp[::stride, ::stride] for p in preds]).reshape(n, -1)
    valid = np.isfinite(Q) & (Wt > 1e-3)
    Q = np.nan_to_num(Q)
    lat_w = None
    rows_i, rows_j, pix = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            both = np.flatnonzero(valid[i] & valid[j])
            if len(both) < 50:
                continue
            rows_i.append(np.full(len(both), i)); rows_j.append(np.full(len(both), j)); pix.append(both)
    if not pix:
        return [(1.0, 0.0)] * n, {"pairs": 0}
    I = np.concatenate(rows_i); J = np.concatenate(rows_j); P = np.concatenate(pix)
    if len(P) > max_pairs:
        keep = np.random.default_rng(seed).choice(len(P), max_pairs, replace=False)
        I, J, P = I[keep], J[keep], P[keep]
    qi, qj = Q[I, P], Q[J, P]
    wpair = np.sqrt(Wt[I, P] * Wt[J, P])
    has_g = q_global is not None
    if has_g:
        G = q_global[::stride, ::stride].reshape(-1)
        gi, gp = np.nonzero(valid & np.isfinite(G)[None, :])
        if len(gp) > max_pairs:
            keep = np.random.default_rng(seed + 1).choice(len(gp), max_pairs, replace=False)
            gi, gp = gi[keep], gp[keep]
        qg_v, qg_t, wg = Q[gi, gp], G[gp], Wt[gi, gp]
    scale = float(np.median(Q[valid]))
    a = np.ones(n); b = np.zeros(n)
    hist = []
    for it in range(iters):
        r_pair = (a[I] * qi + b[I]) - (a[J] * qj + b[J])
        delta = 1.345 * 1.4826 * max(np.median(np.abs(r_pair)), 1e-4 * scale)
        w1 = wpair * _huber_w(r_pair, delta)
        # normal equations, unknown vector x = [a_0..a_n-1, b_0..b_n-1]
        A = np.zeros((2 * n, 2 * n)); rhs = np.zeros(2 * n)

        def add_rows(idx_list, coef_list, weight, target):
            # rows: sum_k coef_k * x[idx_k] = target, weighted
            for (ia, ca) in zip(idx_list, coef_list):
                for (ib, cb) in zip(idx_list, coef_list):
                    np.add.at(A, (ia, ib), weight * ca * cb)
                np.add.at(rhs, ia, weight * ca * target)

        add_rows([I, J, n + I, n + J], [qi, -qj, np.ones_like(qi), -np.ones_like(qi)], w1, 0.0)
        if has_g:
            r_g = a[gi] * qg_v + b[gi] - qg_t
            w2 = alpha * wg * _huber_w(r_g, delta)
            add_rows([gi, n + gi], [qg_v, np.ones_like(qg_v)], w2, qg_t)
        total_w = float(w1.sum() + (w2.sum() if has_g else 0))
        reg = lam * total_w / n
        for k in range(n):
            A[k, k] += reg; rhs[k] += reg * 1.0
            A[n + k, n + k] += reg / max(scale, 1e-6) ** 2
        if not has_g:   # fix the gauge: mean scale 1, mean shift 0
            A[:n, :n] += total_w / n ** 2; rhs[:n] += total_w / n
        x = np.linalg.solve(A, rhs)
        a, b = x[:n], x[n:]
        hist.append(float(np.average(np.abs(r_pair), weights=wpair) / scale))
    bad = a <= 0
    a[bad], b[bad] = 1.0, 0.0
    return list(zip(a.tolist(), b.tolist())), {"pairs": int(len(P)), "rejected_views": int(bad.sum()),
                                               "relative_pair_residual_by_iter": hist}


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
    wd = (mu * c * data_w).astype(np.float64)
    gx = np.nan_to_num(gx); gy = np.nan_to_num(gy); d0 = np.nan_to_num(data)

    def Dx(q): return np.roll(q, -1, axis=1) - q
    def DxT(v): return np.roll(v, 1, axis=1) - v
    def Dy(q):
        out = np.zeros_like(q); out[:-1] = q[1:] - q[:-1]; return out
    def DyT(v):
        out = np.zeros_like(v); out[1:] += v[:-1]; out[:-1] -= v[:-1]; return out

    def apply(q): return DxT(wx * Dx(q)) + DyT(wy * Dy(q)) + wd * q
    b = DxT(wx * gx) + DyT(wy * gy) + wd * d0
    x = d0.copy()
    r = b - apply(x)
    diag = wx + np.roll(wx, 1, axis=1) + wy + np.vstack((np.zeros((1, W)), wy[:-1])) + wd
    M = 1.0 / np.maximum(diag, 1e-12)
    z = M * r; p = z.copy(); rz = float((r * z).sum()); b_norm = float(np.linalg.norm(b)) or 1.0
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
    for p, (a, b) in zip(preds, affine):
        q = a * p.q_erp.astype(np.float64) + b
        w = p.w_erp.astype(np.float64)
        ok = np.isfinite(q) & (w > 0)
        num_q[ok] += w[ok] * q[ok]; den[ok] += w[ok]
        gx = np.roll(q, -1, 1) - q; wgx = np.minimum(w, np.roll(w, -1, 1))
        okx = np.isfinite(gx) & (wgx > 0)
        num_gx[okx] += wgx[okx] * gx[okx]; den_gx[okx] += wgx[okx]
        gy = np.full_like(q, np.nan); gy[:-1] = q[1:] - q[:-1]
        wgy = np.zeros_like(w); wgy[:-1] = np.minimum(w[:-1], w[1:])
        oky = np.isfinite(gy) & (wgy > 0)
        num_gy[oky] += wgy[oky] * gy[oky]; den_gy[oky] += wgy[oky]
    blend = np.where(den > 0, num_q / np.maximum(den, 1e-12), np.nan)
    gx = np.where(den_gx > 0, num_gx / np.maximum(den_gx, 1e-12), 0.0)
    gy = np.where(den_gy > 0, num_gy / np.maximum(den_gy, 1e-12), 0.0)
    data = blend.copy()
    data_w = np.clip(den, 0, 1)
    if q_global is not None:  # fill holes in the blend with the global prior (weakly)
        hole = ~np.isfinite(data) & np.isfinite(q_global)
        data[hole] = q_global[hole]; data_w = np.where(hole, 0.05, data_w)
    q, info = poisson_merge(gx, gy, data, data_w, coverage, mu=mu)
    _, lat = erp_grid(W, H, coverage)
    seen = np.isfinite(blend) | (np.isfinite(q_global) if q_global is not None else False)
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
         global_fn: Callable[[], np.ndarray] | None = None, refine: bool = True,
         progress: Callable[[str], None] | None = None) -> FusionResult:
    erp_h = max(2, int(round(erp_w * (coverage.lat_top - coverage.lat_bottom) / (2 * math.pi))))
    preds = predict_views(rgb, coverage, depth_fn, tangent_layout(views, fov_deg), fov_deg, view_size,
                          erp_w, erp_h, rotation, progress)
    q_global = global_fn() if global_fn else None
    if q_global is not None and q_global.shape != (erp_h, erp_w):
        q_global = cv2.resize(q_global.astype(np.float32), (erp_w, erp_h), interpolation=cv2.INTER_LINEAR)
    affine, ainfo = solve_affine(preds, q_global)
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
    Q = [a * p.q_erp[::stride, ::stride] + b for p, (a, b) in zip(preds, affine)]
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
