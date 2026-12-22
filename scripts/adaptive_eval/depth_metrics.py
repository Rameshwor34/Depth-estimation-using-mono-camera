"""Panoramic depth metrics.

Two families:

* ``pointwise`` — the standard monocular-depth metrics (AbsRel, SqRel, RMSE, RMSElog,
  log10, delta<1.25^k). They are computed both *unweighted* (comparable with the 360°
  depth literature: BiFuse, UniFuse, PanoFormer, EGformer, Elite360D, ...) and
  *area-weighted* by each ERP pixel's solid angle (cos latitude). The weighted numbers
  are the physically correct ones, because an unweighted ERP average over-counts the
  poles by 1/cos(lat).
* ``boundary`` — depth-edge quality in the style of iBims-1 (Koch et al.): edges are
  extracted from log-depth on undistorted cube faces (so the ERP pole stretch does not
  inflate edge lengths). We report precision, recall and F1 within a pixel tolerance,
  plus DBE accuracy/completeness (mean distance pred→GT and GT→pred edges, in pixels).

Alignment (for relative / scale-ambiguous predictions):
  ``none`` (metric), ``median`` (scale by median ratio, the 360° zero-shot convention),
  ``lsq`` (least-squares scale only), ``affine_disp`` (scale+shift in inverse depth,
  the MiDaS/Depth-Anything convention). The alignment used is always written to the
  results file; never compare numbers produced with different alignments.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import erp

ALIGNMENTS = ("none", "median", "lsq", "affine_disp")


@dataclass(frozen=True)
class DepthEvalConfig:
    min_depth: float = 0.1
    max_depth: float = 10.0          # metres; the usual cap for Matterport3D / Stanford2D3D
    alignment: str = "median"
    edge_face_px: int = 512          # cube face size used for boundary metrics
    edge_tolerance_px: float = 3.0   # a predicted edge within this distance of a GT edge counts as correct
    edge_threshold: float = 0.08     # Canny threshold on normalised log-depth gradients (see _edges)


def valid_mask(gt: np.ndarray, pred: np.ndarray, cfg: DepthEvalConfig, extra: np.ndarray | None = None) -> np.ndarray:
    m = np.isfinite(gt) & np.isfinite(pred) & (gt > cfg.min_depth) & (gt < cfg.max_depth) & (pred > 0)
    if extra is not None:
        m &= extra.astype(bool)
    return m


def align(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, how: str) -> tuple[np.ndarray, dict]:
    if how not in ALIGNMENTS:
        raise ValueError(f"alignment must be one of {ALIGNMENTS}")
    p, g = pred[mask].astype(np.float64), gt[mask].astype(np.float64)
    if how == "none" or p.size == 0:
        return pred, {"alignment": how}
    if how == "median":
        s = float(np.median(g) / np.median(p))
        return pred * s, {"alignment": how, "scale": s}
    if how == "lsq":
        s = float((p * g).sum() / max((p * p).sum(), 1e-12))
        return pred * s, {"alignment": how, "scale": s}
    # affine in disparity: 1/gt ~ a * (1/pred) + b
    dp, dg = 1.0 / p, 1.0 / g
    A = np.stack([dp, np.ones_like(dp)], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, dg, rcond=None)
    disp = a / np.maximum(pred, 1e-6) + b
    out = np.where(disp > 1e-6, 1.0 / np.maximum(disp, 1e-6), np.nan)
    return out.astype(pred.dtype), {"alignment": how, "scale": float(a), "shift": float(b)}


def _pointwise(p: np.ndarray, g: np.ndarray, w: np.ndarray) -> dict:
    w = w / w.sum()
    ratio = np.maximum(p / g, g / p)
    lp, lg = np.log(p), np.log(g)
    return {
        "abs_rel": float((w * np.abs(p - g) / g).sum()),
        "sq_rel": float((w * (p - g) ** 2 / g).sum()),
        "rmse": float(np.sqrt((w * (p - g) ** 2).sum())),
        "rmse_log": float(np.sqrt((w * (lp - lg) ** 2).sum())),
        "log10": float((w * np.abs(np.log10(p) - np.log10(g))).sum()),
        "d1": float((w * (ratio < 1.25)).sum()),
        "d2": float((w * (ratio < 1.25 ** 2)).sum()),
        "d3": float((w * (ratio < 1.25 ** 3)).sum()),
    }


def pointwise(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    """Unweighted and area-weighted metrics on already-aligned predictions."""
    h, w = gt.shape
    p, g = pred[mask].astype(np.float64), gt[mask].astype(np.float64)
    if p.size == 0:
        raise ValueError("no valid pixels to evaluate")
    out = _pointwise(p, g, np.ones_like(p))
    weighted = _pointwise(p, g, erp.area_weights(h, w)[mask])
    out.update({f"{k}_area": v for k, v in weighted.items()})
    out["valid_px"] = int(p.size)
    return out


def _edges(depth: np.ndarray, valid: np.ndarray, threshold: float) -> np.ndarray:
    """Binary depth edges: Canny on log-depth normalised to [0, 1] within the face."""
    d = np.where(valid, np.log(np.maximum(depth, 1e-6)), np.nan)
    if not np.isfinite(d).any():
        return np.zeros(depth.shape, bool)
    lo, hi = np.nanpercentile(d, 1), np.nanpercentile(d, 99)
    n = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    n = np.nan_to_num(n, nan=0.0)
    img = (n * 255).astype(np.uint8)
    t = int(threshold * 255)
    e = cv2.Canny(img, t, 2 * t, L2gradient=True) > 0
    inner = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return e & inner  # never count the border of the invalid region as a depth edge


def boundary(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, cfg: DepthEvalConfig) -> dict:
    tp_p = tp_r = n_p = n_g = 0
    acc, comp = [], []
    gf = erp.to_cube(np.where(mask, gt, np.nan).astype(np.float32), cfg.edge_face_px)
    pf = erp.to_cube(np.where(mask, pred, np.nan).astype(np.float32), cfg.edge_face_px)
    for k in gf:
        v = np.isfinite(gf[k]) & np.isfinite(pf[k])
        eg, ep = _edges(gf[k], v, cfg.edge_threshold), _edges(pf[k], v, cfg.edge_threshold)
        if not eg.any() or not ep.any():
            n_g += int(eg.sum()); n_p += int(ep.sum())
            continue
        dist_to_g = cv2.distanceTransform((~eg).astype(np.uint8), cv2.DIST_L2, 5)
        dist_to_p = cv2.distanceTransform((~ep).astype(np.uint8), cv2.DIST_L2, 5)
        tp_p += int((dist_to_g[ep] <= cfg.edge_tolerance_px).sum())
        tp_r += int((dist_to_p[eg] <= cfg.edge_tolerance_px).sum())
        n_p += int(ep.sum()); n_g += int(eg.sum())
        acc.append(dist_to_g[ep]); comp.append(dist_to_p[eg])
    prec = tp_p / n_p if n_p else 0.0
    rec = tp_r / n_g if n_g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {
        "edge_precision": prec, "edge_recall": rec, "edge_f1": f1,
        "dbe_acc_px": float(np.concatenate(acc).mean()) if acc else float("nan"),
        "dbe_comp_px": float(np.concatenate(comp).mean()) if comp else float("nan"),
        "gt_edge_px": n_g,
    }


def evaluate(pred: np.ndarray, gt: np.ndarray, cfg: DepthEvalConfig = DepthEvalConfig(),
             extra_mask: np.ndarray | None = None) -> dict:
    """Full depth evaluation of one panorama. ``pred`` is resized to ``gt`` (nearest)."""
    pred = erp.resize_range(pred, *gt.shape)
    m = valid_mask(gt, pred, cfg, extra_mask)
    aligned, info = align(pred, gt, m, cfg.alignment)
    m &= np.isfinite(aligned) & (aligned > 0)
    aligned = np.clip(aligned, cfg.min_depth, cfg.max_depth)
    out = pointwise(aligned, gt, m)
    out.update(boundary(aligned, gt, m, cfg))
    out.update(info)
    return out
