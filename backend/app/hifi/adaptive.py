"""Fast fusion of a global disparity field with local RGB-conditioned surface estimates."""
import cv2
import numpy as np


def adaptive_range(disparity, rgb, width, height):
    """Sharpen depth transitions without importing texture into smooth regions.

    Work in log disparity so thresholds are invariant to scene scale. Longitude
    wraps, latitude clamps. Invalid source rays stay unknown at the output.
    """
    q = np.asarray(disparity, dtype=np.float32)
    good = np.isfinite(q) & (q > 0)
    if not good.any():
        raise ValueError("No usable prior depth")
    h, w = q.shape
    x = (np.arange(width, dtype=np.float32) + .5) * (w / width) - .5
    y = (np.arange(height, dtype=np.float32) + .5) * (h / height) - .5
    maps = np.meshgrid(x, y.clip(0, h - 1))

    def project(field, interpolation=cv2.INTER_LINEAR):
        return cv2.remap(field, *maps, interpolation, borderMode=cv2.BORDER_WRAP)

    support = project(good.astype(np.float32))
    valid = (support > 0) & (project(good.astype(np.uint8), cv2.INTER_NEAREST) > 0)
    z = project(np.log(np.where(good, q, 1))) / np.maximum(support, 1e-6)
    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (width, height),
                      interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    radius = max(2, round(width / 512))

    def mean(a):
        padded = cv2.copyMakeBorder(a, 0, 0, radius, radius, cv2.BORDER_WRAP)
        return cv2.blur(padded, (2 * radius + 1,) * 2,
                        borderType=cv2.BORDER_REPLICATE)[:, radius:-radius]

    count = np.maximum(mean(valid.astype(np.float32)), 1e-6)

    def local(a):
        return mean(a * valid) / count

    center, color = local(z), local(gray)
    variance = np.maximum(local(z * z) - center * center, 0)
    contrast = np.maximum(local(gray * gray) - color * color, 0)
    covariance = local(z * gray) - center * color
    # Trust color only when it explains local geometric variation.
    slope = covariance / (contrast + .001)
    agreement = np.clip(slope * covariance / (variance + 1e-5), 0, 1)
    guided = center + slope * (gray - color)
    edge = np.clip((np.sqrt(variance) - .018) / .06, 0, 1)
    residual = agreement * (guided - z) + .55 * (z - center)
    change = edge * np.clip(residual, -.10, .10)
    result = np.where(valid, np.exp(-z - change), np.nan)
    return result, {"radius": radius, "valid_fraction": float(valid.mean()),
                    "adjusted_fraction": float((valid & (abs(change) > .001)).mean())}

def boundary_fusion(prior, local, *, radius=None, tolerance=.06):
    """Calibrate local range with a smooth robust log-ratio field.

    A local silhouette and the global prior may assign different surfaces to
    the same ray. Suppress those correspondences while estimating scale, then
    transport the smooth correction across the original local discontinuity.
    """
    h, w = local.shape
    base = cv2.resize(prior.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    available = np.isfinite(local) & (local > 0)
    valid = available & np.isfinite(base) & (base > 0)
    log_ratio = np.log(np.where(valid, base, 1)) - np.log(np.where(valid, local, 1))
    radius = radius or max(3, round(w / 96))

    def mean(field):
        pad = cv2.copyMakeBorder(field, 0, 0, radius, radius, cv2.BORDER_WRAP)
        return cv2.blur(pad, (2 * radius + 1,) * 2,
                        borderType=cv2.BORDER_REPLICATE)[:, radius:-radius]

    # Reweight disagreement about the neighborhood bias, not absolute scale.
    support = mean(valid.astype(np.float32))
    bias = mean(log_ratio) / np.maximum(support, 1e-6)
    weights = valid / (1 + ((log_ratio - bias) / tolerance) ** 2)
    evidence = mean(weights)
    offset = mean(log_ratio * weights) / np.maximum(evidence, 1e-6)
    correction = np.clip(offset, -.35, .35) * np.clip(evidence / .25, 0, 1)
    fallback = np.where(np.isfinite(base) & (base > 0), base, np.nan)
    return np.where(available, local * np.exp(correction), fallback).astype(np.float32)


def anchor_range(global_depth, local):
    """Keep calibrated detail near supported edges and limit smooth-surface drift.

    Edge evidence is measured on both surfaces in log range. A lone texture
    edge in a tangent prediction should not move an otherwise flat wall.
    """
    g = np.asarray(global_depth, dtype=np.float32)
    l = np.asarray(local, dtype=np.float32)
    if g.shape != l.shape:
        raise ValueError("Global and local depth grids must match")
    vg = np.isfinite(g) & (g > 0)
    vl = np.isfinite(l) & (l > 0)
    base = np.where(vg, g, np.where(vl, l, np.nan))
    radius = max(2, round(g.shape[1] / 512))
    kernel = np.ones((2 * radius + 1,) * 2, np.uint8)

    def contrast(depth, valid):
        log_depth = np.log(np.where(valid, depth, 1))
        def wrap(a):
            return cv2.copyMakeBorder(a, 0, 0, radius, radius, cv2.BORDER_WRAP)
        hi = cv2.dilate(wrap(np.where(valid, log_depth, -np.inf)), kernel)
        lo = cv2.erode(wrap(np.where(valid, log_depth, np.inf)), kernel)
        span = (hi - lo)[:, radius:-radius]
        return np.clip((span - .025) / .075, 0, 1)

    edge = np.minimum(contrast(g, vg), contrast(l, vl))
    # Preserve the local surface at supported silhouettes. Bound the log
    # residual elsewhere, even for an isolated extreme tangent prediction.
    delta = np.log(np.where(vl & vg, l, 1)) - np.log(np.where(vl & vg, g, 1))
    smooth = .15 * np.clip(delta, -.04, .04)
    result = base * np.exp(smooth + edge * (delta - smooth))
    return np.where(edge == 1, np.where(vl, l, base), result).astype(np.float32)


def detail_range(global_depth, local, *, return_reference=False):
    """Remove low-frequency drift while retaining the tangent silhouettes."""
    if global_depth.shape != local.shape:
        raise ValueError("Global and local depth grids must match")
    radius = max(2, round(local.shape[1] / 220))
    calibrated = boundary_fusion(global_depth, local, radius=radius, tolerance=.04)
    anchored = anchor_range(global_depth, local)
    # Equal weights in log range limit local drift without flattening thin edges.
    valid = np.isfinite(global_depth) & (global_depth > 0)
    valid &= np.isfinite(local) & (local > 0)
    blended = np.sqrt(anchored) * np.sqrt(np.where(valid, calibrated, anchored))
    result = np.where(valid, blended, anchored)
    if return_reference:
        return result, np.where(valid, calibrated, result)
    return result


def restore_edges(cleaned, reference):
    """Transfer short-scale differences in log range without copying scale drift."""
    if cleaned.shape != reference.shape:
        raise ValueError("Cleaned and reference depth grids must match")
    valid = np.isfinite(cleaned) & (cleaned > 0) & np.isfinite(reference) & (reference > 0)
    delta = np.log(np.where(valid, reference, 1)) - np.log(np.where(valid, cleaned, 1))
    radius = max(1, round(cleaned.shape[1] / 307))

    def mean(a):
        pad = cv2.copyMakeBorder(a, 0, 0, radius, radius, cv2.BORDER_WRAP)
        return cv2.blur(pad, (2 * radius + 1,) * 2,
                        borderType=cv2.BORDER_REPLICATE)[:, radius:-radius]

    bias = mean(delta) / np.maximum(mean(valid.astype(np.float32)), 1e-6)
    correction = np.where(valid, .75 * (delta - bias), 0)
    return (cleaned * np.exp(correction)).astype(np.float32)


def hybrid_range(rgb, coverage, prior, predict, width, height, size, fov,
                 rotation=None, progress=None, anchored=False, detail=False):
    """Use the global surface between reliable, aligned tangent observations."""
    from app.hifi.fusion import coverage_layout, predict_views, solve_affine

    global_depth, info = adaptive_range(prior, rgb, width, height)
    centers = coverage_layout(coverage, 18, fov)
    # Preserve full azimuth coverage and the poles. Crops have no pole pair.
    centers = centers[:8] + (centers[-2:] if coverage.is_full else [])
    views = predict_views(rgb, coverage, predict, centers, fov, size,
                          width, height, rotation, progress)
    info.update(views=len(views), erp=[width, height], view_size=size)
    if not views:
        return global_depth, info
    affine, info["affine"] = solve_affine(views, 1 / global_depth, grid=1,
                                         iters=4, stride=3, max_pairs=60000)
    total = np.zeros_like(global_depth)
    mass = np.zeros_like(total)
    for view, (scale, bias) in zip(views, affine):
        q = view.q_erp * float(scale.item()) + float(bias.item())
        valid = np.isfinite(q) & (q > 1e-4)
        # Squaring reduces averaging across competing edge locations.
        weight = np.where(valid, view.w_erp ** 2, 0)
        total += np.where(valid, q, 0) * weight
        mass += weight
    local = np.divide(mass, total, out=global_depth.copy(), where=total > 0)
    calibrated = boundary_fusion(global_depth, local)
    trust = np.clip(mass / .025, 0, 1)
    info["strong_support_fraction"] = float((trust == 1).mean())
    blended = global_depth + trust * (calibrated - global_depth)
    result = np.where(np.isfinite(global_depth), blended, calibrated)
    if detail:
        result = detail_range(global_depth, result)
        info["detail"] = True
    elif anchored:
        result = anchor_range(global_depth, result)
        info["anchored"] = True
    return result, info
