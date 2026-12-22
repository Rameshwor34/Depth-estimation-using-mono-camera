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

def boundary_fusion(prior, local):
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
    radius = max(3, round(w / 96))

    def mean(field):
        pad = cv2.copyMakeBorder(field, 0, 0, radius, radius, cv2.BORDER_WRAP)
        return cv2.blur(pad, (2 * radius + 1,) * 2,
                        borderType=cv2.BORDER_REPLICATE)[:, radius:-radius]

    # Reweight disagreement about the neighborhood bias, not absolute scale.
    support = mean(valid.astype(np.float32))
    bias = mean(log_ratio) / np.maximum(support, 1e-6)
    weights = valid / (1 + ((log_ratio - bias) / .06) ** 2)
    evidence = mean(weights)
    offset = mean(log_ratio * weights) / np.maximum(evidence, 1e-6)
    correction = np.clip(offset, -.35, .35) * np.clip(evidence / .25, 0, 1)
    fallback = np.where(np.isfinite(base) & (base > 0), base, np.nan)
    return np.where(available, local * np.exp(correction), fallback).astype(np.float32)
