"""Perspective depth models for the tangent views, loaded one at a time.

Every adapter maps an RGB uint8 view (square, known FOV) to PLANAR z-depth in
metres. Selection: DEPTHROOM_DEPTH_MODEL = dav2 (default, current model) | moge2.
"""
from __future__ import annotations

import gc
import logging
import os
from functools import lru_cache
from typing import Callable

import numpy as np

log = logging.getLogger("depthroom.hifi")


def release() -> None:
    """Free GPU memory between stages (models are loaded one at a time)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def dav2_fn() -> Callable[[np.ndarray], np.ndarray]:
    from PIL import Image

    from app.vision.depth_anything_v2 import estimate_depth

    return lambda rgb: estimate_depth(Image.fromarray(rgb))


@lru_cache(maxsize=1)
def _moge2(name: str):
    import torch
    from moge.model.v2 import MoGeModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoGeModel.from_pretrained(name).to(device).eval()
    if device.type == "cuda":
        model = model.half()
    return model, device


def moge2_fn(fov_deg: float, name: str | None = None) -> Callable[[np.ndarray], np.ndarray]:
    import torch

    name = name or os.getenv("DEPTHROOM_MOGE_MODEL", "Ruicheng/moge-2-vitl-normal")

    def fn(rgb: np.ndarray) -> np.ndarray:
        model, device = _moge2(name)
        x = torch.from_numpy(rgb).to(device).permute(2, 0, 1).float().div(255)
        if device.type == "cuda":
            x = x.half()
        with torch.inference_mode():
            out = model.infer(x, fov_x=fov_deg, use_fp16=device.type == "cuda")
        depth = out["depth"].float().cpu().numpy()
        mask = out.get("mask")
        if mask is not None:
            m = mask.cpu().numpy().astype(bool)
            if (~m).any() and m.any():
                depth = np.where(m, depth, np.nan)
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float32)
        if np.isnan(depth).any():   # fill invalid pixels (sky/specular) from neighbours
            import cv2

            fill = np.nanmedian(depth) if np.isfinite(depth).any() else 3.0
            holes = np.isnan(depth)
            depth = cv2.inpaint(np.nan_to_num(depth, nan=fill), holes.astype(np.uint8), 5, cv2.INPAINT_NS)
        return depth
    return fn


def get_depth_fn(fov_deg: float, name: str | None = None) -> Callable[[np.ndarray], np.ndarray]:
    name = (name or os.getenv("DEPTHROOM_DEPTH_MODEL", "dav2")).lower()
    if name == "moge2":
        try:
            return moge2_fn(fov_deg)
        except ImportError as exc:
            log.warning("MoGe-2 unavailable (%s); falling back to Depth Anything V2", exc)
    return dav2_fn()
