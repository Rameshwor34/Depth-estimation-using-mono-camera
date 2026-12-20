"""Perspective depth models for the tangent views, loaded one at a time.

Every adapter maps an RGB uint8 view (square, known FOV) to PLANAR z-depth in
metres. Selection: DEPTHROOM_DEPTH_MODEL = moge2 (default; best in the Phase D
benchmark) | dav2 (the original model). MoGe-2 falls back to dav2 if it cannot load.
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

    name = name or os.getenv("DEPTHROOM_MOGE_MODEL", "microsoft/moge-2-vitl-normal")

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
    name = (name or os.getenv("DEPTHROOM_DEPTH_MODEL", "moge2")).lower()
    if name == "moge2":
        try:
            import moge  # noqa: F401
            fn = moge2_fn(fov_deg)
            _moge2(os.getenv("DEPTHROOM_MOGE_MODEL", "microsoft/moge-2-vitl-normal"))  # load now: fail early
            return fn
        except Exception as exc:  # noqa: BLE001 - missing package, weights or GPU memory
            log.warning("MoGe-2 unavailable (%s: %s); falling back to Depth Anything V2", type(exc).__name__, exc)
    return dav2_fn()


# ---------------------------------------------------------------------------
# Global, panorama-native prior: Depth Any Panoramas (DAP, Insta360 Research).
# Weights and code: huggingface.co/Insta360-Research/DAP-weights (see the bundled LICENSE;
# its DINOv3 backbone code carries Meta's DINOv3 licence). Downloaded on first
# use into backend/weights/dap (git-ignored).
# ---------------------------------------------------------------------------
DAP_REPO = "Insta360-Research/DAP-weights"


def _dap_dir():
    from pathlib import Path

    return Path(os.getenv("DEPTHROOM_DAP_DIR", Path(__file__).resolve().parents[2] / "weights" / "dap"))


@lru_cache(maxsize=1)
def _dap_model():
    import sys

    import torch
    import yaml
    from huggingface_hub import snapshot_download

    root = _dap_dir()
    if not (root / "model.pth").exists() or not (root / "depth_anything_utils.py").exists():
        snapshot_download(DAP_REPO, local_dir=str(root), allow_patterns=[
            "model.pth", "*.py", "config/*", "networks/*.py", "depth_anything_v2_metric/**/*.py",
            "depth_anything_v2_metric/**/*.yaml", "*.txt", "LICENSE"])
    sys.path.insert(0, str(root))
    cwd = os.getcwd()
    os.chdir(root)  # the backbone is built from a path relative to the repo root
    try:
        import networks.dap  # noqa: F401  (registers the model)
        from networks.models import make

        cfg = yaml.safe_load((root / "config" / "infer.yaml").read_text())
        model = make(cfg["model"])
    finally:
        os.chdir(cwd)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Avoid a second checkpoint-sized heap allocation on laptops. Older
    # PyTorch versions and legacy (non-ZIP) files do not support mmap.
    try:
        state = torch.load(root / "model.pth", map_location="cpu", mmap=True)
    except (TypeError, RuntimeError) as exc:
        if "mmap" not in str(exc):
            raise
        state = torch.load(root / "model.pth", map_location="cpu")
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    own = model.state_dict()
    matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    if len(matched) < 0.9 * len(own):
        raise RuntimeError(f"DAP checkpoint matched only {len(matched)}/{len(own)} tensors")
    model.load_state_dict(matched, strict=False)
    log.info("DAP loaded: %d/%d tensors", len(matched), len(own))
    return model.to(device).eval(), device


def dap_range_erp(rgb: np.ndarray, coverage) -> np.ndarray:
    """Radial range (metres) on a 1024×512 ERP grid over the image's coverage.

    DAP predicts depth/100 m for a full 360°×180° panorama; a partial panorama is
    placed at its latitudes on a black full sphere and the result cropped back.
    """
    import math

    import cv2
    import torch

    model, device = _dap_model()
    W, H = 1024, 512
    full = np.zeros((H, W, 3), np.uint8)
    top = int(round((math.pi / 2 - coverage.lat_top) / math.pi * H))
    bot = int(round((math.pi / 2 - coverage.lat_bottom) / math.pi * H))
    band = cv2.resize(rgb, (W, max(1, bot - top)), interpolation=cv2.INTER_AREA)
    full[top:bot] = band
    x = torch.from_numpy(full).to(device).permute(2, 0, 1).float().div(255).unsqueeze(0)
    with torch.inference_mode():
        out = model(x)
    pred = out["pred_depth"] if isinstance(out, dict) else out[0]
    depth = pred.squeeze().float().cpu().numpy() * 100.0
    depth = depth[top:bot]
    return np.where(depth > 0.05, depth, np.nan).astype(np.float32)
