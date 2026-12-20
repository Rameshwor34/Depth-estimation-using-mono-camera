"""Local Depth Anything V2 metric-depth inference from official .pth weights."""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from .device import get_device, get_precision, inference_context
from .model_cache import singleflight_lru_cache

logger = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = BACKEND_ROOT / "weights" / "depth_anything_v2"
ENCODER_CONFIGS = {
    "vits": {"features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"features": 256, "out_channels": [256, 512, 1024, 1024]},
}
DEFAULT_ENCODER = "vitb"
MAX_DEPTH_METERS = 20.0


def _official_repo_path() -> Path | None:
    """Find a local clone of the official repo that provides its model code."""
    configured = os.getenv("DEPTH_ANYTHING_V2_REPO")
    candidates = [Path(configured).expanduser()] if configured else []
    candidates.extend(
        [
            BACKEND_ROOT / "vendor" / "depth_anything_v2_metric",
            BACKEND_ROOT / "vendor" / "Depth-Anything-V2",
            BACKEND_ROOT.parent / "Depth-Anything-V2",
        ]
    )
    for candidate in candidates:
        # The official metric model code lives inside the metric_depth folder.
        for code_root in (candidate / "metric_depth", candidate):
            if (code_root / "depth_anything_v2" / "dpt.py").is_file():
                return code_root
    return None


@singleflight_lru_cache(maxsize=1)
def get_model() -> tuple[Any, torch.device]:
    """Load a local official checkpoint and matching official model code."""
    model_dir = Path(
        os.getenv("DEPTH_ANYTHING_V2_MODEL_DIR", str(DEFAULT_MODEL_DIR))
    ).expanduser()
    encoder = os.getenv("DEPTH_ANYTHING_V2_ENCODER", DEFAULT_ENCODER).lower()
    if encoder not in ENCODER_CONFIGS:
        raise ValueError(
            "DEPTH_ANYTHING_V2_ENCODER must be one of: vits, vitb, vitl."
        )

    checkpoint = model_dir / f"depth_anything_v2_metric_hypersim_{encoder}.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Depth Anything V2 metric Hypersim {encoder} weights were not found "
            f"at '{checkpoint}'. Place the matching official .pth checkpoint "
            "there, or set "
            "DEPTH_ANYTHING_V2_MODEL_DIR and DEPTH_ANYTHING_V2_ENCODER."
        )

    repo_path = _official_repo_path()
    if repo_path is None:
        raise RuntimeError(
            "The official Depth Anything V2 model code is missing. Set "
            "DEPTH_ANYTHING_V2_REPO to a local Depth-Anything-V2 repository "
            "containing metric_depth/depth_anything_v2/dpt.py (or point it "
            "directly at metric_depth). The .pth file alone is not enough to "
            "reconstruct the model architecture."
        )
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    try:
        from depth_anything_v2.dpt import DepthAnythingV2
    except ImportError as exc:
        raise RuntimeError(
            "Could not import the official Depth Anything V2 model. Check that "
            "its repo dependencies are installed in depthvenv."
        ) from exc

    model = DepthAnythingV2(
        encoder=encoder,
        max_depth=MAX_DEPTH_METERS,
        **ENCODER_CONFIGS[encoder],
    )
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older PyTorch releases.
        state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint '{checkpoint}' does not contain a state dictionary.")
    model.load_state_dict(state, strict=True)

    device = get_device()
    model.to(device)
    model.eval()
    logger.info(
        "Depth Anything V2 (%s) loaded on %s, precision=%s",
        encoder,
        device,
        get_precision(),
    )
    return model, device


def is_loaded() -> bool:
    """True once get_model() has populated its cache (does not trigger a load)."""
    return get_model.cache_info().currsize > 0


def estimate_depth(image: Image.Image) -> np.ndarray:
    """Return a finite float32 metric-depth map in meters at input image size."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Pillow Image")
    if image.width <= 0 or image.height <= 0:
        raise ValueError("image dimensions must be positive")

    model, _device = get_model()
    rgb = np.asarray(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    try:
        with inference_context():
            raw = model.infer_image(bgr)
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA out of memory during depth inference. Free GPU memory, use "
            "DEPTH_ANYTHING_V2_ENCODER=vits, or set DEPTHROOM_DEVICE=cpu."
        ) from exc

    depth = np.asarray(raw, dtype=np.float32)
    if depth.shape != (image.height, image.width):
        raise RuntimeError(
            f"Depth Anything V2 returned shape {depth.shape}; expected "
            f"{(image.height, image.width)}."
        )
    if not np.isfinite(depth).all():
        raise RuntimeError("Depth Anything V2 returned non-finite values.")
    if np.any(depth <= 0):
        raise RuntimeError("Depth Anything V2 returned nonpositive metric depth values.")
    return depth


def warmup(size: int = 518) -> float:
    """Load the model and run one dummy pass so the first request is fast.

    Returns the elapsed seconds.
    """
    start = time.perf_counter()
    estimate_depth(Image.new("RGB", (size, size)))
    return time.perf_counter() - start
