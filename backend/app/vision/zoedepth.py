"""Local-only ZoeDepth model loading and metric depth inference."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = BACKEND_ROOT / "weights" / "zoedepth"


@lru_cache(maxsize=1)
def get_model() -> tuple[Any, Any, torch.device]:
    """Load the processor and ZoeDepth model once from local files only."""
    model_dir = Path(os.getenv("ZOE_MODEL_DIR", str(DEFAULT_MODEL_DIR))).expanduser()
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"ZoeDepth model files were not found in '{model_dir}'. Set "
            "ZOE_MODEL_DIR to a local Hugging Face model directory."
        )

    try:
        from transformers import AutoImageProcessor, ZoeDepthForDepthEstimation
    except ImportError as exc:
        raise RuntimeError(
            "The installed Transformers package does not provide ZoeDepth. "
            "Install a Transformers release with ZoeDepth support."
        ) from exc

    processor = AutoImageProcessor.from_pretrained(
        model_dir,
        local_files_only=True,
    )
    model = ZoeDepthForDepthEstimation.from_pretrained(
        model_dir,
        local_files_only=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return processor, model, device


def estimate_depth(image: Image.Image) -> np.ndarray:
    """Estimate metric depth in meters for an RGB image.

    The returned ``float32`` array has shape ``(height, width)`` matching the
    input image. ZoeDepth's metric output is preserved; visualization code
    should normalize a copy rather than overwrite these values.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Pillow Image")
    if image.width <= 0 or image.height <= 0:
        raise ValueError("image dimensions must be positive")

    processor, model, device = get_model()
    rgb_image = image.convert("RGB")
    inputs = processor(images=rgb_image, return_tensors="pt")
    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)
        processed = processor.post_process_depth_estimation(
            outputs,
            source_sizes=[(rgb_image.height, rgb_image.width)],
        )

    depth = processed[0]["predicted_depth"].detach().cpu().numpy()
    # Preserve singleton spatial axes, dropping only leading batch/channel axes.
    while depth.ndim > 2 and depth.shape[0] == 1:
        depth = depth[0]
    depth = np.asarray(depth, dtype=np.float32)
    if depth.shape != (rgb_image.height, rgb_image.width):
        raise RuntimeError(
            "ZoeDepth returned an unexpected depth shape: "
            f"{depth.shape}, expected {(rgb_image.height, rgb_image.width)}."
        )
    if not np.isfinite(depth).all():
        raise RuntimeError("ZoeDepth returned non-finite depth values.")
    if np.any(depth <= 0):
        raise RuntimeError("ZoeDepth returned nonpositive metric depth values.")
    return depth
