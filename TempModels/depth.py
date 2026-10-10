from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.zoedepth_wrapper import load_zoedepth, predict


def load_model(device: str) -> torch.nn.Module:
    return load_zoedepth(device=device)


def predict_depth(
    model: torch.nn.Module,
    image: Image.Image,
    device: str,
    scale_factor: float = 1.0,
) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    rgb_tensor = (
        torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
    )
    with torch.no_grad():
        raw_depth = predict(model, rgb_tensor)

    if isinstance(raw_depth, dict):
        raw_depth = raw_depth.get("metric_depth", raw_depth.get("depth"))
    if raw_depth is None:
        raise RuntimeError("ZoeDepth returned no depth output.")
    if not isinstance(raw_depth, torch.Tensor):
        raw_depth = torch.as_tensor(raw_depth)

    depth = raw_depth.detach().float()
    while depth.ndim > 2:
        depth = depth.squeeze(0)
    if depth.ndim != 2:
        raise RuntimeError(f"Expected a 2D depth map, got shape {tuple(depth.shape)}.")

    if tuple(depth.shape) != (image.height, image.width):
        depth = F.interpolate(
            depth[None, None],
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    return (depth.cpu().numpy().astype(np.float32) * scale_factor)
