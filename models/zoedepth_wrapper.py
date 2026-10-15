import torch
import torch.nn.functional as F
from transformers import ZoeDepthConfig, ZoeDepthForDepthEstimation, AutoImageProcessor

HF_BASE = "Intel/zoedepth-nyu-kitti"
_proc = None

def _get_proc():
    global _proc
    if _proc is None:
        _proc = AutoImageProcessor.from_pretrained(HF_BASE)
    return _proc

def load_zoedepth(device="cuda"):
    model = torch.hub.load("isl-org/ZoeDepth", "ZoeD_N", pretrained=True)
    model = model.to(device)
    model.eval()
    return model

def load_zoedepth_finetuned(checkpoint_path, device="cuda"):
    model = load_zoedepth(device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model

def predict(model, rgb_tensor):
    model.eval()
    with torch.no_grad():
        output = model(rgb_tensor)
        if isinstance(output, dict):
            depth = output.get("metric_depth", output.get("depth"))
        else:
            depth = output
    return depth

def load_zoedepth_hf(checkpoint_path, device="cuda"):
    cfg = ZoeDepthConfig.from_pretrained(HF_BASE)
    model = ZoeDepthForDepthEstimation(cfg)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()

def predict_hf(model, rgb, out_size=None):
    p = _get_proc()
    mean = torch.tensor(p.image_mean, device=rgb.device).view(1, 3, 1, 1)
    std = torch.tensor(p.image_std, device=rgb.device).view(1, 3, 1, 1)
    x = (rgb - mean) / std
    with torch.no_grad():
        d = model(pixel_values=x).predicted_depth.unsqueeze(1)
    if out_size is not None:
        d = F.interpolate(d, size=out_size, mode="bilinear", align_corners=False)
    return d