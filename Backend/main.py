import base64
import io

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import matplotlib.cm as cm

from models.zoedepth_wrapper import load_zoedepth, load_zoedepth_hf, predict_hf, predict as zoedepth_predict
from models.depth_anything_wrapper import load_depth_anything_v2, predict as da_predict

app = FastAPI()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---- Load all models once, at startup — NOT per-request ----
MODELS = {}

@app.on_event("startup")
def load_models():
    print("Loading ZoeDepth baseline...")
    MODELS["ZoeDepth"] = {"model": load_zoedepth(device=DEVICE), "type": "zoedepth"}

    print("Loading ZoeDepth fine-tuned (experiment A)...")
    MODELS["ZoeDepth-FineTuned"] = {"model": load_zoedepth_hf("checkpoints/experiment_A_model_weights.pth", device=DEVICE), "type": "zoedepth_hf"}

    print("Loading Depth Anything V2...")
    da_model, da_processor = load_depth_anything_v2(device=DEVICE)
    MODELS["DepthAnythingV2"] = {"model": da_model, "processor": da_processor, "type": "depth_anything"}

    print(f"Models loaded on {DEVICE}: {list(MODELS.keys())}")


class ImageRequest(BaseModel):
    img_byte: str
    model: str = "ZoeDepth"
    resolution: str = "512p"

class PredictionResponse(BaseModel):
    status: str
    depth_img_base64: str


RESOLUTIONS = {"384p": 384, "512p": 512, "768p": 768, "1024p": 1024}

def decode_image(img_byte: str) -> Image.Image:
    raw = base64.b64decode(img_byte)
    return Image.open(io.BytesIO(raw)).convert("RGB")

def resize_image(image: Image.Image, target: int) -> Image.Image:
    return image.resize((target, target))

def depth_to_base64_png(depth: np.ndarray) -> str:
    """Colorize a raw depth array (plasma colormap) and encode as base64 PNG."""
    d = depth.copy()
    d = (d - d.min()) / (d.max() - d.min() + 1e-8)  # normalize to [0,1] for display
    colored = (cm.plasma(d)[:, :, :3] * 255).astype(np.uint8)
    img = Image.fromarray(colored)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: ImageRequest):
    try:
        if payload.model not in MODELS:
            raise HTTPException(status_code=400, detail=f"Unknown model: {payload.model}. Available: {list(MODELS.keys())}")

        entry = MODELS[payload.model]
        size = RESOLUTIONS.get(payload.resolution, 512)

        image = decode_image(payload.img_byte)
        image = resize_image(image, size)

        if entry["type"] == "zoedepth":
            rgb_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
            depth = zoedepth_predict(entry["model"], rgb_tensor)
            depth = depth.squeeze().cpu().numpy()

        elif entry["type"] == "zoedepth_hf":
            rgb_tensor = torch.from_numpy(np.array(image.resize((512, 384)))).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
            depth = predict_hf(entry["model"], rgb_tensor, out_size=(size, size))
            depth = depth.squeeze().cpu().numpy()

        elif entry["type"] == "depth_anything":
            depth = da_predict(entry["model"], entry["processor"], image, device=DEVICE)

        depth_b64 = depth_to_base64_png(depth)

        return PredictionResponse(status="success", depth_img_base64=depth_b64)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")