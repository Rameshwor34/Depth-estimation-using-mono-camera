import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

def load_depth_anything_v2(device="cuda"):
    model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device)
    model.eval()
    return model, processor

def predict(model, processor, image, device="cuda"):
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.predicted_depth.squeeze().cpu().numpy()