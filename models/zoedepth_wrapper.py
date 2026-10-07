import torch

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