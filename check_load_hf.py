import torch
from transformers import ZoeDepthConfig, ZoeDepthForDepthEstimation

cfg = ZoeDepthConfig.from_pretrained("Intel/zoedepth-nyu-kitti")

for n in ["A", "B", "C"]:
    ckpt = torch.load(f"checkpoints/experiment_{n}_model_weights.pth", map_location="cpu")
    model = ZoeDepthForDepthEstimation(cfg)
    r = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(n, "missing:", len(r.missing_keys), "unexpected:", len(r.unexpected_keys))
    print(r.missing_keys[:5], r.unexpected_keys[:5])
    del model, ckpt