import torch
import numpy as np
from utils.metrics import evaluate_all
from training.edge_aware_loss import compute_edge_map

def evaluate_model(model, dataloader, device="cuda", predict_fn=None):
    model.eval()
    all_results = []

    with torch.no_grad():
        for rgb, gt_depth, mask in dataloader:
            rgb, gt_depth, mask = rgb.to(device), gt_depth.to(device), mask.to(device)

            pred = predict_fn(model, rgb, gt_depth.shape[-2:]) if predict_fn else model(rgb)["metric_depth"]
            edge_map = compute_edge_map(rgb)

            pred_np = pred.cpu().numpy()
            gt_np = gt_depth.cpu().numpy()
            mask_np = mask.cpu().numpy().astype(bool)
            edge_np = edge_map.cpu().numpy()

            for i in range(pred_np.shape[0]):
                results = evaluate_all(pred_np[i], gt_np[i], mask_np[i], edge_np[i])
                all_results.append(results)

    avg_results = {k: np.nanmean([r[k] for r in all_results]) for k in all_results[0]}
    return avg_results