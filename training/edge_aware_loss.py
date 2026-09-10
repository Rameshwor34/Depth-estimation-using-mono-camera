import torch
import torch.nn as nn
import torch.nn.functional as F

def compute_edge_map(rgb):
    """
    Sobel edge detection on the RGB image, converted to grayscale first.
    rgb: (B, 3, H, W), values in [0,1]
    Returns: (B, 1, H, W) edge magnitude map
    """
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                            dtype=torch.float32, device=rgb.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                            dtype=torch.float32, device=rgb.device).view(1, 1, 3, 3)

    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)
    edge_map = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)

    # normalize to [0,1] per image
    b = edge_map.shape[0]
    edge_map_flat = edge_map.view(b, -1)
    edge_map = edge_map / (edge_map_flat.max(dim=1)[0].view(b, 1, 1, 1) + 1e-6)
    return edge_map


class EdgeAwareLoss(nn.Module):
    """
    Weights depth error more heavily near RGB-derived edges,
    pushing the model to keep depth boundaries sharp instead of blurred.
    """
    def __init__(self, edge_weight=5.0):
        super().__init__()
        self.edge_weight = edge_weight  # tune this — how much extra weight edges get

    def forward(self, pred, target, rgb, mask=None):
        edge_map = compute_edge_map(rgb)  # (B, 1, H, W)

        if pred.dim() == 3:
            pred = pred.unsqueeze(1)
        if target.dim() == 3:
            target = target.unsqueeze(1)

        weight = 1.0 + self.edge_weight * edge_map  # base weight 1, boosted near edges

        diff = torch.abs(pred - target) * weight

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            diff = diff[mask]

        return diff.mean()