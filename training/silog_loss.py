import torch
import torch.nn as nn

class SILogLoss(nn.Module):
    """
    Scale-Invariant Log loss — standard loss for metric depth estimation.
    Penalizes relative error while being somewhat tolerant of overall scale mismatch.
    """
    def __init__(self, lambd=0.85):
        super().__init__()
        self.lambd = lambd  # weighting for the variance term, 0.85 is the common default

    def forward(self, pred, target, mask=None, eps=1e-6):
        if mask is not None:
            pred = pred[mask]
            target = target[mask]

        pred = torch.clamp(pred, min=eps)
        target = torch.clamp(target, min=eps)

        log_diff = torch.log(pred) - torch.log(target)
        loss = torch.sqrt(
            (log_diff ** 2).mean() - self.lambd * (log_diff.mean() ** 2)
        )
        return loss