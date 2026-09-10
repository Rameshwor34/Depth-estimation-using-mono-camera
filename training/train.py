import torch
from torch.utils.data import DataLoader
import os

from models.zoedepth_wrapper import load_zoedepth, freeze_encoder
from training.silog_loss import SILogLoss
from training.edge_aware_loss import EdgeAwareLoss

def train(
    dataset,
    epochs=10,
    batch_size=4,
    lr=1e-4,
    use_edge_loss=True,
    edge_loss_weight=0.3,
    checkpoint_dir="checkpoints",
    device="cuda",
    resume_from=None,
):
    os.makedirs(checkpoint_dir, exist_ok=True)

    model = load_zoedepth(device=device)
    freeze_encoder(model)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )

    silog = SILogLoss()
    edge_loss_fn = EdgeAwareLoss() if use_edge_loss else None

    start_epoch = 0
    if resume_from is not None and os.path.exists(resume_from):
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, batch in enumerate(loader):
            if isinstance(batch, dict):
                rgb = batch["image"]
                depth = batch["depth"]
                mask = batch["mask"]
            else:
                rgb, depth, mask = batch

            rgb, depth, mask = rgb.to(device), depth.to(device), mask.to(device)

            optimizer.zero_grad()
            pred = model(rgb)["metric_depth"]  # verify this key against actual model output in Colab

            loss = silog(pred, depth, mask)
            if use_edge_loss:
                loss = loss + edge_loss_weight * edge_loss_fn(pred, depth, rgb, mask)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 20 == 0:
                print(f"Epoch {epoch} | Batch {batch_idx} | Loss: {loss.item():.4f}")

        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch} finished. Avg loss: {avg_loss:.4f}")

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": avg_loss,
        }
        torch.save(checkpoint, os.path.join(checkpoint_dir, f"epoch_{epoch}.pth"))
        torch.save(checkpoint, os.path.join(checkpoint_dir, "latest.pth"))  # always overwrite — easy resume point

    return model