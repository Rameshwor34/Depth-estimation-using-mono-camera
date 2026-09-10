"""
NYU (CSV-paired, jpg/png) -> ZoeDepth ready pipeline
Run this file top to bottom. Each STEP prints a check so you know it worked.
"""

import os
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")   # non-GUI backend — just writes PNG files, no Tkinter needed
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
DATA_ROOT = "./nyu_data"          # folder containing nyu2_train.csv, nyu2_test.csv, nyu2_train/, nyu2_test/
TRAIN_CSV = os.path.join(DATA_ROOT, "data/nyu2_train.csv")
TEST_CSV = os.path.join(DATA_ROOT, "data/nyu2_test.csv")

TARGET_H, TARGET_W = 384, 512      # ZoeDepth NYU config input size
MIN_DEPTH, MAX_DEPTH = 1e-3, 10.0  # ZoeDepth NYU clip range
DEPTH_SCALE = 10.0                 # confirmed: depth_m = pixel_value / 255.0 * DEPTH_SCALE

BATCH_SIZE = 8
SEED = 42
VAL_FRACTION = 0.1                 # carve validation out of train, grouped by scene

random.seed(SEED)


# ============================================================
# STEP 1 — Load CSVs and build scene-grouped train/val split
# ============================================================
def build_splits(train_csv, val_fraction=VAL_FRACTION):
    df = pd.read_csv(train_csv, header=None, names=["rgb", "depth"])

    # scene name = the folder right before the filename, e.g. living_room_0038_out
    df["scene"] = df["rgb"].apply(lambda p: p.split("/")[-2])

    scenes = df["scene"].unique().tolist()
    random.shuffle(scenes)

    n_val_scenes = max(1, int(len(scenes) * val_fraction))
    val_scenes = set(scenes[:n_val_scenes])

    train_df = df[~df["scene"].isin(val_scenes)].reset_index(drop=True)
    val_df = df[df["scene"].isin(val_scenes)].reset_index(drop=True)

    print(f"[STEP 1] Total train scenes: {len(scenes)} | val scenes carved out: {n_val_scenes}")
    print(f"[STEP 1] Train pairs: {len(train_df)} | Val pairs: {len(val_df)}")
    return train_df, val_df


# ============================================================
# STEP 2 — Confirm depth scaling formula on a real sample
# ============================================================
def verify_depth_scale(df, data_root):
    row = df.iloc[0]
    depth_path = os.path.join(data_root, row["depth"])
    depth_raw = np.array(Image.open(depth_path), dtype=np.float32)
    depth_m = (depth_raw / 255.0) * DEPTH_SCALE

    print("[STEP 2] Raw pixel range:", depth_raw.min(), "-", depth_raw.max())
    print("[STEP 2] Converted depth range (m):", depth_m.min(), "-", depth_m.max())
    print("[STEP 2] If this looks like ~0.5m-10m, the scale formula is correct.")


# ============================================================
# STEP 3 — Helper functions
# ============================================================
def get_valid_mask(depth, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    return (depth > min_depth) & (depth < max_depth) & (~np.isnan(depth))


def resize_pair(rgb_img, depth_m, target_h=TARGET_H, target_w=TARGET_W):
    rgb_resized = rgb_img.resize((target_w, target_h), Image.BILINEAR)

    depth_t = torch.from_numpy(depth_m).unsqueeze(0).unsqueeze(0).float()
    depth_resized = F.interpolate(depth_t, size=(target_h, target_w), mode="nearest")

    return rgb_resized, depth_resized.squeeze(0).squeeze(0)  # (H, W)


def joint_transform(rgb_img, depth_t):
    if random.random() > 0.5:
        rgb_img = TF.hflip(rgb_img)
        depth_t = TF.hflip(depth_t.unsqueeze(0)).squeeze(0)
    return rgb_img, depth_t


# ============================================================
# STEP 4 — Dataset class (reads directly from CSV rows)
# ============================================================
class NYUCSVDataset(Dataset):
    def __init__(self, df, data_root, target_h=TARGET_H, target_w=TARGET_W, augment=False):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.target_h = target_h
        self.target_w = target_w
        self.augment = augment
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rgb_path = os.path.join(self.data_root, row["rgb"])
        depth_path = os.path.join(self.data_root, row["depth"])

        rgb = Image.open(rgb_path).convert("RGB")
        depth_raw = np.array(Image.open(depth_path), dtype=np.float32)
        depth_m = (depth_raw / 255.0) * DEPTH_SCALE   # confirmed scaling formula

        rgb, depth_t = resize_pair(rgb, depth_m, self.target_h, self.target_w)

        if self.augment:
            rgb, depth_t = joint_transform(rgb, depth_t)

        rgb_t = T.ToTensor()(rgb)
        rgb_t = self.normalize(rgb_t)

        mask = get_valid_mask(depth_t.numpy())

        return {
            "image": rgb_t,
            "depth": depth_t.unsqueeze(0),
            "mask": torch.from_numpy(mask).unsqueeze(0),
        }


# ============================================================
# STEP 5 — Build DataLoaders
# ============================================================
def build_dataloaders(train_df, val_df, test_csv, data_root, batch_size=BATCH_SIZE):
    test_df = pd.read_csv(test_csv, header=None, names=["rgb", "depth"])

    train_ds = NYUCSVDataset(train_df, data_root, augment=True)
    val_ds = NYUCSVDataset(val_df, data_root, augment=False)
    test_ds = NYUCSVDataset(test_df, data_root, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"[STEP 5] DataLoaders ready — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")
    return train_loader, val_loader, test_loader


# ============================================================
# STEP 6 — Final visual + shape check
# ============================================================
def final_check(train_loader):
    batch = next(iter(train_loader))
    rgb, depth, mask = batch["image"][0], batch["depth"][0], batch["mask"][0]

    print("[STEP 6] image batch shape:", batch["image"].shape)
    print("[STEP 6] depth batch shape:", batch["depth"].shape)
    print("[STEP 6] mask batch shape:", batch["mask"].shape)
    print("[STEP 6] depth min/max in batch:", depth.min().item(), depth.max().item())

    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    rgb_vis = (rgb * std + mean).clamp(0, 1)

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(rgb_vis.permute(1, 2, 0)); ax[0].set_title("RGB")
    ax[1].imshow(depth.squeeze(), cmap="plasma"); ax[1].set_title("Depth (m)")
    ax[2].imshow(mask.squeeze(), cmap="gray"); ax[2].set_title("Valid Mask")
    plt.savefig("pipeline_check.png")
    plt.close()
    print("[STEP 6] Saved pipeline_check.png — open it and confirm all 3 panels align.")


# ============================================================
# RUN EVERYTHING
# ============================================================
if __name__ == "__main__":
    train_df, val_df = build_splits(TRAIN_CSV)
    verify_depth_scale(train_df, DATA_ROOT)
    train_loader, val_loader, test_loader = build_dataloaders(train_df, val_df, TEST_CSV, DATA_ROOT)
    final_check(train_loader)

    print("\n✅ Preprocessing complete. Data is ready to feed into ZoeDepth.")