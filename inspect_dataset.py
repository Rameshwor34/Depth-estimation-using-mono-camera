"""
Run this FIRST. It just inspects your dataset — no processing yet.
Tells you exactly how the CSV and depth images are structured so we
can write the real preprocessing script correctly.
"""

import pandas as pd
import numpy as np
from PIL import Image
import os

DATA_ROOT = "./nyu_data/data"   # change this to wherever nyu2_train / nyu2_test / csv files live

# ---- 1. Look at the CSV structure ----
train_csv = pd.read_csv(os.path.join(DATA_ROOT, "nyu2_train.csv"), header=None)
test_csv = pd.read_csv(os.path.join(DATA_ROOT, "nyu2_test.csv"), header=None)

print("=== TRAIN CSV ===")
print("Shape:", train_csv.shape)
print(train_csv.head())

print("\n=== TEST CSV ===")
print("Shape:", test_csv.shape)
print(test_csv.head())

IMAGE_DIR = "./nyu_data/"

# ---- 2. Load one RGB + depth pair using the first CSV row ----
rgb_path = os.path.join(IMAGE_DIR, train_csv.iloc[0, 0])
depth_path = os.path.join(IMAGE_DIR, train_csv.iloc[0, 1])

print("\nSample RGB path:", rgb_path)
print("Sample depth path:", depth_path)

rgb = Image.open(rgb_path)
depth = Image.open(depth_path)

print("\nRGB size:", rgb.size, "| mode:", rgb.mode)
print("Depth size:", depth.size, "| mode:", depth.mode)

depth_arr = np.array(depth)
print("Depth array dtype:", depth_arr.dtype)
print("Depth min/max raw values:", depth_arr.min(), depth_arr.max())