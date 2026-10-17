import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

from models.depth_anything_wrapper import load_depth_anything_v2, predict


image_path = "test\\test.jpg"
device = "cpu"

image = Image.open(image_path).convert("RGB")

print("Loading Depth Anything V2...")
model, processor = load_depth_anything_v2(device=device)

print("Predicting depth...")
depth = predict(model, processor, image, device=device)

print(f"Image size (width, height): {image.size}")
print(f"Depth shape (height, width): {depth.shape}")
print(f"Minimum predicted depth: {depth.min():.2f}")
print(f"Maximum predicted depth: {depth.max():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(image)
axes[0].set_title("Original image")
axes[0].axis("off")

depth_plot = axes[1].imshow(depth, cmap="plasma")
axes[1].set_title("Predicted depth")
axes[1].axis("off")

fig.colorbar(depth_plot, ax=axes[1], label="Predicted depth")
fig.tight_layout()
fig.savefig("test\\test_op.png")
plt.close(fig)

print("Saved depth visualization to test\\depth_output.png")