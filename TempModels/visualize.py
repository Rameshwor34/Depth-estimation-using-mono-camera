from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def save_annotated(image: Image.Image, measurements: list[dict[str, Any]], path: Path) -> None:
    output = image.convert("RGBA")
    overlay = Image.new("RGBA", output.size, (0, 0, 0, 0))
    overlay_pixels = np.asarray(overlay).copy()
    for item in measurements:
        overlay_pixels[item["mask"]] = (255, 80, 0, 75)
    overlay = Image.fromarray(overlay_pixels, mode="RGBA")
    output = Image.alpha_composite(output, overlay)
    draw = ImageDraw.Draw(output)
    for item in measurements:
        x1, y1, x2, y2 = item["box"]
        draw.rectangle((x1, y1, x2, y2), outline="yellow", width=2)
        label = (
            f'{item["class"]} {item["confidence"]:.2f} '
            f'{item["width_m"]:.2f}w x {item["height_m"]:.2f}h m '
            f'@ {item["distance_m"]:.1f}m'
        )
        draw.text((x1 + 3, max(0, y1 - 16)), label, fill="yellow")
    output.convert("RGB").save(path)


def save_depth_visualization(image: Image.Image, depth: np.ndarray, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(image)
    axes[0].set_title("RGB")
    axes[1].imshow(depth, cmap="plasma")
    axes[1].set_title("ZoeDepth metric depth (m)")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
