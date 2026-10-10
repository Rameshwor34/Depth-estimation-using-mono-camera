import argparse
import csv
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

import config
from config import scaled_intrinsics
from depth import load_model, predict_depth
from detect import detect, load_detector
from measure import measure_detection
from visualize import save_annotated, save_depth_visualization


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_COLUMNS = [
    "image",
    "class",
    "confidence",
    "distance_m",
    "width_m",
    "height_m",
    "depth_m",
    "bbox_width_m",
    "bbox_height_m",
]

# INPUT_PATH = Path(__file__).resolve().parent / "testImage.png"
INPUT_PATH = Path(__file__).resolve().parent / "real-world.png"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate object sizes from one RGB image.")
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help=f"Image path or image folder (default: {INPUT_PATH}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: outputs/ beside the input image or folder).",
    )
    parser.add_argument("--fx", type=float, default=config.DEFAULT_FX)
    parser.add_argument("--fy", type=float, default=config.DEFAULT_FY)
    parser.add_argument("--cx", type=float, default=config.DEFAULT_CX)
    parser.add_argument("--cy", type=float, default=config.DEFAULT_CY)
    return parser.parse_args()


def input_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        images = sorted(
            path for path in input_path.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            raise FileNotFoundError(f"No supported images found in {input_path}.")
        return images
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def output_directory(input_path: Path, requested_output: Path | None) -> Path:
    if requested_output is not None:
        return requested_output
    return input_path.parent / "outputs"


def print_table(rows: list[dict]) -> None:
    columns = ["class", "confidence", "distance_m", "width_m", "height_m", "depth_m",
               "bbox_width_m", "bbox_height_m"]
    print("\n" + " | ".join(columns))
    print("-" * 125)
    for row in rows:
        print(" | ".join(
            f"{row[column]:.3f}" if column != "class" else str(row[column])
            for column in columns
        ))


def main() -> None:
    args = parse_args()
    images = input_images(args.input)
    output_dir = output_directory(args.input, args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving outputs to: {output_dir.resolve()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    depth_model = load_model(device)
    detector = load_detector(Path(__file__).resolve().parents[1], device)
    all_rows = []

    for image_path in images:
        print(f"\nProcessing {image_path}")
        image = Image.open(image_path).convert("RGB")
        depth = predict_depth(depth_model, image, device, config.scale_factor)
        intrinsics = scaled_intrinsics(
            image.width, image.height, args.fx, args.fy, args.cx, args.cy
        )
        detections = detect(detector, image, device)
        measurements = []
        rows = []
        for detection in detections:
            measured = measure_detection(detection, depth, intrinsics)
            if measured is None:
                print(
                    f"Skipping {detection['class']} ({detection['confidence']:.2f}): "
                    "fewer than 200 valid depth pixels."
                )
                continue
            measurements.append(measured)
            rows.append({key: measured[key] for key in CSV_COLUMNS[1:]})
            all_rows.append({"image": image_path.name, **rows[-1]})

        print_table(rows)
        stem = image_path.stem
        save_annotated(image, measurements, output_dir / f"{stem}_annotated.png")
        save_depth_visualization(image, depth, output_dir / f"{stem}_depth.png")

    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    by_class = defaultdict(list)
    for row in all_rows:
        by_class[row["class"]].append(row)
    print(f"\nProcessed {len(images)} image(s) and {len(all_rows)} object(s).")
    for class_name, rows in sorted(by_class.items()):
        average = {
            key: sum(row[key] for row in rows) / len(rows)
            for key in ("distance_m", "width_m", "height_m", "depth_m")
        }
        print(
            f"{class_name}: n={len(rows)}, distance={average['distance_m']:.3f} m, "
            f"size={average['width_m']:.3f} x {average['height_m']:.3f} x "
            f"{average['depth_m']:.3f} m"
        )


if __name__ == "__main__":
    main()
