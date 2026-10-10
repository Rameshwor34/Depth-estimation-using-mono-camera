from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def find_weights(project_root: Path) -> Path | None:
    candidates = sorted(
        path
        for path in project_root.rglob("*.pt")
        if "venv" not in path.parts
        and any(token in path.stem.lower() for token in ("yolo", "seg"))
    )
    return candidates[0] if candidates else None


def load_detector(project_root: Path, device: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is required. Install dependencies with: "
            "pip install -r requirements.txt"
        ) from exc

    weights = find_weights(project_root)
    weight_source = str(weights) if weights else "yolov8m-seg.pt"
    detector = YOLO(weight_source)
    detector.to(device)
    return detector


def detect(detector: Any, image: Image.Image, device: str) -> list[dict[str, Any]]:
    results = detector.predict(source=np.asarray(image), device=device, verbose=False)
    if not results:
        raise RuntimeError("YOLO returned no result for the image.")

    result = results[0]
    if result.boxes is None:
        return []

    names = result.names
    boxes = result.boxes.xyxy.detach().cpu().numpy()
    confidences = result.boxes.conf.detach().cpu().numpy()
    class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
    masks = None
    if result.masks is not None:
        masks = result.masks.data.detach().cpu().numpy()

    detections = []
    for index, box in enumerate(boxes):
        if masks is not None and index < len(masks):
            mask = masks[index] > 0.5
            if mask.shape != (image.height, image.width):
                from PIL import Image as PILImage

                mask = np.asarray(
                    PILImage.fromarray(mask.astype(np.uint8)).resize(
                        (image.width, image.height), PILImage.Resampling.NEAREST
                    ),
                    dtype=bool,
                )
        else:
            mask = np.zeros((image.height, image.width), dtype=bool)
            x1, y1, x2, y2 = np.round(box).astype(int)
            mask[max(0, y1) : min(image.height, y2), max(0, x1) : min(image.width, x2)] = True

        detections.append(
            {
                "class": names[int(class_ids[index])],
                "confidence": float(confidences[index]),
                "box": box.astype(float),
                "mask": mask,
            }
        )
    return detections
