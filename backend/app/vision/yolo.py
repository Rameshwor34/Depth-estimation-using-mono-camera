"""YOLO model loading and image detection helpers."""

import base64
import io
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def get_model() -> Any:
    """Load a configured local YOLO weights file once per process.

    Requiring local weights avoids implicit model downloads when the API starts
    or receives its first inference request.
    """
    configured_path = os.getenv(
        "YOLO_MODEL",
        str(PROJECT_ROOT / "backend" / "weights" / "yolo" / "yolov8n.pt"),
    )
    model_path = Path(configured_path).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"YOLO weights were not found at '{model_path}'. Set YOLO_MODEL "
            "to a local weights file."
        )

    from ultralytics import YOLO

    return YOLO(str(model_path))


def detect_image(image: Image.Image) -> tuple[str, list[dict[str, Any]]]:
    """Run YOLO and return a base64 annotated image plus readable detections."""
    result = get_model()(image, verbose=False)[0]
    annotated = Image.fromarray(result.plot()[:, :, ::-1])
    output = io.BytesIO()
    annotated.save(output, format="JPEG", quality=90)
    image_base64 = base64.b64encode(output.getvalue()).decode("ascii")

    names = result.names
    detections = []
    for box, confidence, class_id in zip(
        result.boxes.xyxy.tolist(),
        result.boxes.conf.tolist(),
        result.boxes.cls.tolist(),
    ):
        class_index = int(class_id)
        detections.append(
            {
                "label": names[class_index],
                "confidence": round(float(confidence), 4),
                "box": [round(float(value), 2) for value in box],
            }
        )
    return image_base64, detections
