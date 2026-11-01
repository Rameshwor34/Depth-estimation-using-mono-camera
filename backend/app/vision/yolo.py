"""YOLO model loading and image detection helpers."""

import base64
import io
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.yolo_wrapper import load_yolo, predict_yolo


@lru_cache(maxsize=1)
def get_model() -> Any:
    """Load the configured YOLO model once and reuse it for later requests."""
    return load_yolo(os.getenv("YOLO_MODEL", "yolo26n.pt"))


def detect_image(image: Image.Image) -> tuple[str, list[dict[str, Any]]]:
    """Run YOLO and return a base64 annotated image plus readable detections."""
    result = predict_yolo(get_model(), image)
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
