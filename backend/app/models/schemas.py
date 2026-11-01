"""Pydantic schemas for the YOLO image-detection API."""

from pydantic import BaseModel, Field


class Detection(BaseModel):
    """One object detection returned by YOLO."""

    label: str
    confidence: float = Field(ge=0, le=1)
    box: list[float] = Field(min_length=4, max_length=4)


class DetectionResult(BaseModel):
    """Annotated image and text detections consumed by the frontend."""

    filename: str
    annotated_image: str
    detections: list[Detection]
