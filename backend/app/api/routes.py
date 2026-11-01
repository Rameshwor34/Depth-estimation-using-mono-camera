"""HTTP endpoints for uploading images and running YOLO detection."""

import io
import base64
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from PIL import Image

from app.core.config import ALLOWED_IMAGE_TYPES, MAX_UPLOAD_BYTES, OUTPUTS_2D_DIR, UPLOADS_DIR
from app.core.exceptions import InvalidUploadError
from app.models.schemas import DetectionResult
from app.vision.yolo import detect_image

router = APIRouter(prefix="/api", tags=["analysis"])

def _validate_upload(file: UploadFile, data: bytes) -> None:
    """Reject unsupported, empty, or oversized image uploads."""
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise InvalidUploadError("Only JPEG and PNG images are supported.")
    if not data:
        raise InvalidUploadError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise InvalidUploadError(f"Upload exceeds the {MAX_UPLOAD_BYTES} byte limit.")

@router.post("/analyze", response_model=DetectionResult)
async def analyze_image(file: UploadFile = File(...)) -> DetectionResult:
    """Save an uploaded image, run YOLO, and return annotated detections."""
    data = await file.read()
    try:
        _validate_upload(file, data)
        filename = Path(file.filename or "image.jpg").name
        upload_path = UPLOADS_DIR / filename
        if not upload_path.exists():
            upload_path.write_bytes(data)
        with Image.open(io.BytesIO(data)) as image:
            image_base64, detections = detect_image(image.convert("RGB"))
        output_path = OUTPUTS_2D_DIR / f"{upload_path.stem}_annotated.jpg"
        output_path.write_bytes(base64.b64decode(image_base64))
        return DetectionResult(
            filename=filename,
            annotated_image=image_base64,
            detections=detections,
        )
    except InvalidUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"YOLO processing failed: {exc}") from exc