"""Centralized backend configuration and local storage paths."""

import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.getenv("DATA_ROOT", BACKEND_ROOT / "data")).resolve()
UPLOADS_DIR = DATA_ROOT / "uploads"
OUTPUTS_2D_DIR = DATA_ROOT / "outputs_2d"
OUTPUTS_3D_DIR = DATA_ROOT / "outputs_3d"
TEMP_DIR = DATA_ROOT / "temp"
try:
    MAX_UPLOAD_BYTES = int(
        os.getenv("MAX_UPLOAD_BYTES", 100 * 1024 * 1024)
    )
except ValueError as exc:
    raise ValueError(
        "MAX_UPLOAD_BYTES must be a positive integer."
    ) from exc

if MAX_UPLOAD_BYTES <= 0:
    raise ValueError("MAX_UPLOAD_BYTES must be a positive integer.")
MULTIPART_OVERHEAD_BYTES = 64 * 1024
MAX_REQUEST_BODY_BYTES = MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png"}


def ensure_storage_directories() -> None:
    """Create local runtime directories when the API starts."""
    for directory in (UPLOADS_DIR, OUTPUTS_2D_DIR, OUTPUTS_3D_DIR, TEMP_DIR):
        directory.mkdir(parents=True, exist_ok=True)
