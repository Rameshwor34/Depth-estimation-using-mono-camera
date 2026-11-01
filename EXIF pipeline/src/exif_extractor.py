
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, UnidentifiedImageError


SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT_DIR = Path("outputs") / "exif"

# Standard EXIF fields that are particularly useful to downstream consumers.
IMPORTANT_EXIF_TAGS = (
    "Make",
    "Model",
    "Software",
    "DateTime",
    "DateTimeOriginal",
    "DateTimeDigitized",
    "OffsetTime",
    "OffsetTimeOriginal",
    "Orientation",
    "ImageWidth",
    "ImageLength",
    "ColorSpace",
    "LensMake",
    "LensModel",
    "FocalLength",
    "FNumber",
    "ExposureTime",
    "ExposureProgram",
    "ExposureBiasValue",
    "ISOSpeedRatings",
    "Flash",
    "MeteringMode",
    "WhiteBalance",
    "SceneCaptureType",
    "Artist",
    "Copyright",
    "ImageDescription",
    "UserComment",
)


class ExifExtractionError(Exception):
    """Raised when an image cannot be processed by the extractor."""

def decode_exif_user_comment(value: Any) -> Any:
    """Decode common EXIF UserComment encodings on a best-effort basis."""
    if not isinstance(value, bytes):
        return normalize_value(value)

    if value.startswith(b"ASCII\x00\x00\x00"):
        payload = value[8:]
        return payload.decode("ascii", errors="replace").rstrip("\x00")

    if value.startswith(b"UNICODE\x00"):
        payload = value[8:]
        # EXIF Unicode comments are conventionally UCS-2/UTF-16.
        # Try UTF-16 first to honor a byte-order mark, then a conservative
        # big-endian fallback for data without a BOM.
        try:
            return payload.decode("utf-16").rstrip("\x00")
        except UnicodeDecodeError:
            return payload.decode("utf-16-be", errors="replace").rstrip("\x00")

    if value.startswith(b"JIS\x00\x00\x00\x00\x00"):
        payload = value[8:]
        try:
            return payload.decode("shift_jis").rstrip("\x00")
        except UnicodeDecodeError:
            return payload.decode("utf-8", errors="replace").rstrip("\x00")

    return value.decode("utf-8", errors="replace").rstrip("\x00")

def normalize_value(value: Any) -> Any:
    """Convert Pillow EXIF values into JSON-compatible Python values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    # Pillow may expose rational values as Fraction-like objects.
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        numerator = int(value.numerator)
        denominator = int(value.denominator)

        if denominator == 0:
            return {
                "numerator": numerator,
                "denominator": denominator,
                "value": None,
            }

        try:
            numeric_value = numerator / denominator
        except (OverflowError, ZeroDivisionError):
            numeric_value = None

        if numeric_value is not None and not math.isfinite(numeric_value):
            numeric_value = None

        return {
            "numerator": numerator,
            "denominator": denominator,
            "value": numeric_value,
        }

    if isinstance(value, bytes):
        # Preserve readable comments; represent binary data safely otherwise.
        decoded = value.decode("utf-8", errors="replace").rstrip("\x00")
        return decoded

    if isinstance(value, dict):
        return {
            str(key): normalize_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (tuple, list)):
        return [normalize_value(item) for item in value]

    if hasattr(value, "item"):
        # Handles scalar values from compatible numeric libraries without
        # requiring NumPy as a dependency.
        try:
            return normalize_value(value.item())
        except (ValueError, TypeError):
            pass

    return str(value)


def rational_to_float(value: Any) -> float | None:
    """Convert a numeric or rational EXIF value to a finite float."""
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            denominator = float(value.denominator)
            if denominator == 0:
                return None
            result = float(value.numerator) / denominator
        else:
            result = float(value)

        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def decode_gps_coordinate(
    coordinate: Any,
    reference: Any,
) -> float | None:
    """Convert a GPS EXIF coordinate from DMS to signed decimal degrees."""
    if not isinstance(coordinate, (tuple, list)) or len(coordinate) != 3:
        return None

    degrees = rational_to_float(coordinate[0])
    minutes = rational_to_float(coordinate[1])
    seconds = rational_to_float(coordinate[2])

    if degrees is None or minutes is None or seconds is None:
        return None

    if degrees < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        return None

    decimal_degrees = degrees + minutes / 60 + seconds / 3600

    if isinstance(reference, bytes):
        reference = reference.decode("ascii", errors="ignore")

    reference = str(reference).strip().upper()

    if reference in ("S", "W"):
        decimal_degrees = -decimal_degrees
    elif reference not in ("N", "E"):
        return None

    limit = 90 if reference in ("N", "S") else 180
    if abs(decimal_degrees) > limit:
        return None

    return decimal_degrees


def extract_gps(exif: Image.Exif) -> dict[str, Any] | None:
    """Extract readable GPS metadata, returning None if GPS is absent."""
    try:
        raw_gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    except (AttributeError, KeyError, TypeError, ValueError):
        raw_gps = {}

    if not raw_gps:
        return None

    gps: dict[str, Any] = {}
    for tag_id, value in raw_gps.items():
        name = ExifTags.GPSTAGS.get(tag_id, str(tag_id))
        gps[name] = value

    latitude = None
    longitude = None

    if "GPSLatitude" in gps and "GPSLatitudeRef" in gps:
        latitude = decode_gps_coordinate(
            gps["GPSLatitude"],
            gps["GPSLatitudeRef"],
        )

    if "GPSLongitude" in gps and "GPSLongitudeRef" in gps:
        longitude = decode_gps_coordinate(
            gps["GPSLongitude"],
            gps["GPSLongitudeRef"],
        )

    normalized = {
        name: normalize_value(value)
        for name, value in gps.items()
    }

    normalized["latitude_decimal_degrees"] = latitude
    normalized["longitude_decimal_degrees"] = longitude

    altitude = rational_to_float(gps.get("GPSAltitude"))
    if altitude is not None:
        altitude_ref = gps.get("GPSAltitudeRef")

        if isinstance(altitude_ref, bytes) and altitude_ref:
            altitude_ref = altitude_ref[0]

        if isinstance(altitude_ref, (tuple, list)) and altitude_ref:
            altitude_ref = altitude_ref[0]

        if altitude_ref in (0, 1):
            normalized["altitude_meters"] = (
                -altitude if altitude_ref == 1 else altitude
            )
        else:
            normalized["altitude_meters"] = None

    return normalized


def validate_and_inspect_image(image_path: Path) -> dict[str, Any]:
    """Open and validate an image, returning basic image properties."""
    if not image_path.exists():
        raise ExifExtractionError(f"Input file does not exist: {image_path}")

    if not image_path.is_file():
        raise ExifExtractionError(f"Input path is not a file: {image_path}")

    try:
        file_size = image_path.stat().st_size

        with Image.open(image_path) as image:
            image_format = image.format
            width, height = image.size
            mode = image.mode

            # Force decoding so corrupted image data is detected.
            image.load()

            return {
                "filename": image_path.name,
                "format": image_format,
                "width": width,
                "height": height,
                "mode": mode,
                "file_size_bytes": file_size,
                "aspect_ratio": round(width / height, 6) if height else None,
            }

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ExifExtractionError(
            f"Unable to read a valid image from '{image_path}': {exc}"
        ) from exc


def extract_exif(image_path: Path) -> dict[str, Any]:
    """Extract top-level EXIF tags, nested camera tags, and GPS metadata."""
    source = validate_and_inspect_image(image_path)
    warnings: list[str] = []

    try:
        with Image.open(image_path) as image:
            exif = image.getexif()

            raw_tags: dict[str, Any] = {}

            # Main image IFD: camera make, model, orientation, etc.
            for tag_id, value in exif.items():
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                raw_tags[name] = normalize_value(value)

            # EXIF sub-IFD: capture time, exposure, focal length, lens details.
            try:
                exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
            except (AttributeError, KeyError, TypeError, ValueError, OSError):
                exif_ifd = {}

            for tag_id, value in exif_ifd.items():
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                raw_tags[name] = (
                    decode_exif_user_comment(value)
                    if name == "UserComment"
                    else normalize_value(value)
                )

            # GPS is a separate IFD and is decoded independently.
            gps = extract_gps(exif)

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ExifExtractionError(
            f"Unable to extract metadata from '{image_path}': {exc}"
        ) from exc

    if not raw_tags:
        warnings.append("No standard EXIF tags were found.")

    if gps is None:
        warnings.append("No GPS IFD was found.")

    important_fields = {
        field: raw_tags.get(field)
        for field in IMPORTANT_EXIF_TAGS
    }

    if source["format"] not in {"JPEG", "TIFF", "PNG", "WEBP"}:
        warnings.append(
            f"Format '{source['format']}' may have limited EXIF support."
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "success",
        "source": source,
        "exif": raw_tags,
        "important_fields": important_fields,
        "gps": gps,
        "summary": {
            "exif_present": bool(raw_tags),
            "gps_present": gps is not None,
            "exif_tag_count": len(raw_tags),
        },
        "warnings": warnings,
    }


def save_metadata_json(
    metadata: dict[str, Any],
    output_path: Path,
) -> None:
    """Write metadata as UTF-8 JSON, creating the output directory."""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(
                metadata,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

    except (OSError, TypeError, ValueError) as exc:
        raise ExifExtractionError(
            f"Unable to write JSON output '{output_path}': {exc}"
        ) from exc


def default_output_path(image_path: Path) -> Path:
    """Choose a predictable JSON output path based on the input filename."""
    return DEFAULT_OUTPUT_DIR / f"{image_path.stem}.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract available EXIF and GPS metadata from an image "
            "and save the result as JSON."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the input image.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: outputs/exif/<image-stem>.json).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    image_path = args.input
    output_path = args.output or default_output_path(image_path)

    try:
        metadata = extract_exif(image_path)
        save_metadata_json(metadata, output_path)

    except ExifExtractionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Input image: {image_path}")
    print(f"Image format: {metadata['source']['format']}")
    print(
        "Dimensions: "
        f"{metadata['source']['width']} x {metadata['source']['height']}"
    )
    print(f"EXIF tags found: {metadata['summary']['exif_tag_count']}")
    print(f"GPS metadata found: {metadata['summary']['gps_present']}")
    print(f"JSON output: {output_path}")

    for warning in metadata["warnings"]:
        print(f"WARNING: {warning}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
