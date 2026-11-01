
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import pytest
from PIL import ExifTags, Image

from exif_extractor import (
    ExifExtractionError,
    decode_exif_user_comment,
    decode_gps_coordinate,
    extract_exif,
    extract_gps,
    normalize_value,
    save_metadata_json,
)


class FakeExifWithGPS:
    """Minimal stand-in for Pillow's EXIF object."""

    def __init__(self, gps_ifd: dict) -> None:
        self.gps_ifd = gps_ifd

    def get_ifd(self, ifd_id: int) -> dict:
        if ifd_id == ExifTags.IFD.GPSInfo:
            return self.gps_ifd
        return {}


def test_extract_image_without_exif(tmp_path: Path) -> None:
    image_path = tmp_path / "plain.png"
    Image.new("RGB", (64, 32), color="white").save(image_path)

    metadata = extract_exif(image_path)

    assert metadata["status"] == "success"
    assert metadata["source"]["format"] == "PNG"
    assert metadata["source"]["width"] == 64
    assert metadata["source"]["height"] == 32
    assert metadata["summary"]["exif_present"] is False
    assert metadata["gps"] is None
    assert metadata["summary"]["gps_present"] is False
    assert metadata["warnings"]


def test_extract_known_exif_tags(tmp_path: Path) -> None:
    image_path = tmp_path / "camera.jpg"

    image = Image.new("RGB", (80, 60), color="blue")
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "Example Camera Company"
    exif[ExifTags.Base.Model] = "Test Model"
    exif[ExifTags.Base.Orientation] = 1
    image.save(image_path, exif=exif)

    metadata = extract_exif(image_path)

    assert metadata["exif"]["Make"] == "Example Camera Company"
    assert metadata["exif"]["Model"] == "Test Model"
    assert metadata["important_fields"]["Orientation"] == 1
    assert metadata["summary"]["exif_present"] is True
    assert metadata["summary"]["exif_tag_count"] >= 3


def test_extract_nested_exif_datetime_original(tmp_path: Path) -> None:
    """Extract capture time from the nested EXIF IFD."""
    image_path = tmp_path / "nested_exif.jpg"

    image = Image.new("RGB", (640, 480), color="white")
    exif = Image.Exif()
    exif[271] = "TestCamera"
    exif[34665] = {
        36867: "2026:10:23 12:00:00",
    }
    image.save(image_path, format="JPEG", exif=exif)

    result = extract_exif(image_path)

    assert result["status"] == "success"
    assert result["exif"]["Make"] == "TestCamera"
    assert result["exif"]["DateTimeOriginal"] == "2026:10:23 12:00:00"
    assert result["important_fields"]["Make"] == "TestCamera"
    assert (
        result["important_fields"]["DateTimeOriginal"]
        == "2026:10:23 12:00:00"
    )


def test_missing_input_file_raises_clear_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.jpg"

    with pytest.raises(ExifExtractionError, match="does not exist"):
        extract_exif(missing_path)


def test_corrupted_image_raises_clear_error(tmp_path: Path) -> None:
    corrupted_path = tmp_path / "corrupted.jpg"
    corrupted_path.write_bytes(b"this is not a valid image")

    with pytest.raises(ExifExtractionError, match="Unable to read"):
        extract_exif(corrupted_path)


@pytest.mark.parametrize(
    ("coordinate", "reference", "expected"),
    [
        ((Fraction(27), Fraction(42), Fraction(0)), "N", 27.7),
        ((Fraction(27), Fraction(42), Fraction(0)), "S", -27.7),
        (
            (Fraction(85), Fraction(19), Fraction(26)),
            "E",
            85 + 19 / 60 + 26 / 3600,
        ),
        (
            (Fraction(85), Fraction(19), Fraction(26)),
            "W",
            -(85 + 19 / 60 + 26 / 3600),
        ),
    ],
)
def test_gps_coordinate_conversion(
    coordinate: tuple[Fraction, Fraction, Fraction],
    reference: str,
    expected: float,
) -> None:
    actual = decode_gps_coordinate(coordinate, reference)
    assert actual == pytest.approx(expected)


def test_invalid_gps_reference_returns_none() -> None:
    coordinate = (Fraction(27), Fraction(42), Fraction(0))

    assert decode_gps_coordinate(coordinate, "?") is None


def test_extract_gps_decodes_coordinates_and_altitude() -> None:
    """Decode GPS coordinates and a below-sea-level altitude."""
    gps_ifd = {
        1: "S",             # GPSLatitudeRef
        2: (27, 42, 0),     # GPSLatitude: 27Â°42'00"
        3: "W",             # GPSLongitudeRef
        4: (85, 19, 0),     # GPSLongitude: 85Â°19'00"
        5: 1,               # GPSAltitudeRef: below sea level
        6: 123.0,           # GPSAltitude
    }

    result = extract_gps(FakeExifWithGPS(gps_ifd))

    assert result is not None
    assert result["latitude_decimal_degrees"] == pytest.approx(-27.7)
    assert result["longitude_decimal_degrees"] == pytest.approx(
        -(85 + 19 / 60)
    )
    assert result["altitude_meters"] == pytest.approx(-123.0)


def test_extract_gps_returns_none_when_gps_ifd_is_empty() -> None:
    assert extract_gps(FakeExifWithGPS({})) is None


def test_extract_gps_handles_missing_coordinate_fields() -> None:
    """An incomplete GPS IFD should not crash extraction."""
    gps_ifd = {
        1: "N",
        3: "E",
    }

    result = extract_gps(FakeExifWithGPS(gps_ifd))

    assert result is not None
    assert result.get("latitude_decimal_degrees") is None
    assert result.get("longitude_decimal_degrees") is None


def test_json_output_is_valid_and_creates_directory(
    tmp_path: Path,
) -> None:
    metadata = {
        "schema_version": "1.0",
        "status": "success",
        "source": {"filename": "example.png"},
        "exif": {"Make": "Test"},
        "gps": None,
    }
    output_path = tmp_path / "nested" / "metadata.json"

    save_metadata_json(metadata, output_path)

    assert output_path.is_file()

    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded == metadata


def test_rational_values_are_json_compatible() -> None:
    normalized = normalize_value(Fraction(1, 125))

    assert normalized == {
        "numerator": 1,
        "denominator": 125,
        "value": pytest.approx(1 / 125),
    }


def test_zero_denominator_rational_is_handled() -> None:
    class ZeroDenominator:
        numerator = 1
        denominator = 0

    normalized = normalize_value(ZeroDenominator())

    assert normalized["numerator"] == 1
    assert normalized["denominator"] == 0
    assert normalized["value"] is None


def test_cli_success_creates_default_json_output(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "cli_image.png"
    Image.new("RGB", (32, 24), color="white").save(image_path)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.exif_extractor",
            "--input",
            str(image_path),
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )

    expected_output = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "exif"
        / "cli_image.json"
    )

    try:
        assert result.returncode == 0, result.stderr
        assert expected_output.is_file()

        metadata = json.loads(
            expected_output.read_text(encoding="utf-8")
        )
        assert metadata["status"] == "success"
        assert metadata["source"]["width"] == 32
        assert metadata["source"]["height"] == 24
    finally:
        # Avoid leaving generated test artifacts in the repository.
        expected_output.unlink(missing_ok=True)


def test_cli_success_supports_custom_output_path(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "custom_image.png"
    output_path = tmp_path / "custom_output" / "metadata.json"

    Image.new("RGB", (40, 20), color="blue").save(image_path)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.exif_extractor",
            "--input",
            str(image_path),
            "--output",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output_path.is_file()

    metadata = json.loads(output_path.read_text(encoding="utf-8"))
    assert metadata["status"] == "success"
    assert metadata["source"]["filename"] == image_path.name


def test_cli_missing_input_returns_nonzero_exit_code(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing_image.jpg"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.exif_extractor",
            "--input",
            str(missing_path),
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )

    assert result.returncode != 0
    assert "does not exist" in result.stderr


def test_cli_corrupted_image_returns_nonzero_exit_code(
    tmp_path: Path,
) -> None:
    corrupted_path = tmp_path / "corrupted_image.jpg"
    corrupted_path.write_bytes(b"not a valid image")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.exif_extractor",
            "--input",
            str(corrupted_path),
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )

    assert result.returncode != 0
    assert (
        "Unable to read" in result.stderr
        or "Unable to read" in result.stdout
    )

@pytest.mark.parametrize(
    ("coordinate", "reference", "expected"),
    [
        ((90, 0, 0), "N", 90.0),
        ((90, 0, 0), "S", -90.0),
        ((180, 0, 0), "E", 180.0),
        ((180, 0, 0), "W", -180.0),
    ],
)
def test_gps_coordinate_accepts_valid_boundaries(
    coordinate: tuple[int, int, int],
    reference: str,
    expected: float,
) -> None:
    assert decode_gps_coordinate(coordinate, reference) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("coordinate", "reference"),
    [
        ((90, 1, 0), "N"),
        ((90, 0, 1), "S"),
        ((180, 1, 0), "E"),
        ((180, 0, 1), "W"),
        ((10, -1, 0), "N"),
        ((10, 0, -1), "E"),
    ],
)
def test_gps_coordinate_rejects_out_of_range_or_invalid_dms(
    coordinate: tuple[int, int, int],
    reference: str,
) -> None:
    assert decode_gps_coordinate(coordinate, reference) is None


def test_extract_gps_does_not_assume_missing_altitude_reference() -> None:
    gps_ifd = {6: 123.0}
    result = extract_gps(FakeExifWithGPS(gps_ifd))
    assert result is not None
    assert result["altitude_meters"] is None


def test_extract_gps_accepts_byte_altitude_reference() -> None:
    gps_ifd = {5: b"\x01", 6: 123.0}
    result = extract_gps(FakeExifWithGPS(gps_ifd))
    assert result is not None
    assert result["altitude_meters"] == pytest.approx(-123.0)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"ASCII\x00\x00\x00hello\x00", "hello"),
        (b"UNICODE\x00" + "camera note".encode("utf-16-le"), "camera note"),
        (b"ordinary UTF-8 comment", "ordinary UTF-8 comment"),
    ],
)
def test_decode_exif_user_comment(raw: bytes, expected: str) -> None:
    assert decode_exif_user_comment(raw) == expected


def test_save_metadata_json_reports_output_path_is_directory(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "output.json"
    output_path.mkdir()
    with pytest.raises(ExifExtractionError, match="Unable to write JSON output"):
        save_metadata_json({"status": "success"}, output_path)

