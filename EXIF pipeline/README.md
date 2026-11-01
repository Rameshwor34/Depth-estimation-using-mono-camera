# EXIF Metadata Extraction Pipeline

A Python-based EXIF metadata extraction utility designed to extract, normalize, validate, and serialize image metadata into structured JSON.

## Features

- Extracts standard EXIF metadata from supported image files.
- Handles nested EXIF fields, including `DateTimeOriginal`.
- Extracts GPS coordinates and converts Degrees-Minutes-Seconds (DMS) into decimal degrees.
- Supports GPS latitude, longitude, altitude, and directional references.
- Normalizes rational and other EXIF values into JSON-compatible representations.
- Decodes EXIF UserComment fields, including ASCII and Unicode encodings.
- Handles missing EXIF metadata, corrupted images, and invalid GPS values.
- Supports custom JSON output locations through the command-line interface.

## Project Structure

```text
EXIF pipeline/
â”œâ”€â”€ README.md
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ __init__.py
â”‚   â””â”€â”€ exif_extractor.py
â””â”€â”€ tests/
    â”œâ”€â”€ __init__.py
    â””â”€â”€ test_exif_extractor.py
```

## Requirements

- Python 3.13+
- Pillow
- pytest (for testing)

Install dependencies:

```powershell
python -m pip install Pillow pytest
```

## Usage

Run the extractor from the repository root:

```powershell
python "EXIF pipeline\src\exif_extractor.py" --help
```

Extract metadata from an image:

```powershell
python "EXIF pipeline\src\exif_extractor.py" --input "path\to\image.jpg"
```

Specify a custom output location:

```powershell
python "EXIF pipeline\src\exif_extractor.py" --input "path\to\image.jpg" --output "outputs\exif\metadata.json"
```

The extractor serializes the extracted metadata into JSON.

## GPS Processing

GPS coordinates are converted from their EXIF Degrees-Minutes-Seconds representation into decimal degrees.

The implementation handles:
- North, South, East, and West references.
- Valid geographic coordinate boundaries.
- Invalid or incomplete GPS fields.
- GPS altitude and altitude reference.
- Missing GPS metadata.

## Error Handling

The pipeline includes handling for:
- Missing input files.
- Corrupted or unsupported image files.
- Images without EXIF metadata.
- Invalid GPS references and coordinate values.
- Invalid JSON output destinations.

## Testing

Run the test suite from the repository root:

```powershell
Push-Location "EXIF pipeline"
$env:PYTHONPATH = (Join-Path (Get-Location) "src")
python -m pytest tests -v
Pop-Location
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
```

### Validation Results

Latest verified test run:

- **36 tests passed**
- **0 failures**
- Runtime: 0.81 seconds
- Environment: Windows, Python 3.14.5, pytest 9.2.0

The test suite covers EXIF extraction, GPS conversion and validation, JSON serialization, UserComment decoding, CLI behavior, and error handling.

## Privacy Considerations

EXIF metadata can contain sensitive information, including GPS coordinates, timestamps, and camera identifiers.

Avoid publishing unredacted metadata or original images containing private location information without appropriate authorization.

## Limitations

- Extraction depends on metadata being present in the source image.
- Metadata availability and supported fields vary by image format and camera.
- Images without EXIF metadata cannot provide information that was never recorded.


