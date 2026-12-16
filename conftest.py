"""Repository-wide pytest setup.

Makes ``python -m pytest backend/tests frontend/tests "EXIF pipeline/tests"`` work
from the repository root without setting PYTHONPATH, and registers the
``panoramas`` marker for tests that need the local panoramas_8k folder.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
for extra in (ROOT / "backend", ROOT / "EXIF pipeline" / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))


def panorama_dir() -> Path | None:
    """Return the panoramas_8k folder if present (DEPTHROOM_PANORAMA_DIR wins)."""
    env = os.getenv("DEPTHROOM_PANORAMA_DIR")
    candidates = [Path(env)] if env else []
    candidates += [Path.home() / "Desktop" / "panoramas_8k", ROOT / "panoramas_8k",
                   ROOT / "data" / "panoramas_8k"]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.jpg")):
            return candidate
    return None


def pytest_configure(config: pytest.Config) -> None:
    # Existing tests exercise the standard pipeline; HiFi tests opt in explicitly.
    os.environ.setdefault("DEPTHROOM_QUALITY", "standard")
    config.addinivalue_line(
        "markers", "panoramas: needs the local panoramas_8k folder; skipped when absent"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if panorama_dir() is not None:
        return
    skip = pytest.mark.skip(reason="panoramas_8k folder not found (set DEPTHROOM_PANORAMA_DIR)")
    for item in items:
        if "panoramas" in item.keywords:
            item.add_marker(skip)
