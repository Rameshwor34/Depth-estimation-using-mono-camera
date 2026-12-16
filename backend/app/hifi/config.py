"""Quality levels and environment configuration for the HiFi path."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

QUALITY_LEVELS = ("standard", "high", "ultra")


@dataclass(frozen=True)
class QualitySettings:
    name: str
    tangent_views: int          # local depth views on the sphere (Phase D)
    tangent_fov_deg: float
    depth_input_px: int         # network input size (multiple of 14)
    geometry_width: int         # ERP width of the fused range map / mesh grid
    target_triangles: int
    texture_tile_px: int        # max texture tile edge (<= 4096)
    refine_objects: bool


SETTINGS = {
    "standard": QualitySettings("standard", 0, 90.0, 518, 0, 500_000, 0, False),
    "high": QualitySettings("high", 18, 105.0, 518, 1536, 1_500_000, 2048, True),
    "ultra": QualitySettings("ultra", 18, 105.0, 770, 2304, 3_500_000, 4096, True),
}


def quality_name() -> str:
    value = os.getenv("DEPTHROOM_QUALITY", "high").strip().lower()
    return value if value in QUALITY_LEVELS else "high"


def settings(name: str | None = None) -> QualitySettings:
    return SETTINGS[name or quality_name()]


def panorama_dir() -> Path:
    env = os.getenv("DEPTHROOM_PANORAMA_DIR")
    if env:
        return Path(env)
    return Path.home() / "Desktop" / "panoramas_8k"
