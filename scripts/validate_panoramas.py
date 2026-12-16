"""Validate the panoramas_8k folder and write docs/hifi/panoramas_manifest.csv.

Checks every JPG decodes completely, is at least 8192 px wide and is exactly 2:1.
Images are never copied into Git; only the manifest is.
"""
from __future__ import annotations

import csv
import hashlib
import os
import sys
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

CATEGORIES = {
    "church/heritage": {"church_meeting_room", "church_museum", "church_stairway", "chapel_day",
                        "bell_tower", "georgentor", "st_fagans_interior", "voortrekker_interior",
                        "solitude_interior"},
    "workshop": {"carpentry_shop_01", "carpentry_shop_02", "auto_service", "autoshop_01",
                 "boiler_room", "garage", "art_studio", "blender_institute", "unfinished_office",
                 "colorful_studio", "studio_small_01"},
    "room": {"bathroom", "en_suite", "creepy_bathroom", "cabin", "fireplace", "bank_vault",
             "combination_room", "blinds", "aft_lounge", "anniversary_lounge", "childrens_hospital"},
}


def category(name: str) -> str:
    for cat, names in CATEGORIES.items():
        if name in names:
            return cat
    return "public space"


def default_dir(repo: Path) -> Path:
    env = os.getenv("DEPTHROOM_PANORAMA_DIR")
    if env:
        return Path(env)
    for candidate in (Path.home() / "Desktop" / "panoramas_8k", repo / "panoramas_8k",
                      repo / "data" / "panoramas_8k"):
        if candidate.is_dir():
            return candidate
    return Path.home() / "Desktop" / "panoramas_8k"


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else default_dir(repo)
    rows, failures = [], []
    for path in sorted(folder.glob("*.jpg")):
        name = path.stem
        data = path.read_bytes()
        status = "OK"
        width = height = 0
        try:
            with Image.open(path) as im:
                width, height = im.size
                im.load()  # full decode, raises on truncation
            if width < 8192:
                status = "TOO SMALL"
            elif width != 2 * height:
                status = "NOT 2:1"
        except Exception as exc:  # noqa: BLE001 - record any decoder failure
            status = f"DECODE FAILED: {exc}"
        if status != "OK":
            failures.append((name, status))
        rows.append({
            "file": path.name, "width": width, "height": height, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "category": category(name),
            "source_url": f"https://polyhaven.com/a/{name}", "licence": "CC0", "status": status,
        })
    out = repo / "docs" / "hifi" / "panoramas_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ok = sum(r["status"] == "OK" for r in rows)
    print(f"{ok} of {len(rows)} valid in {folder}")
    for name, status in failures:
        print(f"EXCLUDED {name}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
