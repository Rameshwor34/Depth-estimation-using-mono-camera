"""Write per-face artifacts for diagnosing panorama reconstruction geometry."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
from PIL import Image

from app.vision.parallel import map_ordered
from app.vision.pointcloud import save_ply, stitch_point_cloud

FACE_ORDER = ("front", "right", "back", "left", "up", "down")


def _depth_preview(depth: np.ndarray) -> Image.Image:
    """Create a per-face color preview without changing saved metric depth."""
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.05)
    normalized = np.zeros(depth.shape, dtype=np.uint8)

    if valid.any():
        valid_depth = depth[valid]
        low, high = np.percentile(valid_depth, [2, 98]).astype(float)
        if high - low >= 1e-6:
            scaled = np.clip((valid_depth - low) / (high - low), 0, 1)
            normalized[valid] = (scaled * 255).astype(np.uint8)

    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    return Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))


def _depth_stats(depth: np.ndarray) -> dict[str, float]:
    values = np.asarray(depth, dtype=np.float32)
    values = values[np.isfinite(values) & (values > 0.05)]
    if not values.size:
        return {"valid_pixels": 0}
    return {
        "valid_pixels": int(values.size),
        "min_m": round(float(np.min(values)), 4),
        "p05_m": round(float(np.percentile(values, 5)), 4),
        "median_m": round(float(np.median(values)), 4),
        "p95_m": round(float(np.percentile(values, 95)), 4),
        "max_m": round(float(np.max(values)), 4),
    }


def save_face_diagnostics(
    views: Mapping[str, Image.Image],
    raw_depth_maps: Mapping[str, np.ndarray],
    used_depth_maps: Mapping[str, np.ndarray],
    output_dir: Path,
    *,
    stride: int = 3,
) -> dict[str, object]:
    """Save complete face diagnostics, publishing the directory only on success.

    The six faces write disjoint files, so they are processed concurrently;
    the summary is assembled in the fixed face order.
    """
    expected = set(FACE_ORDER)
    if set(views) != expected or set(raw_depth_maps) != expected or set(used_depth_maps) != expected:
        raise ValueError("Face diagnostics require all six panorama directions")

    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        raise FileExistsError(f"Diagnostic output directory already exists: {output_dir}")

    temporary_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )

    def save_face(direction: str) -> dict[str, object]:
        view = views[direction].convert("RGB")
        raw_depth = np.asarray(raw_depth_maps[direction], dtype=np.float32)
        used_depth = np.asarray(used_depth_maps[direction], dtype=np.float32)
        if raw_depth.shape != (view.height, view.width) or used_depth.shape != raw_depth.shape:
            raise ValueError(f"Diagnostic RGB/depth dimensions do not match for {direction}")

        view.save(temporary_dir / f"{direction}_rgb.png", compress_level=1)
        np.save(temporary_dir / f"{direction}_depth_raw_m.npy", raw_depth)
        np.save(temporary_dir / f"{direction}_depth_used_m.npy", used_depth)
        _depth_preview(raw_depth).save(
            temporary_dir / f"{direction}_depth_raw.png", compress_level=1
        )
        _depth_preview(used_depth).save(
            temporary_dir / f"{direction}_depth_used.png", compress_level=1
        )

        points, colors = stitch_point_cloud(
            {direction: view},
            {direction: used_depth},
            stride=stride,
        )
        cloud_path = temporary_dir / f"{direction}_point_cloud.ply"
        save_ply(points, colors, cloud_path)
        bounds = np.stack((points.min(axis=0), points.max(axis=0)), axis=1)
        return {
            "rgb_file": f"{direction}_rgb.png",
            "raw_depth_file": f"{direction}_depth_raw_m.npy",
            "used_depth_file": f"{direction}_depth_used_m.npy",
            "point_cloud_file": cloud_path.name,
            "raw_depth": _depth_stats(raw_depth),
            "used_depth": _depth_stats(used_depth),
            "depth_changed_pixels": int(np.count_nonzero(np.abs(raw_depth - used_depth) > 1e-4)),
            "point_count": int(len(points)),
            "bounds_xyz_m": {
                "min": [round(float(value), 4) for value in bounds[:, 0]],
                "max": [round(float(value), 4) for value in bounds[:, 1]],
            },
        }

    try:
        face_summaries: dict[str, object] = dict(
            zip(FACE_ORDER, map_ordered(save_face, FACE_ORDER))
        )

        summary = {
            "description": "Per-face panorama diagnostics. *_depth_raw_m.npy is model output; *_depth_used_m.npy is the map passed to reconstruction after room constraints.",
            "face_cloud_stride_pixels": stride,
            "faces": face_summaries,
        }
        (temporary_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        (temporary_dir / "README.txt").write_text(
            "Each *_point_cloud.ply contains one perspective face back-projected into the shared panorama coordinates.\n"
            "Open a single PLY in MeshLab at a time to inspect an individual face.\n"
            "The *_depth_raw_m.npy and *_depth_used_m.npy files contain metric depth in meters.\n"
            "The PNG depth images are color previews only; use the NPY files for numeric comparisons.\n",
            encoding="utf-8",
        )

        temporary_dir.rename(output_dir)
        return {"directory": str(output_dir), "faces": face_summaries}
    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
