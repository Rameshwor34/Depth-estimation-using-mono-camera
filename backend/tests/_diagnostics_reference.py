"""Verbatim copy of the original sequential save_face_diagnostics, kept as a test oracle."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image

from app.vision.pointcloud import save_ply, stitch_point_cloud
from app.vision.reconstruction_diagnostics import _depth_preview, _depth_stats


def save_face_diagnostics_reference(
    views: Mapping[str, Image.Image],
    raw_depth_maps: Mapping[str, np.ndarray],
    used_depth_maps: Mapping[str, np.ndarray],
    output_dir: Path,
    *,
    stride: int = 3,
) -> dict[str, object]:
    expected = {"front", "right", "back", "left", "up", "down"}
    if set(views) != expected or set(raw_depth_maps) != expected or set(used_depth_maps) != expected:
        raise ValueError("Face diagnostics require all six panorama directions")

    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        raise FileExistsError(f"Diagnostic output directory already exists: {output_dir}")

    temporary_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    face_summaries: dict[str, object] = {}

    try:
        for direction in ("front", "right", "back", "left", "up", "down"):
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
            face_summaries[direction] = {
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