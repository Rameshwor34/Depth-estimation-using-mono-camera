"""Compare reconstruction stages from saved face diagnostics.

Reuses ``*_depth_raw_m.npy`` and ``*_rgb.png``; no model inference is run.
Stages: ``original`` (room-height prior on up/down only), ``per_face_scale``
(one seam scale per face) and ``planar`` (live pipeline). Existing files are
never overwritten; outputs use ``planar`` / ``stage_comparison`` names.

    cd backend
    python scripts/compare_seam_alignment.py data/outputs_3d/face_diagnostics/panorama_4f34c497
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.vision.pointcloud import (  # noqa: E402
    FACE_SEAMS,
    _face_edge,
    align_depth_maps,
    build_dense_point_cloud,
    save_mesh_ply,
    save_ply,
    stitch_surface_mesh,
)
from app.vision.room_layout import EXPECTED_DIRECTIONS, constrain_depth_maps_to_room  # noqa: E402


def far_capped(raw: dict[str, np.ndarray], diagnostics: dict) -> dict[str, np.ndarray]:
    """Apply only the live far-depth caps."""
    return {
        d: np.minimum(raw[d], diagnostics["far_depth_caps_m"][d])
        if diagnostics["far_depth_pixels_capped"][d]
        else raw[d].copy()
        for d in EXPECTED_DIRECTIONS
    }


def center_height(depths: dict[str, np.ndarray]) -> float:
    return float(np.median(depths["up"][102:410, 102:410]) + np.median(depths["down"][102:410, 102:410]))


def original_pipeline(capped: dict[str, np.ndarray], room_height_m: float) -> dict[str, np.ndarray]:
    """First version: far caps, then rescale only up/down to the room height."""
    scale = room_height_m / center_height(capped)
    result = dict(capped)
    result["up"] = capped["up"] * scale
    result["down"] = capped["down"] * scale
    return result


def per_face_scale_pipeline(capped: dict[str, np.ndarray], room_height_m: float) -> dict[str, np.ndarray]:
    """Second version: one seam scale per face, then a global room-height scale."""
    aligned, _ = align_depth_maps(capped, bins_per_edge=1, gradient_damping=1e6)
    scale = room_height_m / center_height(aligned)
    return {d: aligned[d] * scale for d in EXPECTED_DIRECTIONS}


def slab_outliers(points: np.ndarray, depths: dict[str, np.ndarray]) -> dict[str, float]:
    """Percent of points >15 cm below the floor or above the ceiling estimate."""
    floor_y = -float(np.median(depths["down"][102:410, 102:410]))
    ceiling_y = float(np.median(depths["up"][102:410, 102:410]))
    return {
        "below_floor_pct": round(100.0 * float(np.mean(points[:, 1] < floor_y - 0.15)), 2),
        "above_ceiling_pct": round(100.0 * float(np.mean(points[:, 1] > ceiling_y + 0.15)), 2),
    }


def radial(depth: np.ndarray) -> np.ndarray:
    size = depth.shape[0]
    axis = 2.0 * (np.arange(size) + 0.5) / size - 1.0
    x, y = np.meshgrid(axis, axis)
    return depth * np.sqrt(1.0 + x * x + y * y)


def seam_errors(depths: dict[str, np.ndarray]) -> dict[str, float]:
    """Median absolute range mismatch (%) along each shared cube edge."""
    ranges = {d: radial(depths[d]) for d in EXPECTED_DIRECTIONS}
    result = {}
    for first, first_side, second, second_side, reverse in FACE_SEAMS:
        a = _face_edge(ranges[first], first_side)
        b = _face_edge(ranges[second], second_side)
        if reverse:
            b = b[::-1]
        result[f"{first}-{first_side}/{second}"] = round(
            float(np.median(np.abs(b / a - 1.0))) * 100.0, 1
        )
    return result


def floor_ceiling_consistency(depths: dict[str, np.ndarray]) -> dict[str, object]:
    """Floor/ceiling heights from up/down centers vs. side-face bands off the seam."""
    size = depths["front"].shape[0]
    camera_up = 1.0 - 2.0 * (np.arange(size) + 0.5) / size
    side_floor = {}
    side_ceiling = {}
    for d in ("front", "right", "back", "left"):
        world_y = depths[d] * camera_up[:, None]
        side_floor[d] = round(float(np.median(world_y[-64:-32])), 2)
        side_ceiling[d] = round(float(np.median(world_y[32:64])), 2)
    return {
        "down_center_floor_y_m": round(-float(np.median(depths["down"][102:410, 102:410])), 2),
        "side_floor_y_m": side_floor,
        "up_center_ceiling_y_m": round(float(np.median(depths["up"][102:410, 102:410])), 2),
        "side_ceiling_y_m": side_ceiling,
    }


def render(points: np.ndarray, colors: np.ndarray, title: str, axes_row) -> None:
    rng = np.random.default_rng(0)
    pick = rng.choice(len(points), size=min(len(points), 60000), replace=False)
    p, c = points[pick], colors[pick] / 255.0
    views = (
        ("top-down (X right, Z forward)", 0, 2, p[:, 1] < np.percentile(p[:, 1], 85)),
        ("side (Z forward, Y up)", 2, 1, np.abs(p[:, 0]) < 0.6 * np.abs(p[:, 0]).max()),
        ("front (X right, Y up)", 0, 1, np.abs(p[:, 2]) < 0.6 * np.abs(p[:, 2]).max()),
    )
    for ax, (name, i, j, mask) in zip(axes_row, views):
        ax.scatter(p[mask, i], p[mask, j], c=c[mask], s=0.3, linewidths=0)
        ax.set_aspect("equal")
        ax.set_title(f"{title}: {name}", fontsize=8)
        ax.plot(0, 0, "r+", markersize=10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("diagnostic_dir", type=Path)
    parser.add_argument("--room-height", type=float, default=2.6)
    args = parser.parse_args()
    folder = args.diagnostic_dir

    raw = {d: np.load(folder / f"{d}_depth_raw_m.npy") for d in EXPECTED_DIRECTIONS}
    views = {d: Image.open(folder / f"{d}_rgb.png").convert("RGB") for d in EXPECTED_DIRECTIONS}

    live_depths, live_diagnostics = constrain_depth_maps_to_room(
        raw, room_height_prior_m=args.room_height
    )
    capped = far_capped(raw, live_diagnostics)
    candidates = {
        "original": original_pipeline(capped, args.room_height),
        "per_face_scale": per_face_scale_pipeline(capped, args.room_height),
        "planar": live_depths,
    }

    report: dict[str, object] = {"raw_seam_error_pct": seam_errors(raw)}
    fig, axes = plt.subplots(len(candidates), 3, figsize=(15, 5 * len(candidates)))
    for row, (name, depths) in enumerate(candidates.items()):
        points, colors, triangles, welded = stitch_surface_mesh(views, depths, stride=3)
        cloud_points, cloud_colors, cloud_normals, edge_removed = build_dense_point_cloud(
            views, depths
        )
        errors = seam_errors(depths)
        report[name] = {
            "seam_error_pct": errors,
            "median_seam_error_pct": float(np.median(list(errors.values()))),
            "max_seam_error_pct": float(max(errors.values())),
            "floor_ceiling": floor_ceiling_consistency(depths),
            "dense_cloud_points": len(cloud_points),
            "dense_cloud_edge_samples_removed": edge_removed,
            "dense_cloud_slab_outliers": slab_outliers(cloud_points, depths),
            "mesh_vertices": len(points),
            "mesh_triangles": len(triangles),
            "seam_vertices_welded": welded,
        }
        render(cloud_points, cloud_colors, name, axes[row])
        if name == "planar":
            save_ply(
                cloud_points,
                cloud_colors,
                folder / "merged_point_cloud_planar_dense.ply",
                normals=cloud_normals,
            )
            save_mesh_ply(points, colors, triangles, folder / "merged_surface_mesh_planar.ply")
    report["live_room_diagnostics"] = live_diagnostics

    fig.tight_layout()
    fig.savefig(folder / "stage_comparison.png", dpi=110)
    (folder / "stage_comparison_report.json").write_text(json.dumps(report, indent=2))
    summary = {
        name: {key: value for key, value in stage.items() if key != "seam_error_pct"}
        for name, stage in report.items()
        if name in candidates
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
