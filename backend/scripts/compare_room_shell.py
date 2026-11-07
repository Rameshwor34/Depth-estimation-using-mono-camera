"""Before/after comparison of the room reconstruction from saved diagnostics.

``before`` reproduces the previous pipeline (side faces could tilt
vertically, no room shell, no grazing-triangle test). ``after`` is the live
pipeline (:func:`app.vision.reconstruction.reconstruct_room_surfaces`).
YOLO runs on the saved face images (fast); depth inference is not rerun.
Outputs (never overwriting existing files) in the diagnostic folder:
``shell_comparison.png``, ``shell_comparison_report.json`` and
``merged_surface_mesh_shell.ply`` / ``merged_point_cloud_shell.ply``.

    cd backend
    python scripts/compare_room_shell.py data/outputs_3d/face_diagnostics/panorama_4f34c497
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import app.vision.room_layout as room_layout  # noqa: E402
from app.vision.layered_depth import estimate_background_layers  # noqa: E402
from app.vision.pointcloud import (  # noqa: E402
    FACE_SEAMS,
    _face_edge,
    align_depth_maps,
    save_mesh_ply,
    save_ply,
    stitch_surface_mesh,
)
from app.vision.reconstruction import reconstruct_room_surfaces  # noqa: E402
from app.vision.room_layout import EXPECTED_DIRECTIONS, constrain_depth_maps_to_room  # noqa: E402
from app.vision.yolo import detect_image  # noqa: E402
from mesh_render import render, sample_mesh, triangle_normals  # noqa: E402

STRIDE = 2


def previous_mesh(views, raw, room_height):
    """Previous pipeline: vertical seam slopes allowed, layered mesh without shell."""
    original = room_layout.align_depth_maps
    room_layout.align_depth_maps = functools.partial(align_depth_maps, side_vertical_damping=1.0)
    try:
        depths, diagnostics = constrain_depth_maps_to_room(raw, room_height_prior_m=room_height)
    finally:
        room_layout.align_depth_maps = original
    background_views, background_depths, _ = estimate_background_layers(views, depths)
    front = stitch_surface_mesh(views, depths, stride=STRIDE, max_stretch=np.inf)
    back = stitch_surface_mesh(background_views, background_depths, stride=STRIDE, max_stretch=np.inf)
    mesh = (
        np.concatenate((front[0], back[0])),
        np.concatenate((front[1], back[1])),
        np.concatenate((front[2], back[2] + len(front[0]))),
    )
    return depths, diagnostics, mesh


def seam_error(depths) -> float:
    size = depths["front"].shape[0]
    axis = 2.0 * (np.arange(size) + 0.5) / size - 1.0
    x, y = np.meshgrid(axis, axis)
    scale = np.sqrt(1 + x * x + y * y)
    errors = []
    for first, first_side, second, second_side, reverse in FACE_SEAMS:
        a = _face_edge(depths[first] * scale, first_side)
        b = _face_edge(depths[second] * scale, second_side)
        if reverse:
            b = b[::-1]
        ok = np.isfinite(a) & np.isfinite(b)
        errors.append(float(np.median(np.abs(b[ok] / a[ok] - 1.0))))
    return round(100 * float(np.median(errors)), 2)


def mesh_metrics(points, triangles) -> dict[str, float]:
    normals = triangle_normals(points, triangles)
    a, b, c = (points[triangles[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    centroid = (a + b + c) / 3
    facing = np.abs(np.sum(normals * centroid, axis=1)) / np.linalg.norm(centroid, axis=1)
    wall = np.abs(normals[:, 1]) < 0.35
    floor = normals[:, 1] > 0.9
    floor_y = centroid[floor, 1]
    order = np.argsort(floor_y)
    cumulative = np.cumsum(area[floor][order]) / area[floor].sum()
    p10, p90 = floor_y[order][np.searchsorted(cumulative, [0.1, 0.9])]
    edge = np.concatenate([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)])
    return {
        "vertices": int(len(points)),
        "triangles": int(len(triangles)),
        "grazing_area_pct": round(100 * float(area[facing < 0.17].sum() / area.sum()), 2),
        "wall_tilt_deg_area_mean": round(float(np.degrees(np.arcsin(np.average(np.abs(normals[wall, 1]), weights=area[wall])))), 2),
        "floor_facing_y_p10_p90_m": [round(float(p10), 3), round(float(p90), 3)],
        "long_edges_pct_over_15cm": round(100 * float(np.mean(edge > 0.15)), 3),
    }


def label(image: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(image)
    ImageDraw.Draw(pil).rectangle((0, 0, len(text) * 6 + 8, 14), fill=(255, 255, 255))
    ImageDraw.Draw(pil).text((4, 2), text, fill=(0, 0, 0))
    return np.asarray(pil)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("diagnostic_dir", type=Path)
    parser.add_argument("--room-height", type=float, default=2.6)
    args = parser.parse_args()
    folder = args.diagnostic_dir

    raw = {d: np.load(folder / f"{d}_depth_raw_m.npy") for d in EXPECTED_DIRECTIONS}
    views = {d: Image.open(folder / f"{d}_rgb.png").convert("RGB") for d in EXPECTED_DIRECTIONS}
    detections = {}
    for direction, view in views.items():
        _, found = detect_image(view)
        detections[direction] = [
            {**item, "box": [item["box"][0] / view.width, item["box"][1] / view.height,
                             item["box"][2] / view.width, item["box"][3] / view.height]}
            for item in found
        ]

    before_depths, diagnostics, before_mesh = previous_mesh(views, raw, args.room_height)
    live_depths, _ = constrain_depth_maps_to_room(raw, room_height_prior_m=args.room_height)
    result = reconstruct_room_surfaces(views, live_depths, detections, mesh_stride=STRIDE)
    after_mesh = result["mesh"][:3]

    floor_y, ceiling_y = float(diagnostics["floor_y_m"]), float(diagnostics["ceiling_y_m"])
    cameras = {
        "capture point, forward": ((0, 0, 0), (0, 0, 1), None),
        "inside, toward sofa": ((-0.6, 0.0, -0.4), (1.5, -0.4, 1.0), None),
        "inside, toward corridor": ((0.6, 0.0, 0.4), (-1.5, -0.4, -1.0), None),
        "dollhouse (ceiling hidden)": ((0.01, ceiling_y + 6.0, 0.0), (0, floor_y, 0), "top"),
        "outside oblique (ceiling hidden)": ((5.0, ceiling_y + 3.5, 5.0), (0, floor_y + 0.5, 0), "cut"),
    }
    report: dict[str, object] = {
        "detections": {d: [item.get("class_name", item.get("label")) for item in v] for d, v in detections.items()},
        "before": {"median_seam_error_pct": seam_error(before_depths), **mesh_metrics(*before_mesh[::2])},
        "after": {"median_seam_error_pct": seam_error(result["depth_maps"]), **mesh_metrics(*after_mesh[::2])},
        "after_point_cloud_points": int(len(result["point_cloud"][0])),
        "reconstruction_diagnostics": result["diagnostics"],
        "views": {},
    }
    samples = {name: sample_mesh(*mesh) for name, mesh in (("before", before_mesh), ("after", after_mesh))}
    rows = []
    for view_name, (eye, target, mode) in cameras.items():
        tiles = []
        report["views"][view_name] = {}
        for name, (positions, colors, normals) in samples.items():
            keep = positions[:, 1] < ceiling_y - 0.25 if mode else None
            frame = render(positions, colors, normals, eye, target, keep=keep,
                           up=(0, 0, 1) if mode == "top" else (0, 1, 0),
                           fov_degrees=80 if mode is None else 55)
            report["views"][view_name][name] = {
                "hole_pct": round(100 * frame["hole_fraction"], 2),
                "backface_pct": round(100 * frame["backface_fraction"], 2),
            }
            tiles += [label(frame["color"], f"{name}: {view_name}"), label(frame["shaded"], f"{name}: shaded, red = back face")]
        rows.append(np.hstack(tiles))
    Image.fromarray(np.vstack(rows)).save(folder / "shell_comparison.png")

    save_mesh_ply(*after_mesh, folder / "merged_surface_mesh_shell.ply")
    save_ply(*result["point_cloud"][:2], folder / "merged_point_cloud_shell.ply", normals=result["point_cloud"][2])
    (folder / "shell_comparison_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("before", "after", "views")}))
    shell = result["diagnostics"]["room_shell"]
    print("planes:", [(p["label"], p["offset"]) for p in shell["planes"]])
    print("snapped fraction:", result["diagnostics"]["shell_snapped_fraction_by_face"])


if __name__ == "__main__":
    main()
