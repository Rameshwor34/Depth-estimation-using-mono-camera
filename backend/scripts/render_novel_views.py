"""Render saved reconstructions from viewpoints away from the capture point.

Measures disocclusion holes (pixels with no surface) with and without the
background layer, using a z-buffered point splat of the dense point cloud.
Reuses saved depth maps; no inference. Writes ``novel_views.png`` and
``novel_views_report.json`` plus ``merged_*_layered*.ply`` into the folder.

    cd backend
    python scripts/render_novel_views.py data/outputs_3d/face_diagnostics/panorama_4f34c497
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.vision.layered_depth import (  # noqa: E402
    build_layered_point_cloud,
    estimate_background_layers,
    stitch_layered_surface_mesh,
)
from app.vision.pointcloud import build_dense_point_cloud, save_mesh_ply, save_ply  # noqa: E402
from app.vision.room_layout import EXPECTED_DIRECTIONS, constrain_depth_maps_to_room  # noqa: E402

SIZE = 384
HOLE = np.array([70, 70, 200], dtype=np.uint8)


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    return np.stack((right, up, forward))


def splat(points: np.ndarray, colors: np.ndarray, eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    rotation = look_at(eye, target)
    camera = (points - eye) @ rotation.T
    keep = camera[:, 2] > 0.05
    camera, colors = camera[keep], colors[keep]
    focal = SIZE / 2.0  # 90 degree field of view
    u = np.round(focal * camera[:, 0] / camera[:, 2] + SIZE / 2.0).astype(np.int64)
    v = np.round(-focal * camera[:, 1] / camera[:, 2] + SIZE / 2.0).astype(np.int64)
    depth = camera[:, 2]
    zbuffer = np.full(SIZE * SIZE, np.inf)
    owner = np.full(SIZE * SIZE, -1, dtype=np.int64)
    order = np.argsort(-depth)  # far first so near points overwrite
    for du in (0, 1):
        for dv in (0, 1):
            uu, vv = u[order] + du, v[order] + dv
            inside = (uu >= 0) & (uu < SIZE) & (vv >= 0) & (vv < SIZE)
            index = vv[inside] * SIZE + uu[inside]
            source = order[inside]
            nearer = depth[source] < zbuffer[index]
            zbuffer[index[nearer]] = depth[source[nearer]]
            owner[index[nearer]] = source[nearer]
    image = np.tile(HOLE, (SIZE * SIZE, 1))
    filled = owner >= 0
    image[filled] = colors[owner[filled]]
    return image.reshape(SIZE, SIZE, 3), float(1.0 - filled.mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("diagnostic_dir", type=Path)
    parser.add_argument("--room-height", type=float, default=2.6)
    args = parser.parse_args()
    folder = args.diagnostic_dir

    raw = {d: np.load(folder / f"{d}_depth_raw_m.npy") for d in EXPECTED_DIRECTIONS}
    views = {d: Image.open(folder / f"{d}_rgb.png").convert("RGB") for d in EXPECTED_DIRECTIONS}
    depths, diagnostics = constrain_depth_maps_to_room(raw, room_height_prior_m=args.room_height)
    background_views, background_depths, coverage = estimate_background_layers(views, depths)

    single = build_dense_point_cloud(views, depths)
    layered = build_layered_point_cloud(views, depths, background_views, background_depths)
    floor_y = float(diagnostics["floor_y_m"])
    eye_height = floor_y + 1.4
    # Viewpoints displaced from the capture point toward each part of the room.
    cameras = {
        "dining (right-back)": (np.array([-0.5, eye_height, 0.4]), np.array([1.2, eye_height - 0.3, -0.8])),
        "sofa (front-right)": (np.array([-0.6, eye_height, -0.6]), np.array([1.0, eye_height - 0.4, 1.0])),
        "tv / corridor (left)": (np.array([0.6, eye_height, 0.3]), np.array([-1.5, eye_height - 0.3, -0.4])),
        "window (front)": (np.array([0.3, eye_height, -0.8]), np.array([-0.2, eye_height - 0.2, 2.0])),
    }
    rows = []
    report: dict[str, object] = {"occluder_coverage_by_face": coverage, "views": {}}
    for name, (eye, target) in cameras.items():
        before, before_holes = splat(single[0], single[1], eye, target)
        after, after_holes = splat(layered[0], layered[1], eye, target)
        report["views"][name] = {
            "hole_pct_single_layer": round(100 * before_holes, 2),
            "hole_pct_layered": round(100 * after_holes, 2),
        }
        rows.append(np.hstack((before, np.full((SIZE, 8, 3), 255, np.uint8), after)))
    report["background_points"] = layered[4]
    Image.fromarray(np.vstack(rows)).save(folder / "novel_views.png")

    save_ply(layered[0], layered[1], folder / "merged_point_cloud_layered.ply", normals=layered[2])
    mesh = stitch_layered_surface_mesh(views, depths, background_views, background_depths, stride=3)
    save_mesh_ply(mesh[0], mesh[1], mesh[2], folder / "merged_surface_mesh_layered.ply")
    report["layered_mesh"] = {"vertices": len(mesh[0]), "triangles": len(mesh[2])}
    (folder / "novel_views_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
