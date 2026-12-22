"""HiFi analysis for the existing API response (quality=high|ultra).

Produces every field of PanoramaAnalysisResult from the HiFi path alone: the six
faces at source resolution with sliced detection and fused-depth previews, the
point-cloud and surface-mesh PLYs, small previews for the response, a diagnostics
ZIP, and the textured GLB for the viewer. Field names and types are unchanged.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from uuid import uuid4

import numpy as np

from app.hifi.mesh import build_sphere_mesh
from app.hifi.pipeline import run_hifi, vertex_colors
from app.hifi.inputs import prepare
from app.hifi.views import add_depth, detect_faces


def analyse(rgb: np.ndarray, filename: str, out_dir: Path, room_height_m: float, scene_mode: str,
            quality: str, created: list[Path], depth_fn=None, detector="auto") -> dict:
    from app.vision.pointcloud import preview_point_cloud, preview_surface_mesh, save_ply

    stem = f"{Path(filename).stem}_{uuid4().hex[:8]}"
    model, world = None, None
    if detector == "auto":
        try:
            from app.vision.yolo import get_model
            model = get_model()
        except Exception:  # noqa: BLE001 - missing weights or ultralytics: analyse without boxes
            model = None
        from app.hifi.objects import open_vocab_detect
        world = open_vocab_detect()
    elif detector is not None:
        model = detector
    coverage = prepare(rgb, level=False).coverage
    detected = detect_faces(rgb, coverage, model, open_vocab=world)
    from app.hifi.objects import detections_to_directions
    from app.hifi.projection import cube_view
    face_views = {f["direction"]: cube_view(f["direction"], int(f["image"].shape[1])) for f in detected}
    objects = detections_to_directions(detected, face_views)
    res = run_hifi(rgb, out_dir, stem, depth_fn, quality=quality, write_ply=True,
                   room_height_m=room_height_m if scene_mode == "room" else None, objects=objects)
    created += [p for p in (res.glb_path, res.ply_path) if p]
    pano = res.pano
    faces = add_depth(detected, res.range_erp, pano.coverage)
    face_payload = [{
        "direction": f.direction, "width": int(f.image.shape[1]), "height": int(f.image.shape[0]),
        "annotated_image_base64": f.annotated_b64, "depth_image_base64": f.depth_b64,
        "detections": f.detections, "min_depth_m": f.min_depth_m, "max_depth_m": f.max_depth_m,
    } for f in faces]

    cloud_path = out_dir / f"{stem}_point_cloud.ply"
    point_count = save_ply(res.points, res.colors, cloud_path)
    created.append(cloud_path)

    # small preview mesh for the response (the viewer itself loads the GLB)
    small = build_sphere_mesh(res.range_erp, pano.coverage, rows=max(16, res.range_erp.shape[0] // 8),
                              ring_width=max(32, res.range_erp.shape[1] // 8))
    ok = np.isfinite(small.positions).all(1)
    tri = small.triangles[ok[small.triangles].all(1)].astype(np.int64)
    used, inv = np.unique(tri.reshape(-1), return_inverse=True)
    sp = (small.positions[used].astype(np.float64) @ pano.gravity_rotation.T).astype(np.float32)
    mesh_preview = preview_surface_mesh(sp, vertex_colors(small.uv[used], pano.rgb), inv.reshape(-1, 3))

    diag_id = uuid4().hex
    zip_path = out_dir / f"{diag_id}_depth_diagnostics.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        manifest = {"quality": quality, "stats": res.stats, "timings_s": res.timings,
                    "faces": {f.direction: {"width": int(f.image.shape[1]), "min_depth_m": f.min_depth_m,
                                            "max_depth_m": f.max_depth_m, "detections": len(f.detections)} for f in faces}}
        manifest["depth_semantics"] = {
            "units": "m", "projection": "planar_z",
            "room_constrained": "Final fused depth after optional room scaling and cleanup",
            "raw": "Final fused depth divided by applied room scale, including cleanup",
            "room_scale_applied": bool(res.stats.get("room", {}).get("applied", False)),
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, default=float))
        for f in faces:
            buf = io.BytesIO(); np.save(buf, f.depth_planar.astype(np.float32))
            zf.writestr(f"{f.direction}_depth_room_constrained_m.npy", buf.getvalue())
            raw = f.depth_planar / (res.stats.get("room", {}).get("scale", 1.0) or 1.0)
            buf = io.BytesIO(); np.save(buf, raw.astype(np.float32))
            zf.writestr(f"{f.direction}_depth_raw_m.npy", buf.getvalue())
    created.append(zip_path)

    ys = res.points[:, 1]
    room = res.stats.get("room", {})
    layout = {"room_height_prior_m": room_height_m, "ceiling_y_m": res.stats.get("ceiling_y_m"),
              "floor_y_m": res.stats.get("floor_y_m"), "scene_mode": scene_mode, "quality": quality}
    if room.get("raw_up_down_height_m") is not None:
        layout["raw_up_down_height_m"] = room["raw_up_down_height_m"]
    return {
        "faces": face_payload,
        "point_cloud_filename": cloud_path.name,
        "point_cloud_url": f"/api/pointcloud/{cloud_path.name}",
        "point_cloud_points": int(point_count),
        "point_cloud_preview": preview_point_cloud(res.points, res.colors, max_points=20000),
        "surface_mesh_filename": res.ply_path.name,
        "surface_mesh_url": f"/api/pointcloud/{res.ply_path.name}",
        "diagnostics_url": f"/api/diagnostics/{diag_id}",
        "surface_mesh_vertices": int(len(res.points)),
        "surface_mesh_triangles": int(len(res.triangles)),
        "surface_mesh_preview": mesh_preview,
        "depth_scale_factors": {"room_height_scale": float(room.get("scale", 1.0))},
        "seam_vertices_welded": 0,
        "room_layout_diagnostics": layout,
        "quality": quality,
        "textured_mesh_url": f"/api/mesh/{res.glb_path.name}",
        "hifi_stats": {**res.stats, "timings_s": res.timings, "y_range_m": [float(ys.min()), float(ys.max())]},
        # not part of the response model (ignored there); used by evaluation scripts
        "_face_depths": {f.direction: f.depth_planar for f in faces},
    }
