"""Phase A baseline: run the current (standard) pipeline stage by stage on real
panoramas and record the numbers needed to confirm or reject H1-H7.

Writes docs/hifi/before/<name>/metrics.json plus the standard-quality mesh PLY
(kept out of Git under backend/data/outputs_3d/hifi_before/) for later
fixed-camera rendering.  Run on the GPU machine:

    .venv\\Scripts\\python.exe scripts\\hifi\\baseline.py jado.jpg panoramas_8k\\church_meeting_room.jpg
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from app.api.routes import _analyze_views  # noqa: E402
from app.vision import room_shell  # noqa: E402
from app.vision.panorama_projection import project_equirectangular  # noqa: E402
from app.vision.pointcloud import FACE_SEAMS, _face_edge, save_mesh_ply  # noqa: E402
from app.vision.reconstruction import reconstruct_room_surfaces  # noqa: E402
from app.vision.room_layout import constrain_depth_maps_to_room  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT_MESH = ROOT / "backend" / "data" / "outputs_3d" / "hifi_before"


def radial(depth: np.ndarray, fov: float = 90.0) -> np.ndarray:
    n = depth.shape[0]
    t = math.tan(math.radians(fov / 2))
    a = (2 * (np.arange(n) + 0.5) / n - 1) * t
    x, y = np.meshgrid(a, a)
    return depth * np.sqrt(1 + x * x + y * y)


def seam_disagreement(depths: dict[str, np.ndarray], use_radial: bool) -> dict[str, float]:
    """Relative range disagreement between the two faces at every shared cube edge."""
    grids = {k: (radial(v) if use_radial else v.astype(np.float64)) for k, v in depths.items()}
    rel = []
    for first, fs, second, ss, rev in FACE_SEAMS:
        a = _face_edge(grids[first], fs)
        b = _face_edge(grids[second], ss)
        if rev:
            b = b[::-1]
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0.05) & (b > 0.05)
        rel.append(np.abs(np.log(a[ok] / b[ok])))
    r = np.concatenate(rel)
    return {"median": float(np.expm1(np.median(r))), "p95": float(np.expm1(np.percentile(r, 95)))}


def mesh_health(points: np.ndarray, tris: np.ndarray) -> dict[str, float]:
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if len(tris) == 0:
        return {"triangles": 0}
    a, b, c = (points[tris[:, i]].astype(np.float64) for i in range(3))
    e = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1)
    s = e.sum(1) / 2
    area = np.sqrt(np.clip(s * (s - e[:, 0]) * (s - e[:, 1]) * (s - e[:, 2]), 0, None))
    # min angle via law of cosines
    ang = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        cosv = (e[:, j] ** 2 + e[:, k] ** 2 - e[:, i] ** 2) / np.maximum(2 * e[:, j] * e[:, k], 1e-12)
        ang.append(np.degrees(np.arccos(np.clip(cosv, -1, 1))))
    min_angle = np.min(np.stack(ang, 1), 1)
    # curtain triangles: long edge relative to distance from the capture centre
    centroid_r = np.linalg.norm((a + b + c) / 3, axis=1)
    stretch = e.max(1) / np.maximum(centroid_r, 1e-6)
    return {
        "triangles": int(len(tris)),
        "vertices": int(len(points)),
        "non_finite_vertices": int((~np.isfinite(points)).any(1).sum()),
        "sliver_fraction_min_angle_lt5": float((min_angle < 5).mean()),
        "curtain_fraction_edge_gt_5pct_range": float((stretch > 0.05).mean()),
        "zero_area_fraction": float((area < 1e-10).mean()),
    }


def run(path: Path) -> dict:
    name = path.stem
    out_dir = ROOT / "docs" / "hifi" / "before" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t = {}
    m: dict = {"file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)}
    t0 = time.perf_counter()
    image = Image.open(path).convert("RGB")
    t["decode_s"] = time.perf_counter() - t0
    W, H = image.size
    m["input"] = {"width": W, "height": H, "h_over_w": H / W, "pixels_per_degree": W / 360,
                  "implied_vfov_deg_if_full_wrap": 360 * H / W}
    t0 = time.perf_counter()
    views = project_equirectangular(image)
    t["project_s"] = time.perf_counter() - t0
    face = views["front"].width
    m["faces"] = {"face_size_px": face, "face_px_per_degree": face / 90,
                  "source_px_per_degree": W / 360,
                  "recommended_face_size_ceil_W_over_pi": math.ceil(W / math.pi),
                  "angular_detail_kept_fraction": min(1.0, face / math.ceil(W / math.pi))}
    t0 = time.perf_counter()
    faces, depth_maps = _analyze_views(views)
    t["detect_and_depth_s"] = time.perf_counter() - t0
    m["per_face"] = {f.direction: {"detections": len(f.detections), "min_depth_m": f.min_depth_m,
                                   "max_depth_m": f.max_depth_m} for f in faces}
    raw = {k: v.copy() for k, v in depth_maps.items()}
    m["H4_seam_disagreement_raw_planar"] = seam_disagreement(raw, use_radial=False)
    m["H4_seam_disagreement_raw_radial"] = seam_disagreement(raw, use_radial=True)
    t0 = time.perf_counter()
    aligned, diag = constrain_depth_maps_to_room(depth_maps, room_height_prior_m=2.6)
    t["align_s"] = time.perf_counter() - t0
    m["H4_seam_disagreement_after_alignment_radial"] = seam_disagreement(aligned, use_radial=True)
    m["face_scale_factors"] = diag.get("vertical_depth_scale_factors")
    stride = int(np.clip(np.floor((face / 90.0) * 360.0 / W), 1, 3))
    det = {f.direction: f.detections for f in faces}

    def recon(snap: bool):
        original = room_shell.snap_depth_to_shell
        import app.vision.reconstruction as rec
        if not snap:
            def identity(depths, planes, **kw):
                return ({k: np.asarray(v, np.float32) for k, v in depths.items()},
                        {k: np.full(np.shape(v), -1, np.int32) for k, v in depths.items()},
                        {k: 0.0 for k in depths})
            rec.snap_depth_to_shell = identity
        try:
            return reconstruct_room_surfaces(views, aligned, det, mesh_stride=stride)
        finally:
            rec.snap_depth_to_shell = original

    t0 = time.perf_counter()
    r_on = recon(True)
    t["reconstruct_s"] = time.perf_counter() - t0
    r_off = recon(False)
    # H5: how far the room-shell snap moves pixels along their rays
    moved = []
    for k in aligned:
        a = np.asarray(aligned[k], np.float64)
        b = np.asarray(r_on["depth_maps"][k], np.float64)
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0.05)
        moved.append(np.abs(b[ok] - a[ok]) / a[ok])
    moved = np.concatenate(moved)
    m["H5_snap"] = {
        "snapped_fraction_by_face": r_on["diagnostics"]["shell_snapped_fraction_by_face"],
        "planes": len(r_on["diagnostics"]["room_shell"]["planes"]),
        "moved_gt_1pct_fraction": float((moved > 0.01).mean()),
        "moved_p99_rel": float(np.percentile(moved, 99)),
    }
    pts, cols, tris, welded = r_on["mesh"]
    ppts, pcols, ptris, _ = r_on["preview_mesh"]
    m["mesh_standard"] = mesh_health(np.asarray(pts), np.asarray(tris))
    m["mesh_standard_snap_off"] = mesh_health(np.asarray(r_off["mesh"][0]), np.asarray(r_off["mesh"][2]))
    m["H1_display"] = {
        "renderer": "Plotly Mesh3d with per-vertex colour (frontend/app.py)",
        "preview_vertices": int(len(ppts)), "preview_triangles": int(len(np.asarray(ptris).reshape(-1, 3))),
        "preview_stride_px": 6,
        "colour_samples_per_degree_preview": face / 90 / 6,
        "colour_samples_per_degree_full_mesh": face / 90 / stride,
        "source_px_per_degree": W / 360,
        "payload_mb_estimate": float((len(ppts) * 3 * 3 + len(np.asarray(ptris).reshape(-1, 3)) * 3) * 8 / 1e6),
    }
    m["point_cloud_points"] = int(len(r_on["point_cloud"][0]))
    m["timings_s"] = t
    OUT_MESH.mkdir(parents=True, exist_ok=True)
    save_mesh_ply(np.asarray(pts), np.asarray(cols), np.asarray(tris), OUT_MESH / f"{name}_standard_mesh.ply")
    np.savez_compressed(OUT_MESH / f"{name}_depths.npz", **{f"raw_{k}": v for k, v in raw.items()},
                        **{f"aligned_{k}": np.asarray(v) for k, v in aligned.items()})
    for k, v in views.items():
        v.save(OUT_MESH / f"{name}_{k}.png")
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2, default=float))
    print(name, json.dumps(m["timings_s"]))
    return m


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(ROOT / arg if not Path(arg).is_absolute() else Path(arg))
