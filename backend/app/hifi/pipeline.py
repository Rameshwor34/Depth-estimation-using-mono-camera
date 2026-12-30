"""HiFi reconstruction: one panorama -> textured GLB (+ PLY for download).

Stages are timed and logged; GPU tensors are released between stages by the
depth module. Selected with DEPTHROOM_QUALITY=high|ultra (standard keeps the
old path).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.hifi.config import QualitySettings, settings
from app.hifi.glb import GlbNode, write_glb
from app.hifi.inputs import PanoramaInput, prepare
from app.hifi.mesh import build_sphere_mesh, cut_discontinuities
from app.hifi.projection import CUBE_BASES, cube_view, render_view, view_to_erp
from app.hifi.sphere import planar_to_radial
from app.hifi.texture import textured_primitives

log = logging.getLogger("depthroom.hifi")
DepthFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class HifiResult:
    glb_path: Path
    ply_path: Path | None
    range_erp: np.ndarray
    pano: PanoramaInput
    stats: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    points: np.ndarray | None = None      # compact kept vertices (world frame)
    colors: np.ndarray | None = None      # their source colours
    triangles: np.ndarray | None = None   # kept triangles into points


class Timer:
    def __init__(self) -> None:
        self.t: dict[str, float] = {}

    def __call__(self, name: str):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.start = time.perf_counter()
                log.info("hifi stage %s: start", name)

            def __exit__(self, *exc):
                timer.t[name] = round(time.perf_counter() - self.start, 3)
                log.info("hifi stage %s: %.2fs", name, timer.t[name])
        return _Ctx()


def cube_range_erp(pano: PanoramaInput, depth_fn: DepthFn, erp_w: int, face: int = 518) -> np.ndarray:
    """Phase C depth: six correctly projected 90° faces, scale-aligned at shared
    edges by the existing aligner, merged to a radial ERP range map."""
    from app.vision.pointcloud import align_depth_maps

    erp_h = max(2, int(round(erp_w * (pano.coverage.lat_top - pano.coverage.lat_bottom) / (2 * math.pi))))
    depths, observed = {}, {}
    for name in CUBE_BASES:
        img, obs = render_view(pano.rgb, pano.coverage, cube_view(name, face), cv2.INTER_AREA)
        depths[name] = np.asarray(depth_fn(img), np.float32)
        observed[name] = obs
    try:
        aligned, _ = align_depth_maps(depths)
    except ValueError:
        aligned = depths
    num = np.zeros((erp_h, erp_w)); den = np.zeros((erp_h, erp_w))
    for name, z in aligned.items():
        r = planar_to_radial(z, 90.0).astype(np.float32)
        r[~observed[name]] = np.nan
        r_erp, seen = view_to_erp(r, cube_view(name, face), erp_w, erp_h, pano.coverage)
        ok = seen & np.isfinite(r_erp)
        num[ok] += r_erp[ok]; den[ok] += 1
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def scale_to_room_height(range_erp: np.ndarray, pano: PanoramaInput, room_height_m: float) -> tuple[np.ndarray, dict]:
    """One global scale so floor-to-ceiling equals the user's room-height prior (as in
    the standard path). Floor/ceiling heights are medians of the near-vertical rays
    (|lat| > 60°) in the gravity-levelled frame; skipped when either is not observed."""
    from app.hifi.sphere import erp_grid, lonlat_to_dirs

    H, W = range_erp.shape
    lon, lat = erp_grid(W, H, pano.coverage)
    pts = (lonlat_to_dirs(lon, lat) * range_erp[..., None]) @ pano.gravity_rotation.T
    y = pts[..., 1]
    down = (lat < -math.radians(60)) & np.isfinite(y)
    up = (lat > math.radians(60)) & np.isfinite(y)
    info = {"room_height_prior_m": room_height_m}
    if down.sum() < 100 or up.sum() < 100:
        info.update(applied=False, reason="floor or ceiling not observed")
        return range_erp, info
    floor, ceil = float(np.median(y[down])), float(np.median(y[up]))
    raw = ceil - floor
    info["raw_up_down_height_m"] = raw
    if not 0.3 < room_height_m / max(raw, 1e-6) < 5.0:
        info.update(applied=False, reason="implausible scale")
        return range_erp, info
    s = room_height_m / raw
    info.update(applied=True, scale=s)
    return range_erp * s, info


def vertex_colors(uv: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    x = np.clip((uv[:, 0] * w).astype(np.int64), 0, w - 1)
    y = np.clip((uv[:, 1] * h).astype(np.int64), 0, h - 1)
    return rgb[y, x]


def run_hifi(rgb: np.ndarray, out_dir: Path, name: str, depth_fn: DepthFn | None = None, quality: str | None = None,
             depth_mode: str | None = None, write_ply: bool = True,
             progress: Callable[[str], None] | None = None,
             room_height_m: float | None = None, objects: list[dict] | None = None) -> HifiResult:
    cfg: QualitySettings = settings(quality)
    depth_mode = depth_mode or os.getenv("DEPTHROOM_HIFI_DEPTH", "fused")

    def model_for(fov_deg: float) -> DepthFn:
        # a fixed depth_fn (tests, callers) wins; otherwise the configured model, told the view FOV
        if depth_fn is not None:
            return depth_fn
        from app.hifi.depth_models import get_depth_fn
        return get_depth_fn(fov_deg)
    timer = Timer()
    with timer("input"):
        pano = prepare(rgb)
    erp_w = cfg.geometry_width
    boundary_prior = None
    edge_reference = None
    with timer("depth"):
        if depth_mode == "cube":
            range_erp = cube_range_erp(pano, model_for(90.0), erp_w)
            depth_diag = {"mode": "cube"}
        else:
            from app.hifi.fusion import fuse

            global_kind = os.getenv("DEPTHROOM_GLOBAL_MODEL", "dap" if depth_fn is None else "cube")
            global_used = {"model": global_kind}

            def global_prior() -> np.ndarray:
                if global_kind == "dap":
                    try:
                        from app.hifi.depth_models import dap_range_erp, release
                        r = dap_range_erp(pano.rgb, pano.coverage)
                        release()
                        return 1.0 / r
                    except Exception as exc:  # noqa: BLE001 - fall back, but say so in the logs and stats
                        log.warning("DAP global prior unavailable (%s: %s); using the cube prior", type(exc).__name__, exc)
                        global_used.update(model="cube", dap_error=f"{type(exc).__name__}: {exc}"[:300])
                return 1.0 / cube_range_erp(pano, model_for(90.0), max(256, erp_w // 4))

            # Defer allocating the tangent model until the global prior is ready.
            tangent_fn = None

            def predict_tangent(image):
                nonlocal tangent_fn
                if tangent_fn is None:
                    tangent_fn = model_for(cfg.tangent_fov_deg)
                return tangent_fn(image)

            prior = global_prior() if depth_mode in ("adaptive", "boundary", "hybrid", "anchored", "detail", "fine") else None
            if depth_mode in ("adaptive", "hybrid", "anchored", "detail", "fine") and global_used["model"] == "dap":
                from app.hifi.adaptive import adaptive_range
                height = max(2, round(erp_w * (pano.coverage.lat_top - pano.coverage.lat_bottom)
                                      / (2 * math.pi)))
                if depth_mode in ("hybrid", "anchored", "detail", "fine"):
                    from app.hifi.adaptive import hybrid_range
                    range_erp, details = hybrid_range(
                        pano.rgb, pano.coverage, prior, predict_tangent, erp_w, height,
                        cfg.depth_input_px, cfg.tangent_fov_deg, pano.gravity_rotation, progress,
                        anchored=depth_mode == "anchored", detail=depth_mode == "detail")
                    if depth_mode == "fine" and details["views"]:
                        from app.hifi.adaptive import detail_range
                        base, _ = adaptive_range(prior, pano.rgb, erp_w, height)
                        range_erp, edge_reference = detail_range(base, range_erp, return_reference=True)
                else:
                    range_erp, details = adaptive_range(prior, pano.rgb, erp_w, height)
                depth_diag = {"mode": depth_mode, "global_prior": global_used,
                              "views": 0, "erp": [erp_w, height], **details}
            else:
                # Reuse the prior for alignment, including any cube fallback.
                if depth_mode == "boundary" and global_used["model"] == "dap":
                    boundary_prior = 1.0 / prior
                res = fuse(pano.rgb, pano.coverage, predict_tangent, erp_w, views=cfg.tangent_views,
                           fov_deg=cfg.tangent_fov_deg, view_size=cfg.depth_input_px,
                           rotation=pano.gravity_rotation,
                           global_fn=global_prior if prior is None else lambda: prior, progress=progress)
                range_erp = res.range_erp
                depth_diag = {"mode": "fused", "global_prior": global_used, **res.diagnostics}
        from app.hifi.depth_models import release
        release()
    obj_info: dict = {"objects_refined": 0, "objects_given": len(objects or [])}
    if objects and depth_mode != "cube" and os.getenv("DEPTHROOM_HIFI_OBJECTS", "1") != "0":
        with timer("objects"):
            from app.hifi.depth_models import release
            from app.hifi.objects import refine_objects
            q, obj_info = refine_objects((1.0 / range_erp).astype(np.float64), pano.rgb, pano.coverage, model_for, objects)
            obj_info["objects_given"] = len(objects)
            refined = (1.0 / np.maximum(q, 1e-6)).astype(np.float32)
            if edge_reference is not None and obj_info["objects_refined"]:
                edge_reference[~np.isclose(refined, range_erp, rtol=1e-5)] = np.nan
            range_erp = refined
            release()
    room = {"room_height_prior_m": room_height_m}
    if room_height_m and boundary_prior is None:
        range_erp, room = scale_to_room_height(range_erp, pano, room_height_m)
    clean_info: dict = {}
    if os.getenv("DEPTHROOM_HIFI_CLEANUP", "1") != "0":
        with timer("cleanup"):
            from app.hifi.cleanup import bilateral_normal_filter, regularise_planes, remove_spikes
            range_erp, clean_info["spikes"] = remove_spikes(range_erp)
            range_erp, clean_info["denoise"] = bilateral_normal_filter(range_erp, pano.coverage)
            range_erp, clean_info["planes"] = regularise_planes(range_erp, pano.coverage)
    if edge_reference is not None:
        from app.hifi.adaptive import restore_edges
        with timer("restore_edges"):
            range_erp = restore_edges(range_erp, edge_reference)
    if boundary_prior is not None:
        from app.hifi.adaptive import boundary_fusion
        with timer("boundary"):
            range_erp = boundary_fusion(boundary_prior, range_erp)
            depth_diag["mode"] = "boundary"
            if room_height_m:
                range_erp, room = scale_to_room_height(range_erp, pano, room_height_m)
    with timer("mesh"):
        # Avoid oversampling a low-resolution DAP field only to decimate it.
        default_factor = "1.0" if depth_diag["mode"] in ("adaptive", "hybrid", "anchored", "detail", "fine") else "1.33"
        oversample = float(os.getenv("DEPTHROOM_MESH_OVERSAMPLE", default_factor)) if _has_pyfqmr() else 1.0
        mesh = build_sphere_mesh(range_erp, pano.coverage, rows=int(range_erp.shape[0] * oversample),
                                 ring_width=int(erp_w * oversample))
        cut_tau = float(os.getenv("DEPTHROOM_CUT_TAU", "0.06"))
        keep, cut_info = cut_discontinuities(mesh, tau=cut_tau)
        if os.getenv("DEPTHROOM_HIFI_CLEANUP", "1") != "0":
            from app.hifi.cleanup import drop_small_mesh_components, smooth_silhouettes
            keep, clean_info["components"] = drop_small_mesh_components(len(mesh.positions), mesh.triangles, keep)
            mesh.positions, mesh.uv, clean_info["silhouettes"] = smooth_silhouettes(
                mesh.positions, mesh.uv, mesh.triangles, keep, pano.coverage)
        if _has_pyfqmr() and keep.sum() > cfg.target_triangles:
            from app.hifi.cleanup import decimate
            from app.hifi.mesh import SphereMesh
            t = mesh.triangles[keep].astype(np.int64)
            used, inv = np.unique(t.reshape(-1), return_inverse=True)
            v, uv, f, clean_info["decimation"] = decimate(mesh.positions[used], mesh.uv[used], inv.reshape(-1, 3),
                                                          cfg.target_triangles, pano.coverage)
            mesh = SphereMesh(v, uv, f.astype(np.uint32), np.zeros(len(v), np.int32), mesh.stats)
            keep = np.ones(len(f), bool)
        mesh.positions = (mesh.positions.astype(np.float64) @ pano.gravity_rotation.T).astype(np.float32)
    tex_rgb = pano.rgb
    nadir_info: dict = {"nadir": "disabled"}
    if os.getenv("DEPTHROOM_HIFI_NADIR", "1") != "0":
        from app.hifi.objects import nadir_mask
        fixed, nadir_info = nadir_mask(pano.rgb, pano.coverage)
        if fixed is not None:
            tex_rgb = fixed
    nodes_extra: list = []
    bg_info: dict = {"enabled": False}
    if os.getenv("DEPTHROOM_HIFI_BACKGROUND", "1") != "0":
        with timer("background"):
            bg_prims, bg_info = background_primitives(range_erp, pano, cfg.texture_tile_px, rgb=tex_rgb, mesh=mesh, keep=keep,
                                                        edge_tau=cut_tau if depth_diag["mode"] in ("hybrid", "anchored", "detail", "fine") else .08,
                                                        guard=2 if depth_diag["mode"] in ("hybrid", "anchored", "detail", "fine") else 0,
                                                        translation=.5 if depth_diag["mode"] in ("anchored", "detail", "fine") else 0.,
                                                        polar_support=depth_diag["mode"] in ("detail", "fine"),
                                                        cap_fraction=1 / 32 if depth_diag["mode"] == "fine" else 1 / 64)
            if bg_prims:
                nodes_extra.append(GlbNode("inpainted", bg_prims, {"layer": "inpainted", "measured": False}))
    with timer("texture"):
        prims, tex_info = textured_primitives(mesh, keep, tex_rgb, cfg.texture_tile_px, coverage=pano.coverage)
    out_dir.mkdir(parents=True, exist_ok=True)
    glb_path = out_dir / f"{name}_{cfg.name}.glb"
    with timer("export"):
        glb_info = write_glb(glb_path, [GlbNode("observed", prims, {"layer": "observed", "measured": True, "nadir": nadir_info.get("nadir")})] + nodes_extra,
                             extras={"quality": cfg.name, "coverage_v_fov_deg": pano.coverage.v_fov_deg})
        ply_path = None
        tris = mesh.triangles[keep].astype(np.int64)
        used, inv = np.unique(tris.reshape(-1), return_inverse=True)
        points, colors, compact = mesh.positions[used], vertex_colors(mesh.uv[used], pano.rgb), inv.reshape(-1, 3).astype(np.int32)
        if write_ply:
            from app.vision.pointcloud import save_mesh_ply
            ply_path = out_dir / f"{name}_{cfg.name}_mesh.ply"
            save_mesh_ply(points, colors, compact, ply_path)
    ys = mesh.positions[np.isfinite(mesh.positions).all(1), 1]
    stats = {"quality": cfg.name, "input": pano.info, "warnings": pano.warnings, "depth": depth_diag, "room": room,
             "mesh": {**mesh.stats, "kept_triangles": int(keep.sum()), "cut": cut_info}, "cleanup": clean_info,
             "texture": tex_info, "background": bg_info, "objects": obj_info, "nadir": nadir_info, "glb": glb_info, "glb_mb": round(glb_info["bytes"] / 1e6, 2),
             "ceiling_y_m": float(np.percentile(ys, 99)) if ys.size else None,
             "floor_y_m": float(np.percentile(ys, 1)) if ys.size else None}
    log.info("hifi done %s", json.dumps({"timings": timer.t, "triangles": int(keep.sum())}))
    return HifiResult(glb_path, ply_path, range_erp, pano, stats, timer.t, points, colors, compact)


def background_primitives(range_erp: np.ndarray, pano: PanoramaInput, tile_px: int,
                          push: float = 1.004, rgb: np.ndarray | None = None, mesh=None,
                          keep: np.ndarray | None = None, edge_tau: float = .08, guard: int = 0,
                          translation: float = 0., polar_support: bool = False,
                          cap_fraction: float = 1 / 64) -> tuple[list, dict]:
    """Inpainted background layer behind near-side depth edges (separate, unmeasured GLB node).

    Seen from the capture point it fills the strips that ``cut_discontinuities`` removes at
    silhouettes; from other viewpoints it shows plausible background instead of a hole.
    """
    from app.hifi.objects import background_layer, observed_cover
    src = pano.rgb if rgb is None else rgb
    tw = min(4096, src.shape[1])
    th = max(2, int(round(tw * range_erp.shape[0] / range_erp.shape[1])))
    cover = None
    if mesh is not None:
        tris = mesh.triangles if keep is None else mesh.triangles[keep]
        cover = observed_cover(mesh.uv, tris, tw, th)
    r_bg, tex, info = background_layer(range_erp, src, pano.coverage, tex_width=tw, cover=cover, edge_tau=edge_tau, guard=guard,
                                        translation=translation, polar_support=polar_support, cap_fraction=cap_fraction)
    info = {"enabled": True, **info}
    if not np.isfinite(r_bg).any():
        return [], info
    bg = build_sphere_mesh(r_bg * push, pano.coverage)
    finite = np.isfinite(bg.positions).all(1)
    pole = (bg.uv[:, 1] == 0.0) | (bg.uv[:, 1] == 1.0)
    ok_v = finite if polar_support and pano.coverage.is_full else finite & ~pole
    keep = ok_v[bg.triangles.astype(np.int64)].all(1)
    info["triangles"] = int(keep.sum())
    if not keep.any():
        return [], info
    bg.positions = (np.nan_to_num(bg.positions).astype(np.float64) @ pano.gravity_rotation.T).astype(np.float32)
    prims, tinfo = textured_primitives(bg, keep, tex, tile_px, name="inpainted", coverage=pano.coverage)
    info["tiles"] = tinfo.get("tiles")
    return prims, info


def _has_pyfqmr() -> bool:
    if os.getenv("DEPTHROOM_HIFI_DECIMATE", "1") == "0":
        return False
    try:
        import pyfqmr  # noqa: F401
        return True
    except ImportError:
        return False


def cache_key(data: bytes, quality: str) -> str:
    return hashlib.sha256(data + quality.encode()).hexdigest()[:16]
