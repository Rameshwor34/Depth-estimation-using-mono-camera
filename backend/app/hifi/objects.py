"""Phase F: objects, occlusions and honesty.

* refine_objects: each detected object gets its own higher-resolution tangent view
  through the depth model; the prediction is aligned (disparity affine) to the fused
  solution on a ring just outside the object and blended in with a feathered mask.
* background_layer: a single viewpoint cannot see behind objects. Near-side depth
  edges get a background surface (far-side range extended under the object) and an
  inpainted texture. It is exported as a separate GLB node labelled "inpainted" and
  never mixed into the measured geometry.
* nadir_mask: tripod / stitching patch at the nadir, detected in a nadir tangent view
  and inpainted there; those triangles also go to the "inpainted" node.
* open_vocab_detect: YOLO-World with classes the COCO model lacks (pews, altar, lamps,
  frames, railings), merged with the face detections.
"""
from __future__ import annotations

import logging
import math
import os

import cv2
import numpy as np

from app.hifi.projection import View, look_view, render_view, view_to_erp
from app.hifi.sphere import ErpCoverage, dirs_to_lonlat, erp_grid, lonlat_to_dirs, planar_to_radial

log = logging.getLogger("depthroom.hifi")
OPEN_VOCAB_CLASSES = ["pew", "church bench", "altar", "lamp", "chandelier", "candle", "picture frame", "painting",
                      "railing", "statue", "plant", "chair", "table", "door", "window", "workbench", "shelf", "tool"]


def detections_to_directions(faces: list[dict], face_views: dict[str, View]) -> list[dict]:
    """Face-normalised boxes -> object centre direction and angular size."""
    objs = []
    for face in faces:
        v = face_views[face["direction"]]
        for det in face["detections"]:
            x1, y1, x2, y2 = (c * v.size for c in det["box"])
            corners = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2], [(x1 + x2) / 2, (y1 + y2) / 2]])
            f, r, u = (np.asarray(a, float) for a in (v.forward, v.right, v.up))
            t = math.tan(math.radians(v.fov_deg) / 2)
            d = f + ((2 * (corners[:, 0] + 0.5) / v.size - 1) * t)[:, None] * r + ((1 - 2 * (corners[:, 1] + 0.5) / v.size) * t)[:, None] * u
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            ang = math.degrees(max(math.acos(np.clip(d[i] @ d[4], -1, 1)) for i in range(4))) * 2
            lon, lat = dirs_to_lonlat(d[4])
            objs.append({"label": det["label"], "confidence": det["confidence"], "lon": math.degrees(float(lon)),
                         "lat": math.degrees(float(lat)), "size_deg": ang})
    return objs


def refine_objects(q: np.ndarray, rgb: np.ndarray, coverage: ErpCoverage, depth_for_fov, objects: list[dict],
                   max_objects: int = 24, size: int = 518) -> tuple[np.ndarray, dict]:
    H, W = q.shape
    out = q.copy()
    done = []
    for obj in sorted(objects, key=lambda o: -o["confidence"])[:max_objects]:
        if obj["size_deg"] < 4 or obj["size_deg"] > 80:
            continue
        fov = float(np.clip(obj["size_deg"] * 1.6, 12, 90))
        view = look_view(obj["lon"], obj["lat"], fov, size)
        img, observed = render_view(rgb, coverage, view)
        if observed.mean() < 0.9:
            continue
        z = np.asarray(depth_for_fov(fov)(img), np.float64)
        q_v = 1.0 / np.maximum(planar_to_radial(z, fov), 1e-3)
        # object region = the central 1/1.6 of the view; ring = the outer band
        a = (np.arange(size) + 0.5) / size * 2 - 1
        xx, yy = np.meshgrid(a, a)
        rad = np.maximum(np.abs(xx), np.abs(yy))
        inner = (rad < 1 / 1.6).astype(np.float32)
        ring = ((rad > 0.7) & (rad < 0.95)).astype(np.float32)
        # Project all three channels together. Computing the spherical ray
        # grid three times per detection was the dominant cost for small crops.
        feather = cv2.GaussianBlur(inner, (0, 0), size * 0.03)
        channels = np.stack((q_v.astype(np.float32), feather, ring), axis=-1)
        projected, seen = view_to_erp(channels, view, W, H, coverage)
        q_e, inner_e, ring_e = np.moveaxis(projected, -1, 0)
        ok = seen & np.isfinite(q_e) & np.isfinite(out)
        rsel = ok & (np.nan_to_num(ring_e) > 0.5)
        if rsel.sum() < 200:
            continue
        A = np.stack((q_e[rsel], np.ones(rsel.sum())), 1)
        (sa, sb), *_ = np.linalg.lstsq(A, out[rsel], rcond=None)
        if not 0.33 < sa < 3.0:   # both models are metric: a wild scale means the crop is unreliable
            continue
        resid = np.median(np.abs(sa * q_e[rsel] + sb - out[rsel]) / out[rsel])
        if resid > 0.05:          # the crop disagrees with its surroundings: keep the fused solution
            continue
        aligned = sa * q_e + sb
        # A plausible ring fit can still produce nonpositive inverse depth
        # inside the object. Keep the fused surface at those pixels.
        blend = ok & (inner_e > 0) & np.isfinite(aligned) & (aligned > 0)
        if not blend.any():
            continue
        w = np.clip(inner_e[blend], 0, 1)
        out[blend] = (1 - w) * out[blend] + w * aligned[blend]
        done.append({"label": obj["label"], "fov_deg": round(fov, 1), "ring_residual": float(resid)})
    return out, {"objects_refined": len(done), "objects": done}


def observed_cover(uv: np.ndarray, tris: np.ndarray, width: int, height: int) -> np.ndarray:
    """ERP mask (height×width) of the directions the observed mesh covers, from its UVs.

    Rasterised in texture space with 1/16-px precision; no triangle crosses the u seam
    (seam vertices are duplicated), so plain polygon filling is exact up to the pole fans.
    """
    cover = np.zeros((height, width), np.uint8)
    if len(tris):
        # Quantize each vertex once. Bound the temporary triangle array even
        # on Ultra meshes, preserving the existing polygon grouping.
        pixels = np.rint(uv * np.array([width, height]) * 16).astype(np.int32)
        for indices in np.array_split(tris, max(1, len(tris) // 200_000)):
            cv2.fillPoly(cover, list(pixels[indices]), 1, lineType=cv2.LINE_8, shift=4)
    return cover.astype(bool)


def background_layer(r: np.ndarray, rgb: np.ndarray, coverage: ErpCoverage, edge_tau: float = 0.08,
                     reach_px: int | None = None, tex_width: int = 2048,
                     cover: np.ndarray | None = None, guard: int = 0,
                     translation: float = 0., polar_support: bool = False,
                     cap_fraction: float = 1 / 64) -> tuple[np.ndarray, np.ndarray, dict]:
    """Background range behind near-side depth edges and an inpainted ERP texture.

    Returns (r_bg with NaN outside the layer, inpainted texture tex_width×(tex_width/2·cov), info).
    """
    H, W = r.shape
    reach = reach_px or max(4, W // 128)
    lr = np.log(np.nan_to_num(r, nan=np.nanmedian(r)))
    # far envelope: grey-scale dilation of log range (farther wins) removes narrow near objects
    k = 2 * reach + 1
    # Longitude is periodic. Include the closing operation's full halo
    # before cropping, without connecting the ceiling to the floor.
    def wrap(a, pad):
        return np.pad(a, ((0, 0), (pad, pad)), mode="wrap")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    far = cv2.dilate(wrap(lr.astype(np.float32), reach), kernel)[:, reach:-reach]
    near_side = (far - lr) > edge_tau
    region = cv2.morphologyEx(wrap(near_side.astype(np.uint8), 4), cv2.MORPH_CLOSE,
                              np.ones((5, 5), np.uint8))[:, 4:-4] > 0
    th = max(2, int(round(tex_width * H / W)))
    holes_geo = None
    if cover is not None:
        # every direction the observed mesh leaves open (cut strips, also inside objects) gets layer
        cover = cv2.resize(cover.astype(np.uint8), (tex_width, th), interpolation=cv2.INTER_NEAREST) > 0
        holes_geo = cv2.resize((~cover).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0
        # The mesh has fewer samples per ring near the poles. Extend cut
        # strips by a full ring interval so each side has supporting vertices.
        lat = coverage.lat_top - (np.arange(H) + 0.5) * (coverage.lat_top - coverage.lat_bottom) / H
        spacing = W / np.maximum(6, np.round(W * np.cos(lat)))
        holes = cv2.dilate(holes_geo.astype(np.uint8), np.ones((3, 1), np.uint8))
        for row, step in enumerate(spacing):
            pad = int(np.ceil(step))
            band = wrap(holes[row:row + 1], pad)
            region[row] |= cv2.dilate(band, np.ones((1, 2 * pad + 1), np.uint8))[0, pad:-pad] > 0
    if guard:
        # All three vertices must be finite for a background triangle to
        # survive. Support narrow cut strips on both sides of the seam.
        kernel = np.ones((2 * guard + 1, 2 * guard + 1), np.uint8)
        region = cv2.dilate(wrap(region.astype(np.uint8), guard), kernel)[:, guard:-guard] > 0
    # The existing core needs color synthesis. Outside it, extend only
    # the supporting geometry with the source texture on the far side.
    support = region.copy()
    if translation > 0:
        # First-order angular parallax in ERP pixels for lateral motion.
        # Bound the extension to avoid building an entire second room.
        disparity = np.exp(-lr) - np.exp(-far)
        shift = translation * (W / (2 * np.pi)) * np.maximum(disparity, 0)
        step = max(2, W // 256)
        for band in range(1, 4):
            pad = band * step
            seed = region & (shift > (band - 1) * step)
            if band == 1 and holes_geo is not None:
                seed |= holes_geo
            if seed.any():
                kernel = np.ones((2 * pad + 1,) * 2, np.uint8)
                support |= cv2.dilate(wrap(seed.astype(np.uint8), pad), kernel)[:, pad:-pad] > 0
    if polar_support and coverage.is_full:
        # A short arc near a pole can span every longitude. Complete the
        # far rings there so a translated ray cannot slip between strips.
        cap = min(H // 2, max(2, round(W * cap_fraction)))
        support[:cap] = True
        support[-cap:] = True
    r_bg = np.where(support, np.exp(far), np.nan).astype(np.float32)
    # texture: inpaint the foreground pixels from the background around them
    tex = cv2.resize(rgb, (tex_width, th), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(region.astype(np.uint8) * 255, (tex_width, th), interpolation=cv2.INTER_NEAREST)
    halo = 2 + 9 + int(np.ceil(reach * tex_width / W))
    mask = cv2.dilate(wrap(mask, halo), np.ones((5, 5), np.uint8))
    tex_bgr = cv2.inpaint(cv2.cvtColor(np.pad(tex, ((0, 0), (halo, halo), (0, 0)), mode="wrap"),
                                      cv2.COLOR_RGB2BGR), mask, 9, cv2.INPAINT_TELEA)[:, halo:-halo]
    inpainted = cv2.cvtColor(tex_bgr, cv2.COLOR_BGR2RGB)
    # From the capture point the layer is seen only through the strips cut at silhouettes, and
    # there the true colour is the original pixel in that direction: keep original pixels on a
    # rim of ~3 geometry cells and use the inpainted colours only in the interior hidden behind
    # the object (what a moved viewer sees behind it).
    k = max(3, int(round(3 * tex_width / W)))
    core = cv2.resize(region.astype(np.uint8) * 255, (tex_width, th), interpolation=cv2.INTER_NEAREST)
    if cover is not None:
        # exact rule: inpainted only where the observed surface hides the layer from the capture point
        core = (core > 0) & (cv2.erode(wrap(cover.astype(np.uint8), 1), np.ones((3, 3), np.uint8))[:, 1:-1] > 0)
    else:
        core = cv2.erode(wrap(core, k), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))[:, k:-k] > 0
    out = np.where(core[..., None], inpainted, tex)
    info = {"edge_tau": edge_tau, "guard": guard, "reach_px": reach, "layer_pixels": int(support.sum()),
            "translation": translation, "extension_pixels": int((support & ~region).sum()),
            "layer_fraction": float(support.mean()), "texture_px": [tex_width, th], "rim_px": k,
            "inpainted_fraction": float(core.mean()),
            "hole_pixels": int(holes_geo.sum()) if holes_geo is not None else None}
    return r_bg, out, info


def nadir_mask(rgb: np.ndarray, coverage: ErpCoverage, size: int = 512, cap_deg: float = 14.0
               ) -> tuple[np.ndarray | None, dict]:
    """Detect a tripod / retouched patch around the nadir and inpaint it in a nadir view.

    Returns the ERP pixels to replace (H×W×3 uint8 with the inpainted values, or None) and info.
    """
    if coverage.lat_bottom > -math.radians(90 - cap_deg):
        return None, {"nadir": "not captured"}
    view = look_view(0, -90, 2 * cap_deg + 20, size)
    img, observed = render_view(rgb, coverage, view)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    a = (np.arange(size) + 0.5) / size * 2 - 1
    xx, yy = np.meshgrid(a, a)
    rr = np.hypot(xx, yy)
    t = math.tan(math.radians(cap_deg)) / math.tan(math.radians((2 * cap_deg + 20) / 2))
    inner = rr < t
    ring = (rr > t) & (rr < t * 1.6)
    # tripods are dark, retouched patches are flat: either differs from the floor ring around them
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    dark = (gray[inner].mean() < gray[ring].mean() - 25) or (np.percentile(gray[inner], 10) < np.percentile(gray[ring], 10) - 30)
    flat = lap[inner].var() < 0.25 * lap[ring].var()
    info = {"nadir_dark": bool(dark), "nadir_flat": bool(flat), "cap_deg": cap_deg}
    if not (dark or flat):
        info["nadir"] = "clean"
        return None, info
    mask = (inner * 255).astype(np.uint8)
    fixed = cv2.cvtColor(cv2.inpaint(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), mask, 15, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
    # write back into the panorama copy used for texturing (only inside the cap)
    H, W = rgb.shape[:2]
    lon, lat = erp_grid(W, H, coverage)
    cap = lat < -math.radians(90 - cap_deg)
    rows = np.flatnonzero(cap.any(1))
    out = rgb.copy()
    d = lonlat_to_dirs(lon[rows], lat[rows])
    px, py, front = view.project(d.reshape(-1, 3))
    vals = cv2.remap(fixed, px.reshape(len(rows), W).astype(np.float32), py.reshape(len(rows), W).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sub = out[rows]
    sub[cap[rows]] = vals[cap[rows]]
    out[rows] = sub
    info.update(nadir="inpainted", pixels=int(cap.sum()))
    return out, info


def open_vocab_detect(img: np.ndarray | None = None, conf: float = 0.2):
    """The YOLO-World model (classes the COCO detector lacks) for ``detect_faces``; None if unavailable.

    ``img``/``conf`` are accepted for backward compatibility; detection itself runs in
    ``views.sliced_detect`` so open-vocabulary boxes get the same slicing and NMS rules.
    """
    if os.getenv("DEPTHROOM_OPEN_VOCAB", "1") == "0":
        return None
    try:
        from ultralytics import YOLOWorld
    except ImportError:
        return None
    global _WORLD
    try:
        _WORLD
    except NameError:
        _WORLD = None
    if _WORLD is None:
        try:
            path = os.getenv("DEPTHROOM_YOLO_WORLD", "yolov8s-worldv2.pt")
            _WORLD = YOLOWorld(path)
            _WORLD.set_classes(OPEN_VOCAB_CLASSES)
        except Exception as exc:  # noqa: BLE001 - download blocked or incompatible weights
            log.warning("YOLO-World unavailable: %s", exc)
            _WORLD = False
    if _WORLD is False:
        return None
    return _WORLD
