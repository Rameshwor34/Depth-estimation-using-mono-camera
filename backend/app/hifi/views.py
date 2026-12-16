"""0B: the six analysed views at source resolution, with sliced detection and depth
previews taken from the fused spherical depth (so neighbouring faces agree)."""
from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from app.hifi.projection import CUBE_BASES, View, analysis_face_size, cube_view, render_view
from app.hifi.sphere import ErpCoverage, dirs_to_lonlat

DET_FOV = 100.0          # detect on a slightly wider view so seam objects are seen whole
SLICE = 640
SLICE_OVERLAP = 0.25


@dataclass
class FaceResult:
    direction: str
    image: np.ndarray                 # RGB face at analysis size
    detections: list[dict]            # boxes normalised to the face
    depth_planar: np.ndarray          # metres, NaN = unobserved
    annotated_b64: str
    depth_b64: str
    min_depth_m: float
    max_depth_m: float


def _nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou: float = 0.5) -> np.ndarray:
    keep = []
    for c in np.unique(classes):
        idx = np.flatnonzero(classes == c)
        order = idx[np.argsort(-scores[idx])]
        while len(order):
            i = order[0]; keep.append(i)
            if len(order) == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
            iou_v = inter / np.maximum(area(boxes[i]) + area(boxes[rest]) - inter, 1e-9)
            # also suppress a box mostly contained in a stronger one (slice fragments)
            contain = inter / np.maximum(area(boxes[rest]), 1e-9)
            order = rest[(iou_v < iou) & (contain < 0.85)]
    return np.array(sorted(keep), dtype=np.int64)


SLICE_CONF = 0.45   # slice-only detections must be confident: small crops invite false positives


def sliced_detect(model, img: np.ndarray, conf: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Full image at imgsz 1280 plus overlapping 640-px slices; merged with class-aware NMS.

    Slice detections need SLICE_CONF and are dropped when an internal slice edge cuts
    them (the neighbouring slice or the full pass sees that object whole).
    """
    h, w = img.shape[:2]
    boxes, scores, classes = [], [], []

    def run(crop, x0, y0, imgsz, min_conf):
        res = model(crop, imgsz=imgsz, conf=min_conf, verbose=False)[0]
        if len(res.boxes):
            b = res.boxes.xyxy.cpu().numpy()
            ch, cw = crop.shape[:2]
            if (ch, cw) != (h, w):
                m = 2.0
                cut = ((b[:, 0] < m) & (x0 > 0)) | ((b[:, 1] < m) & (y0 > 0)) | \
                      ((b[:, 2] > cw - m) & (x0 + cw < w)) | ((b[:, 3] > ch - m) & (y0 + ch < h))
                keep = ~cut
            else:
                keep = np.ones(len(b), bool)
            b = b[keep] + np.array([x0, y0, x0, y0])
            boxes.append(b); scores.append(res.boxes.conf.cpu().numpy()[keep]); classes.append(res.boxes.cls.cpu().numpy()[keep])
        return res.names

    names = run(img, 0, 0, 1280, conf)
    step = int(SLICE * (1 - SLICE_OVERLAP))
    n_slices = 0
    if max(h, w) > SLICE * 1.25:
        for y0 in range(0, max(1, h - SLICE) + 1, step):
            for x0 in range(0, max(1, w - SLICE) + 1, step):
                run(img[y0:y0 + SLICE, x0:x0 + SLICE], x0, y0, SLICE, max(conf, SLICE_CONF)); n_slices += 1
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0), {"names": names, "slices": n_slices}
    B = np.concatenate(boxes); S = np.concatenate(scores); C = np.concatenate(classes)
    k = _nms(B, S, C)
    return B[k], S[k], C[k], {"names": names, "slices": n_slices, "raw_boxes": int(len(B))}


def _to_face(boxes: np.ndarray, det_view: View, face_view: View) -> tuple[np.ndarray, np.ndarray]:
    """Map boxes from the wide detection view into the 90° face; returns boxes and in-face area fraction."""
    out, frac = [], []
    f, r, u = (np.asarray(v, float) for v in (det_view.forward, det_view.right, det_view.up))
    t = math.tan(math.radians(det_view.fov_deg) / 2)
    for x1, y1, x2, y2 in boxes:
        xs = np.linspace(x1, x2, 9); ys = np.linspace(y1, y2, 9)
        gx, gy = np.meshgrid(xs, ys)
        d = f + ((2 * (gx + 0.5) / det_view.size - 1) * t)[..., None] * r + ((1 - 2 * (gy + 0.5) / det_view.size) * t)[..., None] * u
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        px, py, front = face_view.project(d.reshape(-1, 3))
        px, py = px[front], py[front]
        if px.size == 0:
            out.append([0, 0, 0, 0]); frac.append(0.0); continue
        inside = (px >= 0) & (px < face_view.size) & (py >= 0) & (py < face_view.size)
        frac.append(float(inside.mean()))
        out.append([np.clip(px.min(), 0, face_view.size), np.clip(py.min(), 0, face_view.size),
                    np.clip(px.max(), 0, face_view.size), np.clip(py.max(), 0, face_view.size)])
    return np.asarray(out, float).reshape(-1, 4), np.asarray(frac, float)


def _annotate(img: np.ndarray, boxes, scores, classes, names) -> np.ndarray:
    try:
        from ultralytics.utils.plotting import Annotator, colors
    except ImportError:
        out = img.copy()
        for b in boxes:
            cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
        return out
    ann = Annotator(img.copy(), line_width=max(2, img.shape[0] // 256))
    for b, s, c in zip(boxes, scores, classes):
        ann.box_label(b.tolist(), f"{names[int(c)]} {s:.2f}", color=colors(int(c), True))
    return ann.result()


def _b64_jpeg(arr: np.ndarray, quality: int = 88) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def depth_preview(depth: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Same colouring as the standard preview (2-98 percentile, TURBO); unobserved grey."""
    ok = np.isfinite(depth)
    if not ok.any():
        return np.full(depth.shape + (3,), 200, np.uint8), float("nan"), float("nan")
    near, far = np.percentile(depth[ok], [2, 98])
    norm = np.clip((np.nan_to_num(depth, nan=near) - near) / max(far - near, 1e-6), 0, 1)
    rgb = cv2.cvtColor(cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~ok] = (200, 200, 205)
    return rgb, float(depth[ok].min()), float(depth[ok].max())


def face_depth_from_fused(range_erp: np.ndarray, coverage: ErpCoverage, view: View) -> np.ndarray:
    """Planar z for a face, sampled from the fused radial range (consistent across faces)."""
    rays = view.rays()
    lon, lat = dirs_to_lonlat(rays)
    H, W = range_erp.shape
    x = (lon / (2 * math.pi) + 0.5) * W - 0.5
    y = (coverage.lat_top - lat) / (coverage.lat_top - coverage.lat_bottom) * H - 0.5
    pad = 2
    padded = np.concatenate((range_erp[:, -pad:], range_erp, range_erp[:, :pad]), 1).astype(np.float32)
    r = cv2.remap(padded, (np.mod(x + 0.5, W) - 0.5 + pad).astype(np.float32), np.clip(y, 0, H - 1).astype(np.float32),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    r[~coverage.observed(lat)] = np.nan
    return (r * (rays @ np.asarray(view.forward, float))).astype(np.float32)


def detect_faces(rgb: np.ndarray, coverage: ErpCoverage, model=None, face_size: int | None = None,
                 open_vocab=None) -> list[dict]:
    """Render the six faces and run sliced detection (COCO model + optional open-vocabulary model)."""
    size = face_size or analysis_face_size(coverage.width)
    det_size = int(round(size * math.tan(math.radians(DET_FOV / 2)) / math.tan(math.radians(45))))
    out = []
    for name, (f, r, u) in CUBE_BASES.items():
        face_v = cube_view(name, size)
        img, observed = render_view(rgb, coverage, face_v)
        img = img.copy(); img[~observed] = 0
        boxes = np.zeros((0, 4)); scores = np.zeros(0); classes = np.zeros(0); names: dict = {}
        if model is not None or open_vocab is not None:
            det_v = View(f, r, u, DET_FOV, det_size)
            det_img, _ = render_view(rgb, coverage, det_v)
            Bs, Ss, Cs = [], [], []
            if model is not None:
                b, sc, cl, info = sliced_detect(model, det_img)
                names.update(info["names"]); Bs.append(b); Ss.append(sc); Cs.append(cl)
            if open_vocab is not None:
                b, sc, cl, info = sliced_detect(open_vocab, det_img, conf=0.2)
                names.update({1000 + k: v for k, v in info["names"].items()})
                Bs.append(b); Ss.append(sc); Cs.append(cl + 1000)
            B = np.concatenate(Bs) if Bs else np.zeros((0, 4)); S = np.concatenate(Ss) if Ss else np.zeros(0)
            C = np.concatenate(Cs) if Cs else np.zeros(0)
            if len(B):
                k = _nms(B, S, np.zeros_like(C), iou=0.6)   # class-agnostic across the two models
                B, S, C = B[k], S[k], C[k]
            boxes, frac = _to_face(B, det_v, face_v)
            keep = (frac >= 0.4) & ((boxes[:, 2] - boxes[:, 0]) > 2) & ((boxes[:, 3] - boxes[:, 1]) > 2) if len(B) else np.zeros(0, bool)
            boxes, scores, classes = boxes[keep], S[keep], C[keep]
        dets = [{"label": names[int(c)], "confidence": round(float(s), 4),
                 "box": [round(float(v) / size, 6) for v in bx]} for bx, s, c in zip(boxes, scores, classes)]
        annotated = _annotate(img, boxes, scores, classes, names) if len(boxes) else img
        out.append({"direction": name, "image": img, "detections": dets, "annotated_b64": _b64_jpeg(annotated),
                    "view": face_v})
    return out


def add_depth(faces: list[dict], range_erp: np.ndarray, coverage: ErpCoverage) -> list[FaceResult]:
    results = []
    for f in faces:
        depth = face_depth_from_fused(range_erp, coverage, f["view"])
        prev, lo, hi = depth_preview(depth)
        results.append(FaceResult(f["direction"], f["image"], f["detections"], depth, f["annotated_b64"],
                                  _b64_jpeg(prev), lo, hi))
    return results


def analyse_faces(rgb: np.ndarray, coverage: ErpCoverage, range_erp: np.ndarray, model=None,
                  face_size: int | None = None) -> list[FaceResult]:
    return add_depth(detect_faces(rgb, coverage, model, face_size), range_erp, coverage)


def edge_sharpness(depth: np.ndarray, image: np.ndarray | None = None) -> float:
    """Depth-edge sharpness: mean |∇ log z| on the strongest 3 % of depth edges, per pixel of face size."""
    lz = np.log(np.nan_to_num(depth, nan=np.nanmedian(depth)).clip(1e-3)).astype(np.float32)
    g = np.hypot(cv2.Sobel(lz, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lz, cv2.CV_32F, 0, 1, ksize=3)) / 8
    top = g > np.percentile(g, 97)
    return float(g[top].mean() * depth.shape[0] / 512)
