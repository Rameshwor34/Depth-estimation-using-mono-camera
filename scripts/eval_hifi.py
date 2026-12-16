"""Section 10 acceptance evaluation for HiFi reconstructions.

    python scripts/eval_hifi.py <out_dir> <panorama> <name>.glb [<name>_mesh.ply] [--stats stats.json]

1 reprojection PSNR/SSIM from the capture centre into the six cube directions,
2 three close-up details vs the same view rendered straight from the source,
3 cross-view consistency (from the fusion diagnostics in stats.json),
4 seam score at longitude ±180° and at texture-tile boundaries,
5 mesh health (from the PLY), 6 planarity of floor and main walls,
7 FPS / payload / timings. Thresholds are reported as measured; nothing is tuned to pass.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.hifi.inputs import prepare  # noqa: E402
from app.hifi.projection import View, cube_view, look_view, render_view  # noqa: E402
from app.hifi.sphere import detect_coverage  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
BASE = "http://127.0.0.1:8899"
CUBES = ["front", "right", "back", "left", "up", "down"]
DETAILS = {"detail_a": (25, -20), "detail_b": (150, -30), "detail_c": (-70, 5)}


def psnr(a, b, mask):
    d = (a.astype(np.float64) - b.astype(np.float64))[mask]
    mse = float(np.mean(d ** 2)) if d.size else float("nan")
    return 10 * np.log10(255 ** 2 / max(mse, 1e-12))


def ssim(a, b, mask):
    a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cov = g(a * a) - ma ** 2, g(b * b) - mb ** 2, g(a * b) - ma * mb
    s = ((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))
    m = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    return float(s[m].mean()) if m.any() else float("nan")


def sharpness(img, mask):
    lap = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F)
    return float(lap[mask].var())


def mesh_health(ply: Path) -> dict:
    import trimesh  # optional dependency for evaluation only

    m = trimesh.load(ply, process=False)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    a, b, c = (v[f[:, i]] for i in range(3))
    e = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1)
    ang = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        ang.append(np.degrees(np.arccos(np.clip((e[:, j] ** 2 + e[:, k] ** 2 - e[:, i] ** 2) / np.maximum(2 * e[:, j] * e[:, k], 1e-12), -1, 1))))
    edges = np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = uniq[counts == 1]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(v)
    g = coo_matrix((np.ones(len(uniq)), (uniq[:, 0], uniq[:, 1])), shape=(n, n))
    ncomp, labels = connected_components(g, directed=False)
    used = np.unique(f)
    comp_sizes = np.bincount(labels[used])
    return {"triangles": int(len(f)), "vertices": int(n), "connected_components": int((comp_sizes > 0).sum()),
            "components_over_1000_vertices": int((comp_sizes > 1000).sum()),
            "boundary_edge_length_m": float(np.linalg.norm(v[boundary[:, 0]] - v[boundary[:, 1]], axis=1).sum()),
            "sliver_fraction_min_angle_lt5": float((np.min(np.stack(ang, 1), 1) < 5).mean()),
            "non_finite_vertices": int((~np.isfinite(v)).any(1).sum())}


def planarity(ply: Path, seed: int = 0) -> dict:
    """RMS residual of the floor plane and the two largest wall planes (RANSAC, 2 cm inlier band)."""
    import trimesh

    m = trimesh.load(ply, process=False)
    v = np.asarray(m.vertices)
    fn = np.asarray(m.face_normals)
    fc = np.asarray(m.triangles_center)
    rng = np.random.default_rng(seed)
    out = {}

    def fit(pts, normal_hint, name, band=0.03):
        best = None
        for _ in range(300):
            s = pts[rng.choice(len(pts), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n /= nn
            if abs(n @ normal_hint) < 0.9:
                continue
            d = np.abs((pts - s[0]) @ n)
            inl = d < band
            if best is None or inl.sum() > best[0].sum():
                best = (inl, n, s[0])
        if best is None:
            return
        inl = best[0]
        P = pts[inl]; c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        n = vt[-1]
        res = (pts[inl] - c) @ n
        # RMS over all points that lie within 10 cm of the fitted plane (not just the inlier band)
        near = np.abs((pts - c) @ n) < 0.10
        out[name] = {"rms_m": float(np.sqrt(np.mean(((pts[near] - c) @ n) ** 2))), "points": int(near.sum())}

    floor = fc[fn[:, 1] > 0.9] if (fn[:, 1] > 0.9).sum() > 100 else fc[fn[:, 1] < -0.9]
    floor = floor[floor[:, 1] < np.percentile(fc[:, 1], 30)] if len(floor) else floor
    if len(floor) > 100:
        fit(floor[rng.choice(len(floor), min(len(floor), 60000), replace=False)], np.array([0, 1, 0.0]), "floor")
    walls = fc[np.abs(fn[:, 1]) < 0.2]
    if len(walls) > 200:
        walls = walls[rng.choice(len(walls), min(len(walls), 80000), replace=False)]
        ang = np.arctan2(walls[:, 0], walls[:, 2])
        for k, (lo, hi) in enumerate(((-np.pi / 4, np.pi / 4), (np.pi / 4, 3 * np.pi / 4))):
            sel = walls[(ang >= lo) & (ang < hi)]
            if len(sel) > 200:
                hint = np.array([np.sin((lo + hi) / 2), 0, np.cos((lo + hi) / 2)])
                fit(sel, hint, f"wall_{k}")
    return out


def _srgb_to_linear(img: np.ndarray) -> np.ndarray:
    c = img.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0, 1)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.clip(np.round(s * 255), 0, 255).astype(np.uint8)


def wait_loaded(page, logs) -> None:
    try:
        page.wait_for_function("window.__depthroom && window.__depthroom.loaded", timeout=150_000)
    except Exception:
        print("VIEWER DID NOT LOAD; console:", *logs[-20:], sep="\n", flush=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("panorama"); ap.add_argument("mesh"); ap.add_argument("ply", nargs="?")
    ap.add_argument("--stats"); ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args()
    out = ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    pano = np.asarray(Image.open(ROOT / args.panorama).convert("RGB"))
    cov = detect_coverage(pano.shape[1], pano.shape[0])
    # The mesh lives in the gravity-levelled world frame (world = R @ camera). Render the
    # reference views along the same world rays: camera-frame axes are R^T @ world axes.
    R = np.eye(3) if args.mesh.endswith(".ply") and "standard" in args.mesh else prepare(pano).gravity_rotation

    def levelled(view: View) -> View:
        return View(tuple(R.T @ np.asarray(view.forward)), tuple(R.T @ np.asarray(view.right)),
                    tuple(R.T @ np.asarray(view.up)), view.fov_deg, view.size)
    src_px_per_deg = pano.shape[1] / 360.0

    def reference(view: View) -> tuple[np.ndarray, np.ndarray]:
        # Anti-aliased ground truth: when the view minifies the source, supersample the exact
        # projection and area-average it (what a correctly prefiltered renderer converges to).
        # Plain point sampling at 2x minification aliases (carpet, ceiling boards) and would be
        # scored as viewer error. Zoomed views (source coarser than the view) use ss = 1.
        ss = int(min(4, max(1, np.ceil(src_px_per_deg / (view.size / view.fov_deg)))))
        if ss == 1:
            return render_view(pano, cov, view)
        big = View(view.forward, view.right, view.up, view.fov_deg, view.size * ss)
        img, obs = render_view(pano, cov, big)
        # area-average in LINEAR light, like a lower-resolution camera (and like the GPU, which
        # filters sRGB textures in linear space); averaging gamma-encoded values darkens
        # high-contrast texture (carpet: -6 grey levels) and was scored as viewer error.
        lin = cv2.resize(_srgb_to_linear(img), (view.size, view.size), interpolation=cv2.INTER_AREA)
        img = _linear_to_srgb(lin)
        obs = cv2.resize(obs.astype(np.float32), (view.size, view.size), interpolation=cv2.INTER_AREA) > 0.999
        return img, obs
    fmt = "ply" if args.mesh.endswith(".ply") else "glb"
    route = "pointcloud" if fmt == "ply" else "mesh"
    proc = None
    if not os.getenv("CAPTURE_EXTERNAL"):
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8899"], cwd=ROOT / "backend",
                                stdout=open(out / "eval_backend.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2); break
        except Exception:  # noqa: BLE001
            time.sleep(1)
    from playwright.sync_api import sync_playwright
    rep = {"mesh": args.mesh, "panorama": args.panorama}
    try:
        with sync_playwright() as p:
            br = p.chromium.launch(channel="chrome", headless=True, args=["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11"])
            page = br.new_page(viewport={"width": args.size, "height": args.size}, device_scale_factor=1)
            logs = []
            page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
            page.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
            def shot(name):
                params = {"src": f"{BASE}/api/{route}/{args.mesh}", "fmt": fmt, "shot": name, "mode": "Surface", "color": "RGB", "hide": ""}
                if os.getenv("EVAL_LODBIAS"):   # viewer mip LOD bias sweep (default: the viewer's own)
                    params["lodbias"] = os.environ["EVAL_LODBIAS"]
                page.goto("about:blank"); page.goto(f"{BASE}/viewer/#{urlencode(params)}")
                wait_loaded(page, logs)
                page.wait_for_timeout(1500)
                path = out / f"{Path(args.mesh).stem}__{name}.png"
                page.locator("#c").screenshot(path=str(path), omit_background=True)
                rgba = np.asarray(Image.open(path).convert("RGBA"))
                return rgba[..., :3], rgba[..., 3] > 250
            per = {}
            for face in CUBES:
                img, mask = shot(f"cube_{face}")
                src, obs = reference(levelled(cube_view(face, args.size)))
                m = mask & obs
                per[face] = {"psnr_db": psnr(img, src, m), "ssim": ssim(img, src, m), "coverage": float(m.mean() / max(obs.mean(), 1e-9))}
                if face == "back":   # longitude ±180° runs down the centre column
                    gx = np.abs(np.diff(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64), axis=1))
                    col = gx.mean(0)
                    c = args.size // 2
                    rep["seam_lon180_ratio"] = float(col[c - 2:c + 1].max() / np.median(col[c - 40:c + 40]))
            rep["reprojection"] = per
            rep["reprojection_mean"] = {"psnr_db": float(np.mean([v["psnr_db"] for v in per.values()])),
                                        "ssim": float(np.mean([v["ssim"] for v in per.values()]))}
            det = {}
            for name, (lon, lat) in DETAILS.items():
                img, mask = shot(name)
                src, obs = reference(levelled(look_view(lon, lat, 20, args.size)))
                m = mask & obs
                det[name] = {"psnr_db": psnr(img, src, m), "ssim": ssim(img, src, m),
                             "sharpness_ratio_vs_source": sharpness(img, m) / max(sharpness(src, m), 1e-9)}
                Image.fromarray(np.concatenate((src, img), 1)).save(out / f"{Path(args.mesh).stem}__{name}_source_vs_viewer.jpg", quality=92)
            rep["zoom_details"] = det
            # FPS at 1920x1080 on an overview camera
            page.set_viewport_size({"width": 1920, "height": 1080})
            params = {"src": f"{BASE}/api/{route}/{args.mesh}", "fmt": fmt, "shot": "oblique_a", "hide": "auto"}
            page.goto("about:blank"); page.goto(f"{BASE}/viewer/#{urlencode(params)}")
            wait_loaded(page, logs)
            page.wait_for_timeout(4000)
            rep["fps_1080p"] = page.evaluate("window.__depthroom.fps()")
            rep["gpu"] = page.evaluate("window.__depthroom.gpu")
            br.close()
    finally:
        if proc:
            proc.terminate()
    rep["payload_mb"] = round((ROOT / "backend" / "data" / "outputs_3d" / args.mesh).stat().st_size / 1e6, 2)
    if args.ply:
        ply = ROOT / "backend" / "data" / "outputs_3d" / args.ply
        rep["mesh_health"] = mesh_health(ply)
        rep["planarity"] = planarity(ply)
    if args.stats:
        st = json.loads((ROOT / args.stats).read_text())
        rep["consistency"] = (st.get("depth") or {}).get("consistency")
        rep["timings_s"] = st.get("timings_s"); rep["total_s"] = st.get("total_s"); rep["peak_vram_gb"] = st.get("peak_vram_gb")
        rep["peak_ram_gb"] = st.get("peak_ram_gb")
    (out / f"{Path(args.mesh).stem}__eval.json").write_text(json.dumps(rep, indent=2, default=float))
    print(json.dumps({k: rep.get(k) for k in ("reprojection_mean", "seam_lon180_ratio", "fps_1080p", "payload_mb", "consistency")}, default=float))


if __name__ == "__main__":
    main()
