"""Phase D benchmark: depth models x fusion on real panoramas (no ground truth).

Reports, per model: time, peak VRAM, cross-view consistency after the joint affine
solve (median/p95 relative range disagreement), and depth-edge/RGB-edge agreement.
    python scripts/hifi/bench_depth.py dav2,moge2 panoramas_8k/church_meeting_room.jpg ...
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from app.hifi.depth_models import get_depth_fn, release  # noqa: E402
from app.hifi.fusion import fuse  # noqa: E402
from app.hifi.inputs import prepare  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def edge_agreement(range_erp: np.ndarray, rgb: np.ndarray) -> float:
    """Fraction of strong depth edges that lie within 2 px of an RGB edge."""
    h, w = range_erp.shape
    lr = np.log(np.nan_to_num(range_erp, nan=np.nanmedian(range_erp))).astype(np.float32)
    g = np.hypot(cv2.Sobel(lr, cv2.CV_32F, 1, 0), cv2.Sobel(lr, cv2.CV_32F, 0, 1))
    d_edges = g > np.percentile(g, 97)
    gray = cv2.cvtColor(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    c = cv2.Canny(gray, 60, 160) > 0
    near = cv2.dilate(c.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float((d_edges & near).sum() / max(d_edges.sum(), 1))


def main() -> None:
    models = sys.argv[1].split(",")
    out = ROOT / "docs" / "hifi" / "phaseD"
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for img_path in sys.argv[2:]:
        path = ROOT / img_path
        rgb = np.asarray(Image.open(path).convert("RGB"))
        pano = prepare(rgb)
        for spec in models:
            model, prior, grid = (spec.split("+") + ["none", "1"])[:3]
            grid = int(grid)
            key = f"{path.stem}:{spec}"
            try:
                torch.cuda.reset_peak_memory_stats()
                fn = get_depth_fn(105.0, model)
                t0 = time.perf_counter()
                gfn = None
                if prior == "dap":
                    from app.hifi.depth_models import dap_range_erp
                    gfn = lambda: 1.0 / dap_range_erp(pano.rgb, pano.coverage)  # noqa: E731
                elif prior == "cube":
                    from app.hifi.pipeline import cube_range_erp
                    gfn = lambda: 1.0 / cube_range_erp(pano, get_depth_fn(90.0, model), 384)  # noqa: E731
                res = fuse(pano.rgb, pano.coverage, fn, 1536, views=18, fov_deg=105.0, view_size=518,
                           rotation=pano.gravity_rotation, global_fn=gfn, grid=grid)
                dt = time.perf_counter() - t0
                report[key] = {"seconds": round(dt, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                               "consistency": res.diagnostics["consistency"],
                               "edge_agreement": edge_agreement(res.range_erp, pano.rgb),
                               "affine_iters": res.diagnostics["affine"]["relative_pair_residual_by_iter"][-1],
                               "range_m_p5_p95": [float(np.nanpercentile(res.range_erp, 5)), float(np.nanpercentile(res.range_erp, 95))]}
                tag = spec.replace("+", "_")
                np.save(ROOT / "backend" / "data" / "outputs_3d" / f"{path.stem}_{tag}_fused_range.npy", res.range_erp.astype(np.float32))
                lr = np.log(res.range_erp); v = (lr - np.nanpercentile(lr, 2)) / (np.nanpercentile(lr, 98) - np.nanpercentile(lr, 2))
                vis = cv2.applyColorMap((np.clip(np.nan_to_num(v), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                cv2.imwrite(str(out / f"{path.stem}_{tag}_range.jpg"), vis)
            except Exception as exc:  # noqa: BLE001 - record and continue with the next model
                report[key] = {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1500:]}
            release()
            print(key, json.dumps(report[key])[:400], flush=True)
    prev = out / "bench_depth.json"
    old = json.loads(prev.read_text()) if prev.exists() else {}
    old.update(report)
    prev.write_text(json.dumps(old, indent=2))


if __name__ == "__main__":
    main()
