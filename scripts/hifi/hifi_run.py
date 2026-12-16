"""Run the HiFi pipeline on panoramas and save GLBs + stats.

    python scripts/hifi/hifi_run.py <tag> <quality> <depth_mode> img1 [img2 ...]
Outputs: backend/data/outputs_3d/<name>_<tag>.glb (served by /api/mesh) and
docs/hifi/<tag>/<name>/stats.json.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from app.core.config import OUTPUTS_3D_DIR  # noqa: E402
from app.hifi.pipeline import run_hifi  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def peak_ram_gb() -> float | None:
    try:
        import psutil
        info = psutil.Process().memory_info()
        return round(getattr(info, "peak_wset", info.rss) / 1e9, 2)
    except ImportError:
        return None


def detect_objects(rgb: np.ndarray) -> tuple[list[dict], float]:
    if os.getenv("DEPTHROOM_HIFI_DETECT", "1") == "0":
        return [], 0.0
    t = time.perf_counter()
    from app.hifi.inputs import prepare
    from app.hifi.objects import detections_to_directions, open_vocab_detect
    from app.hifi.projection import cube_view
    from app.hifi.views import detect_faces
    try:
        from app.vision.yolo import get_model
        model = get_model()
    except Exception:  # noqa: BLE001
        model = None
    faces = detect_faces(rgb, prepare(rgb, level=False).coverage, model, open_vocab=open_vocab_detect())
    views = {f["direction"]: cube_view(f["direction"], int(f["image"].shape[1])) for f in faces}
    return detections_to_directions(faces, views), time.perf_counter() - t


def main() -> None:
    tag, quality, mode = sys.argv[1:4]
    for arg in sys.argv[4:]:
        path = ROOT / arg if not Path(arg).is_absolute() else Path(arg)
        rgb = np.asarray(Image.open(path).convert("RGB"))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        objects, det_s = detect_objects(rgb)     # same detection path as the app (COCO + YOLO-World)
        res = run_hifi(rgb, OUTPUTS_3D_DIR, f"{path.stem}_{tag}", None,   # configured models (moge2 + dap)
                       quality=quality, depth_mode=mode, write_ply=True, objects=objects)
        res.timings["detect"] = round(det_s, 2)
        total = time.perf_counter() - t0
        out = ROOT / "docs" / "hifi" / tag / path.stem
        out.mkdir(parents=True, exist_ok=True)
        stats = {**res.stats, "timings_s": res.timings, "total_s": round(total, 2), "glb": res.glb_path.name,
                 "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
                 "peak_ram_gb": peak_ram_gb()}
        (out / "stats.json").write_text(json.dumps(stats, indent=2, default=float))
        np.save(OUTPUTS_3D_DIR / f"{path.stem}_{tag}_range.npy", res.range_erp.astype(np.float32))
        print(path.stem, quality, mode, f"{total:.1f}s", stats["mesh"]["kept_triangles"], "tris", stats["glb_mb"], "MB", flush=True)


if __name__ == "__main__":
    main()
