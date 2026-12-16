"""Tier 2 batch: send every valid panorama through the same endpoint the UI uses.

    python scripts/run_panorama_batch.py [--quality high] [--skip name,name] [--reproject]

Starts the backend (127.0.0.1:8899) with DEPTHROOM_QUALITY, posts each image from
DEPTHROOM_PANORAMA_DIR (validated in docs/hifi/panoramas_manifest.csv), and appends
one row per image to docs/hifi/batch_results.csv: status, per-stage seconds, peak
VRAM/RAM, triangles, components, sliver fraction, non-finite vertices, cross-view
consistency and (with --reproject) reprojection PSNR/SSIM from the capture centre.
Resumable: images already in the CSV are skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8899"
FIELDS = ["file", "category", "status", "error", "total_s", "input_s", "depth_s", "objects_s", "cleanup_s", "mesh_s",
          "occlusion_s", "texture_s", "export_s", "peak_vram_gb", "peak_ram_gb", "triangles", "glb_mb",
          "consistency_median", "consistency_p95", "detections", "face_px", "psnr_db", "ssim", "components",
          "sliver_fraction", "non_finite_vertices"]


def panorama_dir() -> Path:
    env = os.getenv("DEPTHROOM_PANORAMA_DIR")
    for c in ([Path(env)] if env else []) + [Path.home() / "Desktop" / "panoramas_8k", ROOT / "panoramas_8k"]:
        if c.is_dir():
            return c
    raise SystemExit("panoramas_8k not found; set DEPTHROOM_PANORAMA_DIR")


def post(path: Path, timeout: float = 1800) -> dict:
    import requests

    with path.open("rb") as fh:
        r = requests.post(f"{BASE}/api/panorama/analyze", files={"file": (path.name, fh, "image/jpeg")},
                          data={"room_height_m": "2.6", "scene_mode": "room"}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", default="high"); ap.add_argument("--skip", default="")
    ap.add_argument("--reproject", action="store_true"); ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = ROOT / "docs" / "hifi" / "batch_results.csv"
    done = set()
    if out.exists():
        with out.open() as fh:
            done = {row["file"] for row in csv.DictReader(fh)}
    manifest = {r["file"]: r for r in csv.DictReader((ROOT / "docs" / "hifi" / "panoramas_manifest.csv").open())}
    skip = set(filter(None, args.skip.split(",")))
    only = set(filter(None, args.only.split(",")))
    files = [f for f, r in manifest.items() if r["status"] == "OK" and Path(f).stem not in skip
             and (not only or Path(f).stem in only) and f not in done]
    env = dict(os.environ, DEPTHROOM_QUALITY=args.quality, PYTHONUNBUFFERED="1")
    log = open(ROOT / "docs" / "hifi" / "logs" / "batch_backend.log", "a")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8899"],
                            cwd=ROOT / "backend", env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(BASE + "/health", timeout=2); break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        new = not out.exists()
        with out.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            for f in files:
                row = {k: "" for k in FIELDS}
                row.update(file=f, category=manifest[f]["category"])
                t0 = time.perf_counter()
                try:
                    body = post(panorama_dir() / f)
                    st = body.get("hifi_stats") or {}
                    t = st.get("timings_s", {})
                    row.update(status="ok", total_s=round(time.perf_counter() - t0, 1),
                               **{f"{k}_s": t.get(k, "") for k in ("input", "depth", "objects", "cleanup", "mesh", "occlusion", "texture", "export")},
                               peak_vram_gb=st.get("peak_vram_gb", ""), peak_ram_gb=st.get("peak_ram_gb", ""),
                               triangles=body.get("surface_mesh_triangles"), glb_mb=st.get("glb_mb"),
                               consistency_median=((st.get("depth") or {}).get("consistency") or {}).get("median"),
                               consistency_p95=((st.get("depth") or {}).get("consistency") or {}).get("p95"),
                               detections=sum(len(x["detections"]) for x in body["faces"]), face_px=body["faces"][0]["width"])
                    if args.reproject:
                        row.update(reproject(body, panorama_dir() / f))
                except Exception as exc:  # noqa: BLE001 - record the failure and continue
                    row.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:300], total_s=round(time.perf_counter() - t0, 1))
                w.writerow(row); fh.flush()
                print(f, row["status"], row["total_s"], row.get("psnr_db"), flush=True)
    finally:
        proc.terminate()


def reproject(body: dict, pano_path: Path) -> dict:
    """PSNR/SSIM via the evaluator (headless Chrome against the already running backend)."""
    glb = body["textured_mesh_url"].rsplit("/", 1)[1]
    ply = body["surface_mesh_url"].rsplit("/", 1)[1]
    env = dict(os.environ, CAPTURE_EXTERNAL="1")
    rel = os.path.relpath(pano_path, ROOT)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_hifi.py"), "docs/hifi/batch_eval", rel, glb, ply, "--size", "768"],
                   cwd=ROOT, env=env, check=True, capture_output=True, timeout=900)
    rep = json.loads((ROOT / "docs" / "hifi" / "batch_eval" / f"{Path(glb).stem}__eval.json").read_text())
    mh = rep.get("mesh_health", {})
    return {"psnr_db": round(rep["reprojection_mean"]["psnr_db"], 2), "ssim": round(rep["reprojection_mean"]["ssim"], 4),
            "components": mh.get("connected_components"), "sliver_fraction": mh.get("sliver_fraction_min_angle_lt5"),
            "non_finite_vertices": mh.get("non_finite_vertices")}


if __name__ == "__main__":
    main()
