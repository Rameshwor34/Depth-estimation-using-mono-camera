"""Render the fixed evaluation cameras with the three.js viewer (same cameras for
every mesh) and measure FPS.

    python scripts/hifi/render_shots.py <out_dir> <file1.glb|file1.ply> [...]
Files are looked up in backend/data/outputs_3d. Starts the backend itself unless
CAPTURE_EXTERNAL=1.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
SHOTS = ["centre_front_down45", "top_down", "oblique_a", "oblique_b", "zoom_floor_a", "zoom_floor_b", "zoom_low_c"]
BASE = "http://127.0.0.1:8899"


def wait(url: str, timeout: float = 120) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=3); return
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise TimeoutError(url)


def wait_loaded(page, logs) -> None:
    try:
        page.wait_for_function("window.__depthroom && window.__depthroom.loaded", timeout=150_000)
    except Exception:
        print("VIEWER DID NOT LOAD; console:", *logs[-20:], sep="\n", flush=True)
        raise


def main() -> None:
    out = ROOT / sys.argv[1]
    out.mkdir(parents=True, exist_ok=True)
    proc = None
    if not os.getenv("CAPTURE_EXTERNAL"):
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8899"], cwd=ROOT / "backend",
                                stdout=open(out / "backend.log", "w"), stderr=subprocess.STDOUT)
    wait(BASE + "/health")
    from playwright.sync_api import sync_playwright
    report = {}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True,
                                        args=["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11", "--enable-unsafe-swiftshader=false"])
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            logs = []
            page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
            page.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
            for name in sys.argv[2:]:
                fmt = "ply" if name.endswith(".ply") else "glb"
                route = "pointcloud" if fmt == "ply" else "mesh"
                stem = Path(name).stem
                rec = {}
                for shot in SHOTS:
                    hide = "" if shot.startswith(("centre", "zoom")) else "auto"
                    params = {"src": f"{BASE}/api/{route}/{name}", "fmt": fmt, "shot": shot, "mode": "Surface", "color": "RGB", "hide": hide}
                    page.goto("about:blank")
                    page.goto(f"{BASE}/viewer/#{urlencode(params)}")
                    wait_loaded(page, logs)
                    page.wait_for_timeout(2500)
                    page.locator("#c").screenshot(path=str(out / f"{stem}__{shot}.jpg"), type="jpeg", quality=92)
                    if shot == "oblique_a":
                        page.wait_for_timeout(3000)
                        rec["fps"] = page.evaluate("window.__depthroom.fps()")
                        rec["render_info"] = page.evaluate("window.__depthroom.info()")
                rec["gpu"] = page.evaluate("window.__depthroom.gpu")
                rec["bytes"] = (ROOT / "backend" / "data" / "outputs_3d" / name).stat().st_size
                report[stem] = rec
                print(stem, rec, flush=True)
            report["console_tail"] = logs[-30:]
            browser.close()
    finally:
        if proc:
            proc.terminate()
    (out / "render_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
