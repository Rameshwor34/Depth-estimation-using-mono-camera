"""Start the backend and Streamlit locally, drive the real UI with Playwright and
save screenshots plus a widget inventory.

    python scripts/hifi/capture_ui.py docs/hifi/ui_before jado.jpg [more.jpg ...]

Env: DEPTHROOM_QUALITY is passed through to the backend. Set CAPTURE_EXTERNAL=1 to
use an already running stack (e.g. Docker Compose on :8000/:8501) instead.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def wait_http(url: str, timeout: float = 180) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=3)
            return
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise TimeoutError(url)


def start_stack(log_dir: Path) -> list[subprocess.Popen]:
    env = dict(os.environ, BACKEND_URL="http://localhost:8000", PYTHONUNBUFFERED="1")
    procs = [
        subprocess.Popen([PY, "-m", "uvicorn", "app.main:app", "--port", "8000"], cwd=ROOT / "backend",
                         env=env, stdout=open(log_dir / "backend.log", "w"), stderr=subprocess.STDOUT),
        subprocess.Popen([PY, "-m", "streamlit", "run", "frontend/app.py", "--server.port", "8501",
                          "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT,
                         env=env, stdout=open(log_dir / "frontend.log", "w"), stderr=subprocess.STDOUT),
    ]
    wait_http("http://localhost:8000/health")
    wait_http("http://localhost:8501")
    return procs


def inventory(page) -> list[dict]:
    return page.evaluate("""() => [...document.querySelectorAll(
      '[data-testid="stSelectbox"],[data-testid="stCheckbox"],[data-testid="stSlider"],[data-testid="stFileUploader"],[data-testid="stButton"],[data-testid="stLinkButton"],[data-testid="stImage"],[data-testid="stCaptionContainer"],[data-testid="stPlotlyChart"],iframe,h1,h2,h3,.panel-title,.panel-caption,.metric-card')]
      .map(e => {const r=e.getBoundingClientRect(); return {kind:e.getAttribute('data-testid')||e.tagName.toLowerCase()+(e.className?'.'+String(e.className).split(' ')[0]:''),
        text:(e.innerText||e.getAttribute('aria-label')||'').trim().slice(0,160), x:Math.round(r.x), y:Math.round(r.y+scrollY), w:Math.round(r.width), h:Math.round(r.height)}})""")


def panel_shot(page, path: Path) -> None:
    panel = page.locator('[data-testid="stPlotlyChart"], iframe').first
    if panel.count():
        panel.scroll_into_view_if_needed()
        page.wait_for_timeout(1500)
        panel.screenshot(path=str(path))


def main() -> int:
    out = ROOT / sys.argv[1]
    images = [ROOT / p if not Path(p).is_absolute() else Path(p) for p in sys.argv[2:]]
    out.mkdir(parents=True, exist_ok=True)
    procs = [] if os.getenv("CAPTURE_EXTERNAL") else start_stack(out)
    from playwright.sync_api import sync_playwright

    report = {"states": []}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11"])
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            console = []
            page.on("console", lambda m: console.append(f"{m.type}: {m.text}"))
            page.goto("http://localhost:8501", wait_until="networkidle")
            page.wait_for_timeout(4000)
            page.screenshot(path=str(out / "00_empty.png"), full_page=True)
            report["states"].append({"state": "empty", "widgets": inventory(page)})
            for idx, img in enumerate(images, 1):
                t0 = time.time()
                page.set_viewport_size({"width": 1920, "height": 1080})
                page.locator('input[type="file"]').set_input_files(str(img))
                spinner = page.get_by_text("Waiting for the backend to analyze the panorama")
                try:
                    spinner.wait_for(timeout=60_000)
                except Exception:  # noqa: BLE001 - very fast runs may skip the spinner
                    pass
                spinner.wait_for(state="detached", timeout=900_000)
                page.get_by_text("Backend panorama analysis completed.").wait_for(timeout=60_000)
                page.wait_for_timeout(8000)
                elapsed = time.time() - t0
                tag = f"{idx:02d}_{img.stem}"
                panel_shot(page, out / f"{tag}_3d_panel_top.png")
                full_height = page.evaluate("""() => { const m = document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main');
                    return Math.max(document.body.scrollHeight, m ? m.scrollHeight : 0); }""")
                page.set_viewport_size({"width": 1920, "height": int(min(max(full_height, 1080), 9000))})
                page.wait_for_timeout(5000)
                page.screenshot(path=str(out / f"{tag}_result.png"), full_page=True)
                errors = page.locator('[data-testid="stException"], [data-testid="stAlert"] >> text=failed').count()
                report["states"].append({"state": f"result:{img.name}", "seconds": round(elapsed, 1),
                                         "error_elements": errors, "widgets": inventory(page)})
            report["console"] = console[-200:]
            browser.close()
    finally:
        for proc in procs:
            proc.terminate()
    (out / "inventory.json").write_text(json.dumps(report, indent=2))
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
