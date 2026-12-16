# HiFi decisions and assumptions

Each entry: decision, why, and what would change it.

1. **Personal repo only until the end.** The owner chose to build on his own history in
   `Rameshwor34/Depth-estimation-using-mono-camera` and offer the result to the team repo as a
   PR later. Team `main` (`f2092a9`, "Restore main to local version") no longer contains this
   history; nothing is pushed to the team repo in this run, so no teammate work is overwritten.
2. **GPU steps run on the owner's laptop** through `scripts/win/run.bat`, launched from File
   Explorer; editing and CPU unit tests run in a Linux shell on the same folder. Neither shell
   can reach the other's localhost, so every GPU script writes its results into the repo.
3. **jado.jpg is the "original church panorama".** Its per-face depth ranges reproduce the
   brief's observed-defects list to two decimals (AUDIT.md). The image named in the brief was
   not found elsewhere in the reachable folder.
4. **`room.png` (1774×887) from `docs/_assets/inputs/`** is used as an extra small 2:1 check.
5. **Test baseline:** the documented root command failed at import (`app`, `exif_extractor`);
   a root `conftest.py` fixes the path. Baseline after that: 800 passed, 1 failed (stale
   frontend assertion missing `scene_mode`), fixed → 801 passed.
6. **Upload fix:** the frontend container user had `HOME=/nonexistent`. Fixed in the
   Dockerfile (`--home /home/app`, `ENV HOME`) and compose (`HOME=/tmp` for the frontend
   service). Docker Desktop's engine was not running at the time, so the in-container repro is
   pending (PROGRESS.md).
7. **Fixed-camera before/after renders** use one offline/three.js harness for both the old PLY
   (per-vertex colour) and the new GLB, so cameras are identical by construction.
8. **Playwright uses the installed Google Chrome** (`channel="chrome"`); Playwright's own
   browser download was missing.
9. **Texture = original ERP pixels in tiles** (2048 px tiles for high, 4096 for ultra) instead
   of resampled cube faces: UVs are the vertex's own ERP coordinate, so no resampling at all
   except the narrow polar rings (fallback primitive). Brief allows "faces or tiles".
10. **Viewer inside an iframe served by the backend** (`/viewer`, three.js r171 vendored), driven
    by the existing widgets through the URL hash so widget changes never reload the GLB. The
    browser needs the published backend address: `BACKEND_PUBLIC_URL` (defaults to
    `http://localhost:8000` when `BACKEND_URL` points at the Docker service name).
11. **Evaluation servers bind 127.0.0.1:8899**: on the laptop other processes (Docker Desktop
    relays, PIDs 6072/984) listen on `[::]:8000`/`[::1]:8000`, and Chrome resolved `localhost`
    to them (404s). Recorded in `logs/phaseC_run.txt`.
12. **Tests default to `DEPTHROOM_QUALITY=standard`** (root conftest) so existing API tests keep
    exercising the unchanged pipeline; HiFi tests call the HiFi code directly.
