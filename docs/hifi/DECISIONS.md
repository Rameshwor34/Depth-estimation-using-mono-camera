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
13. **Phase D models (benchmarked on the RTX 5060, `docs/hifi/phaseD/bench_depth.json`):**
    local = MoGe-2 ViT-L (`microsoft/moge-2-vitl-normal`, told each view's true FOV), global =
    Depth Any Panoramas (DAP). Both downloaded on first use into the git-ignored weights cache.
    The original Depth Anything V2 metric (ViT-B Hypersim) remains the fallback.
    Licences: MoGe code MIT, **MoGe-2 weights CC BY-NC-SA 4.0 (non-commercial)** — acceptable for
    this fellowship project, must be revisited for commercial use; DAP weights Apache-2.0, its
    DINOv3 backbone code under Meta's DINOv3 licence. Depth Anything 3 was not benchmarked
    (time); the brief's "verify yourself" check found MoGe-2's original HF repo emptied and moved.
14. **DAP output** is treated as radial range: depth = prediction × 100 m (the repo's own
    visualisation maps 1.0 to 100 m). Partial panoramas are placed at their latitudes on a black
    sphere and cropped back.
15. **Per-view correction is a 3×3 bilinear grid of (a, b)** (the brief's fallback), because one
    affine pair left low-frequency error (median 3.9 %, p95 15 % on church_meeting_room).
16. **Data term of the gradient-domain merge** is the confidence-weighted blend of the aligned
    views (detail) with the global prior only filling gaps; the brief's μ(q − q_g) would pull fine
    detail towards the 1024-px global map.
17. **Reprojection reference is anti-aliased** (eval_hifi.py `reference()`): a 1024-px 90° view
    shows the 8K source at ~2× minification; point-sampled Lanczos aliases there, while the viewer
    (trilinear mipmaps) area-filters. The reference is rendered at ss× resolution
    (ss = ceil(source px/deg ÷ view px/deg), ≤ 4) and INTER_AREA-downsampled. Zoom views keep ss = 1.
    The thresholds (≥ 32 dB, ≥ 0.95) are unchanged. Measured on church_meeting_room front: SSIM 0.83 → 0.937.
18. **Silhouette gaps are filled by the Phase F background layer.** Diagnosis: 1.1 % of the front-view
    pixels (the strips cut at depth discontinuities) carried 65 % of the squared error (PSNR without them
    31.1 dB). `background_primitives()` meshes the far envelope behind near-side edges (pushed back 0.4 %
    to avoid z-fighting), textures it with the Telea-inpainted panorama, and exports it as a separate
    `inpainted` GLB node (`measured: false`). Disable with DEPTHROOM_HIFI_BACKGROUND=0.
