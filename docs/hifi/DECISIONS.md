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
18. **Background layer (Phase F).** `background_primitives()` meshes the far envelope behind near-side
    depth edges (pushed back 0.4 % against z-fighting) and exports it as a separate `inpainted` GLB node
    (`measured: false`); DEPTHROOM_HIFI_BACKGROUND=0 disables it. Correction to a first diagnosis: a
    diagnostic script that ignored the viewer's alpha counted the cut strips as 65 % of the error, but
    eval_hifi.py masks transparent pixels, so the strips were never scored. With a fully inpainted
    texture the layer *lowered* PSNR (church 28.7 → 27.3 dB, jado 39.1 → 36.2 dB) because the strips
    became scored, wrong pixels. Fix: the layer texture keeps the ORIGINAL pixels on a rim of ~3 geometry
    cells (that is exactly what the capture point sees through a strip) and uses Telea inpainting only
    in the interior hidden behind the object.
19. **Polar caps use gnomonic textures.** The real cause of the weak down/up views (23.8 dB / SSIM 0.79
    down on church): ERP UVs near the poles are stretched by 1/cos(lat), mip selection exceeds the 16×
    anisotropy limit and the GPU blurs. Triangles beyond |lat| > 55° are textured from a straight-down /
    straight-up gnomonic view sampled at ≥ the source's angular resolution (1965 px for 8K); the
    downscaled whole-panorama fallback is no longer needed for full panoramas.
20. **Viewer mip LOD bias −0.75.** Trilinear mip selection errs towards blur. Swept on church_meeting_room
    (Phase F mesh, linear-light reference, mean of six 90° views): bias 0 → 29.8 dB, −0.5 → 31.8 dB,
    −0.75 → 32.2 dB / 0.950, −1.0 → 31.7 dB (aliasing begins). −0.75 is the fidelity optimum; 16×
    anisotropic filtering stays on. `#lodbias=` overrides it in the viewer URL.
21. **Object refinement** crops (≤ 24, by confidence, 4°–80° objects) come from the same COCO + YOLO-World
    detections the six-view panel shows; a crop is accepted only if its scale vs the fused solution is
    within 0.33–3 and its ring residual ≤ 5 %. YOLO-World needs `clip` (ultralytics fork) — in requirements.
22. **Background layer is visibility-driven.** The observed mesh's kept triangles are rasterised in
    texture space (`observed_cover`); every direction it leaves open (cut strips, also *inside* objects
    such as a table edge vs its top) gets layer geometry, textured with the ORIGINAL pixel (exact from the
    capture point), and inpainted colour is used only where the observed surface hides the layer. This
    replaced the fixed 3-cell rim, which left inpainted smears visible through wider strips (church
    detail_a 23.4 dB → 32.2 dB) and black slivers at chair edges. Coverage of every view is now 100 %.
23. **Reference area-averaging happens in linear light.** The GPU filters sRGB textures in linear space;
    averaging gamma-encoded values darkens high-contrast texture (carpet −6 grey levels), which had been
    scored as viewer error. Church Phase F, bias −0.5: mean 30.23 dB / 0.932 (gamma ref) → 31.82 / 0.939
    (linear ref). Thresholds unchanged. EVAL_LODBIAS=<v> overrides the viewer bias for sweeps.

24. **Cube-face frame (pinned 16 Dec, `backend/tests/hifi/test_six_view_geometry.py`).** World
    +Y up, +Z front, +X right. Every face in `CUBE_BASES` satisfies `right × up = forward`
    (one left-handed camera frame for all six faces: OpenCV x-right / z-forward with image y
    flipped so row 0 is up). Pixel centres at `(i + 0.5) / N` (no align_corners). The shared
    cube edge lies exactly on the outer pixel boundary of both faces. The three.js viewer
    (right-handed, camera looks along −Z) receives world-frame vertices, so no face frame
    reaches it. Change only with a written reason and an updated test.
25. **Legacy edge aligner gap (finding, not changed).** On analytic box and cylinder rooms
    with pure per-face scale errors (±25 %) and zero noise, `align_depth_maps` with its default
    `gradient_damping=1.0` leaves a worst-pair median disagreement of 5.7 % (down-face edges):
    the per-face tilt terms absorb part of a pure scale error. `gradient_damping=100, stride=1`
    brings it to 1.2–1.4 %. The standard pipeline and its equivalence tests depend on the
    default, so it is left unchanged; it matters to HiFi only in `DEPTHROOM_HIFI_DEPTH=cube` and
    in the DAP-failure fallback prior. Pinned by a strict xfail. Evidence:
    `docs/hifi/six_views/validation_synthetic.json`.
26. **Cloud CPU runs are labelled as such.** The 16 Dec Duet session ran on a Linux cloud
    container (Python 3.13, torch CPU from PyPI, no GPU, no weights, no panoramas_8k). Its test
    counts are not the laptop's; GPU-gated and panorama-marked tests skip there.
