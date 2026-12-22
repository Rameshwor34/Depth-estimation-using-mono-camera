<div align="center">

# DepthRoom

[**Open website**](https://rameshwor34.github.io/Depth-estimation-using-mono-camera/)

### One 360° photo in, a walkable textured 3D room out.

Monocular panorama-to-3D reconstruction: metric depth, object detection and a textured mesh from a single equirectangular image.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![three.js](https://img.shields.io/badge/three.js-r171%20viewer-000000?logo=threedotjs&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-853%20passed-2EA44F)

[Demo](#-demo) · [Results](#-results) · [How it works](#-how-it-works) · [Quick start](#-quick-start) · [API](#-api) · [Roadmap](#-roadmap)

</div>

---

## 🎬 Demo

[![Play DepthRoom • Live ballroom walkthrough • 4:04 • 1080p](docs/assets/readme/demo_title_screen.jpg)](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4)

[▶ Play the 1080p walkthrough](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4) · **4:04** · 1920 × 1080 · 30 fps · 16.64 MB playback copy

The demo starts with a recorded localhost upload of the 8192 × 4096 ballroom panorama. A separate, previously generated result from the same panorama is replayed in the live dashboard: use Free rotate to orbit and zoom around the exterior, switch inside, and inspect the viewer controls and depth maps. It follows with the café example, applications, limitations, and brief figures for the reconstruction pipeline and research scope.

<details>
<summary>Chapters</summary>

| Time | On screen |
| --- | --- |
| [00:00](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=0) | Title and credits |
| [00:17](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=17) | Actual localhost ballroom upload |
| [00:27](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=27) | Processing (real 149.4 s run, wait shortened) |
| [00:41](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=41) | Free rotate: orbit and zoom on the archived ballroom result |
| [01:01](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=61) | Inside view of the ballroom reconstruction |
| [01:22](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=82) | Viewer controls: RGB, depth, height and detections |
| [01:50](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=110) | Scroll the six analyzed views |
| [02:04](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=124) | Separate diagnostic depth maps |
| [02:20](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=140) | Café example |
| [02:35](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=155) | Applications |
| [03:15](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=195) | Limitations |
| [03:28](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=208) | Reconstruction pipeline figure |
| [03:42](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=222) | Research scope and measured latency |
| [03:56](https://cdn.jsdelivr.net/gh/Rameshwor34/Depth-estimation-using-mono-camera@d62bdc4d4c64e5a1ce5d2dab8f1673c12be9d2fe/docs/DepthRoom_Demo_web.mp4#t=236) | Closing credits and both repositories |

</details>

**What the two runs measured.** The real upload footage is from an RTX 5060 laptop run that took **149.4 s** from upload to analysis completion. The viewer and controls replay a separately archived successful ballroom result from a **137.3 s** run that included model loading and the local API response. The replay does not rerun inference. The upload wait is shortened in the edit. The archived viewer replay was captured at 720p and scaled to fit the 1080p export.

The false-color displays are estimated depth, not ground truth. A single image cannot recover geometry it never saw, and mirrors, glass and thin or occluded details can still be unreliable.

### Faster mesh construction

Preparing wrapped sampling grids once per mesh reduced a single 1536 × 768 carpentry-shop mesh build from **13.02 s to 0.52 s** on the development laptop. All 1,501,980 triangles, positions and texture coordinates matched exactly. This stage timing excludes inference, post-processing and export.

### Checking gaps near the seam and poles

A 360° panorama wraps horizontally. Background depth and texture now use samples from both ends of the image. Near the ceiling and floor, mesh rings have fewer vertices. The fill extends far enough along each ring to support triangles on both sides of a cut. Estimated surfaces stay in the separate `inpainted` GLB node.

We replayed six saved radial depth maps at 512 × 256 and rasterized the observed and background triangles in panorama coordinates at 2048 × 1024. We excluded four rows at each pole where texture coordinates converge. The counts below are uncovered sample pixels from the capture point, before export and simplification.

| Scene | Before | After |
| --- | ---: | ---: |
| En suite | 273 | 0 |
| Church meeting room | 242 | 0 |
| Carpentry shop 01 | 217 | 0 |
| Ballroom | 0 | 0 |
| Church museum | 0 | 0 |
| Glasshouse interior | 0 | 0 |

Run `python scripts/hifi/check_coverage.py path/to/room_range.npy` on a finite, positive 2:1 radial depth array. The [coverage check](scripts/hifi/check_coverage.py) uses saved predictions, so it does not require model weights. The six local arrays are outside the repo.

This checks angular coverage only. A filled pixel can still have incorrect depth. Mirrors, glass and surfaces hidden behind furniture remain difficult. The next check is to compare against a second camera position and measured room dimensions.

---

## ✨ Highlights

- **Single-image input.** Any 2:1 equirectangular panorama up to 16K, including partial panoramas (vertical coverage is detected) and tilted captures (gravity is estimated).
- **Fused metric depth.** 18 tangent views at 105° through **MoGe-2 ViT-L** for local detail, anchored to a whole-sphere **Depth Any Panoramas (DAP)** prior, merged in the gradient domain.
- **Textured GLB, not just points.** The mesh is textured with the original panorama pixels (2048 or 4096 px tiles) and gnomonic polar caps, so floors and ceilings stay sharp.
- **Occlusion-aware.** Depth discontinuities are cut, and a visibility-driven background layer fills what objects hide; it is exported as a separate `inpainted` node so it is never mistaken for measured geometry.
- **Open-vocabulary objects.** COCO YOLO plus **YOLO-World** (pews, altars, chandeliers, picture frames and more), with per-object depth refinement.
- **Interactive viewer.** A vendored three.js r171 viewer runs inside the Streamlit dashboard; measured at 72–144 FPS on an RTX 5060 Laptop GPU (144 is the display cap).
- **Measured, not eyeballed.** Every phase is scored by re-rendering the mesh against the source panorama (PSNR / SSIM over six 90° views), with the evidence committed under [`docs/hifi/`](docs/hifi/).

---

## 📊 Results

[Adaptive depth experiments and benchmark data](docs/adaptive_depth.md) cover the optional High and Ultra modes. On 100 development panoramas, `boundary` lowered mean aligned depth error by 14.6% relative to cached full fusion, with similar average edge F1. The faster-path candidate `adaptive` skips tangent inference and gives up some edge detail. The default remains `fused`.

[Hybrid mode and final mesh coverage](docs/hybrid.md) combine ten tangent views with adaptive global depth. In a reduced-resolution pilot, median reconstruction time was 17.4 seconds versus 46.3 for boundary mode on three real rooms. These timings exclude global inference. The coverage test includes the inpainted layer.

<div align="center">
<img src="docs/assets/readme/jado_progression.jpg" alt="Same camera, three pipelines: standard, Phase C textured mesh, Phase D fused depth" width="100%">
<br><sub>Same fixed camera on the <code>jado</code> church panorama: the standard point-mesh, the Phase C textured mesh, and Phase D fused depth.</sub>
</div>

### Reprojection fidelity

Mean over six 90° views rendered from the capture point, compared with the source panorama. Targets: **≥ 32 dB PSNR** and **≥ 0.95 SSIM**.

| Scene | Phase D | Phase E | Phase F |
|---|:---:|:---:|:---:|
| `church_meeting_room` | 23.69 dB / 0.763 | 23.66 dB / 0.764 | **32.21 dB / 0.950** |
| `jado` | 39.15 dB / 0.983 | 39.06 dB / 0.983 | **38.29 dB / 0.980** |

<sub>Phase F also moved the reference to linear-light area averaging (<a href="docs/hifi/DECISIONS.md">DECISIONS 23</a>), so part of the church gain comes from a fairer reference; at the same viewer settings that change alone was worth about 1.6 dB. Church horizontal views reach 32.4–35.5 dB; the up view (29.8 dB) and down view (27.6 dB) are still below target.</sub>

### Other measurements

| What | Before | After |
|---|:---:|:---:|
| `jado` p95 depth consistency between views (Phase E) | 106 % | **6.9 %** |
| `jado` mesh size in the viewer (Phase C) | 3.19 M triangles · 65.6 MB | **1.28 M triangles · 29.0 MB** |
| Six-view geometry, analytic rooms: shared-edge depth agreement | — | **0.03 %** median |
| Panorama → cube → panorama round trip | — | **0.007 px** mean, 0.019 px p95 |

<details>
<summary><b>Phase F close-up: source panorama vs viewer render</b></summary>
<br>
<img src="docs/assets/readme/jado_phaseF_source_vs_viewer.jpg" alt="Source panorama crop next to the Phase F viewer render of the same region" width="100%">
</details>

<details>
<summary><b>Six cube views: detections and depth before and after HiFi</b> (<code>church_meeting_room</code>)</summary>
<br>
<img src="docs/assets/readme/church_six_views.jpg" alt="Front, right, back, left, up and down views with detections and depth, before and after" width="100%">
<br><sub>Columns: RGB with detections before, after; depth before, after. Full-resolution versions for three scenes are in <a href="docs/hifi/six_views/">docs/hifi/six_views/</a>.</sub>
</details>

---

## 🧠 How it works

DepthRoom has two paths behind the same API and dashboard. `DEPTHROOM_QUALITY=high` (the default) or `ultra` runs the HiFi path; `standard` runs the original six-face pipeline.

```mermaid
flowchart LR
    A[360° panorama<br/>up to 16K] --> B[Coverage + gravity<br/>estimation]
    B --> C[18 tangent views<br/>105° FOV]
    C --> D[MoGe-2 ViT-L<br/>local depth]
    B --> E[DAP<br/>global prior]
    D --> F[Per-view 3×3<br/>scale/shift grid]
    E --> F
    F --> G[Gradient-domain<br/>merge · CG solve]
    G --> H[Sphere mesh +<br/>discontinuity cuts]
    H --> I[Cleanup +<br/>adaptive density]
    B --> J[YOLO + YOLO-World<br/>objects]
    J --> K[Object depth<br/>refinement]
    K --> I
    I --> L[Background layer<br/>+ nadir inpaint]
    L --> M[Textured GLB<br/>ERP tiles + polar caps]
    M --> N[three.js viewer<br/>in Streamlit]
```

| Stage | What happens | Code |
|---|---|---|
| **Input** | Validates the panorama, detects vertical coverage, estimates gravity and levels the image | [`hifi/inputs.py`](backend/app/hifi/inputs.py) |
| **Views** | Gnomonic tangent views and the pinned cube frame (+Y up, +Z front, +X right) | [`hifi/projection.py`](backend/app/hifi/projection.py), [`hifi/views.py`](backend/app/hifi/views.py) |
| **Depth** | MoGe-2 per view, DAP for the whole sphere, per-view bilinear correction, gradient-domain fusion | [`hifi/depth_models.py`](backend/app/hifi/depth_models.py), [`hifi/fusion.py`](backend/app/hifi/fusion.py) |
| **Mesh** | Range map to sphere mesh, cuts at depth edges and grazing angles, cleanup and decimation | [`hifi/mesh.py`](backend/app/hifi/mesh.py), [`hifi/cleanup.py`](backend/app/hifi/cleanup.py) |
| **Objects** | COCO + open-vocabulary detection, accepted only if scale and ring residual agree with the fused depth | [`hifi/objects.py`](backend/app/hifi/objects.py) |
| **Texture** | Original panorama pixels as tiles, gnomonic polar caps, background layer | [`hifi/texture.py`](backend/app/hifi/texture.py), [`hifi/glb.py`](backend/app/hifi/glb.py) |
| **Viewer** | three.js r171 served at `/viewer`, mip LOD bias −0.75, 16× anisotropic filtering | [`app/static/viewer/`](backend/app/static/viewer/) |

The reasoning behind each choice, including what was tried and rejected, is in [`docs/hifi/DECISIONS.md`](docs/hifi/DECISIONS.md).

<details>
<summary><b>Standard pipeline</b> (<code>DEPTHROOM_QUALITY=standard</code>)</summary>
<br>

1. **Project** the panorama into six 90° cube faces.
2. **Analyze** each face with YOLO and Depth Anything V2 (metric, ViT-B Hypersim).
3. **Constrain** depth with a room-layout prior: cross-face scale reconciliation, room-height prior, plane snapping for floor, ceiling and walls, occlusion-aware background layers.
4. **Reconstruct** layered PLY point clouds and surface meshes with normals, depth-edge filtering and seam welding.

</details>

---

## 🚀 Quick start

### Requirements

- Python 3.11 or newer.
- An NVIDIA GPU is recommended for the HiFi path. CPU works but is slow.
- MoGe-2 and DAP weights download on first use into the git-ignored `backend/weights/` cache. The standard path expects `backend/weights/yolo/yolov8n.pt` and `backend/weights/depth_anything_v2/depth_anything_v2_metric_hypersim_vitb.pth`.
- Docker Engine with Compose v2, if you want containers.

### Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Terminal 1: backend
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

# Terminal 2: dashboard
python -m streamlit run frontend\app.py
```

Open the dashboard at http://localhost:8501. The API docs are at http://localhost:8000/docs.

### Run with Docker

```powershell
docker compose up --build                                                   # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build   # NVIDIA GPU
```

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DEPTHROOM_QUALITY` | `high` | `standard`, `high` (18 views, 518 px input, 1536 px geometry) or `ultra` (770 px input, 2304 px geometry, 4096 px textures) |
| `DEPTHROOM_DEVICE` | auto | Force `cuda` or `cpu` |
| `DEPTHROOM_MOGE_MODEL` | `microsoft/moge-2-vitl-normal` | Local depth model |
| `DEPTHROOM_DAP_DIR` | `backend/weights/dap` | DAP weights folder |
| `DEPTHROOM_OPEN_VOCAB` | `1` | `0` turns YOLO-World off |
| `DEPTHROOM_HIFI_BACKGROUND` | `1` | `0` turns the background layer off |
| `BACKEND_PUBLIC_URL` | `http://localhost:8000` | Address the browser uses to load the viewer |

---

## 🔌 API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/api/panorama/analyze` | Full reconstruction. Form fields: `file` (JPEG/PNG) and optional `room_height_m` (2.0–5.0, default 2.6) |
| `POST` | `/api/panorama/project` | Six perspective views only |
| `GET` | `/api/mesh/{filename}` | Textured GLB from the HiFi path |
| `GET` | `/api/pointcloud/{filename}` | PLY point cloud or surface mesh |
| `GET` | `/api/diagnostics/{artifact_id}` | Depth maps and a JSON manifest as a ZIP |
| `POST` | `/api/analyze` | YOLO detection on a single image |
| `GET` | `/viewer` | The three.js viewer page |

> [!WARNING]
> The API has no authentication. Keep it on localhost or behind an access-control layer.

---

## 🧪 Testing

```powershell
$env:PYTHONPATH = "$PWD\backend;$PWD\EXIF pipeline\src"
python -m pip install -r requirements-test.txt
python -m pytest -q -p no:cacheprovider backend\tests frontend\tests "EXIF pipeline\tests"
```

Tests default to `DEPTHROOM_QUALITY=standard` so the API tests keep covering the original pipeline; HiFi tests call the HiFi code directly. The last full run on the RTX 5060 laptop passed **853** tests (recorded before the final Phase F commits); the HiFi suite passes on the current main with one known gap kept as a strict expected failure ([DECISIONS 25](docs/hifi/DECISIONS.md)). Tests marked `panoramas` need the local `panoramas_8k/` folder and are skipped without it.

---

## 🗺️ Roadmap

| Phase | Scope | Status |
|---|---|:---:|
| A | Audit and baseline metrics on the standard pipeline | ✅ |
| B | Input handling: coverage, gravity, up to 16K | ✅ |
| C | Textured GLB and three.js viewer | ✅ |
| D | MoGe-2 + DAP depth fusion | ✅ |
| 0B | Six cube views at source resolution, detections and depth panel | ✅ |
| 5A | Analytic six-view geometry validation | ✅ |
| E | Mesh cleanup, silhouettes, adaptive density | ✅ |
| F | Background layer, YOLO-World, polar caps, viewer tuning | ✅ |
| — | Up/down views to the 32 dB target | 🔄 |
| — | Performance evaluation on the GPU | ⏳ |

Progress notes and evidence for every phase are in [`docs/hifi/PROGRESS.md`](docs/hifi/PROGRESS.md).

---

## 📁 Repository structure

```text
backend/
  app/
    api/routes.py        FastAPI endpoints
    hifi/                HiFi path: inputs, views, depth fusion, mesh, objects, texture, GLB
    vision/              Standard path: projection, detection, depth, room layout, meshing
    static/viewer/       three.js viewer
  tests/                 Backend tests (tests/hifi for the HiFi path)
frontend/app.py          Streamlit dashboard
scripts/                 Evaluation, rendering and batch tools (scripts/hifi, eval_hifi.py)
docs/
  hifi/                  PROGRESS, DECISIONS, AUDIT and per-phase evidence
  engineering/           Optimisation log and technical decisions
  testing/               Test strategy and validation report
```

---

## ⚠️ Known limitations

- Monocular depth has no true scale. Room height is a prior you set, not a measurement.
- One panorama cannot see behind objects; the background layer fills those regions and is marked as inpainted.
- Up and down views on `church_meeting_room` are still below the 32 dB / 0.95 target.
- Mirrors, glass, dark and textureless surfaces reduce depth quality.
- **Licence note:** MoGe-2 weights are CC BY-NC-SA 4.0 (non-commercial). Check the LICENSE shipped with the DAP checkpoint. The local copy lists CC BY-NC 4.0. Revisit before any commercial use.

---

## 📚 References

<div align="center">

![papers](https://img.shields.io/badge/papers-25-2ea44f?style=flat-square) ![A*](https://img.shields.io/badge/CORE-A%2A-blue?style=flat-square) ![Q1](https://img.shields.io/badge/journals-Q1-8a2be2?style=flat-square) ![open access](https://img.shields.io/badge/PDF-open%20access-orange?style=flat-square)

</div>

The 25 peer-reviewed papers behind DepthRoom, all from A\* venues (CVPR, ICCV, ECCV, NeurIPS) or Q1 journals (IEEE TPAMI, ACM TOG). **Click any title to open the paper's PDF** from its official open-access source (CVF Open Access, NeurIPS Proceedings, ECVA or arXiv).

### 🌐 360° panoramic depth estimation

| # | Paper | Venue | Rank |
|:-:|:--|:-:|:-:|
| 1 | 📄 [**360MonoDepth: High-Resolution 360° Monocular Depth Estimation**](https://openaccess.thecvf.com/content/CVPR2022/papers/Rey-Area_360MonoDepth_High-Resolution_360deg_Monocular_Depth_Estimation_CVPR_2022_paper.pdf)<br><sub>M. Rey-Area, M. Yuan, C. Richardt</sub> | CVPR 2022 | A* |
| 2 | 📄 [**Depth Anywhere: Enhancing 360 Monocular Depth Estimation via Perspective Distillation and Unlabeled Data Augmentation**](https://proceedings.neurips.cc/paper_files/paper/2024/file/e6c2e85db1f1039177c4495ccd399ac4-Paper-Conference.pdf)<br><sub>N.-H. Wang, Y.-L. Liu</sub> | NeurIPS 2024 | A* |
| 3 | 📄 [**Depth Any Panoramas: A Foundation Model for Panoramic Depth Estimation**](https://openaccess.thecvf.com/content/CVPR2026/papers/Lin_Depth_Any_Panoramas_A_Foundation_Model_for_Panoramic_Depth_Estimation_CVPR_2026_paper.pdf)<br><sub>X. Lin, M. Song, D. Zhang, W. Lu, H. Li, B. Du, M.-H. Yang, T. Nguyen, L. Qi</sub> | CVPR 2026 | A* |
| 4 | 📄 [**PanDA: Towards Panoramic Depth Anything with Unlabeled Panoramas and Möbius Spatial Augmentation**](https://openaccess.thecvf.com/content/CVPR2025/papers/Cao_PanDA_Towards_Panoramic_Depth_Anything_with_Unlabeled_Panoramas_and_Mobius_CVPR_2025_paper.pdf)<br><sub>Z. Cao et al.</sub> | CVPR 2025 | A* |
| 5 | 📄 [**Elite360D: Towards Efficient 360 Depth Estimation via Semantic- and Distance-Aware Bi-Projection Fusion**](https://openaccess.thecvf.com/content/CVPR2024/papers/Ai_Elite360D_Towards_Efficient_360_Depth_Estimation_via_Semantic-_and_Distance-Aware_CVPR_2024_paper.pdf)<br><sub>H. Ai, L. Wang</sub> | CVPR 2024 | A* |
| 6 | 📄 [**BiFuse++: Self-supervised and Efficient Bi-projection Fusion for 360° Depth Estimation**](https://arxiv.org/pdf/2209.02952)<br><sub>F.-E. Wang, Y.-H. Yeh, Y.-H. Tsai, W.-C. Chiu, M. Sun</sub> | IEEE TPAMI 2023 | Q1 |
| 7 | 📄 [**OmniFusion: 360 Monocular Depth Estimation via Geometry-Aware Fusion**](https://openaccess.thecvf.com/content/CVPR2022/papers/Li_OmniFusion_360_Monocular_Depth_Estimation_via_Geometry-Aware_Fusion_CVPR_2022_paper.pdf)<br><sub>Y. Li, Y. Guo et al.</sub> | CVPR 2022 | A* |
| 8 | 📄 [**PanoFormer: Panorama Transformer for Indoor 360° Depth Estimation**](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136610193.pdf)<br><sub>Z. Shen, C. Lin et al.</sub> | ECCV 2022 | A* |
| 9 | 📄 [**EGformer: Equirectangular Geometry-biased Transformer for 360 Depth Estimation**](https://openaccess.thecvf.com/content/ICCV2023/papers/Yun_EGformer_Equirectangular_Geometry-biased_Transformer_for_360_Depth_Estimation_ICCV_2023_paper.pdf)<br><sub>I. Yun et al.</sub> | ICCV 2023 | A* |

### 🧭 Monocular depth and geometry foundation models

| # | Paper | Venue | Rank |
|:-:|:--|:-:|:-:|
| 10 | 📄 [**Depth Anything V2**](https://proceedings.neurips.cc/paper_files/paper/2024/file/26cfdcd8fe6fd75cc53e92963a656c58-Paper-Conference.pdf)<br><sub>L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, H. Zhao</sub> | NeurIPS 2024 | A* |
| 11 | 📄 [**MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images with Optimal Training Supervision**](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_MoGe_Unlocking_Accurate_Monocular_Geometry_Estimation_for_Open-Domain_Images_with_CVPR_2025_paper.pdf)<br><sub>R. Wang et al.</sub> | CVPR 2025 | A* |
| 12 | 📄 [**MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details**](https://proceedings.neurips.cc/paper_files/paper/2025/file/336572db3e99930814d6b328d4220cb6-Paper-Conference.pdf)<br><sub>R. Wang et al.</sub> | NeurIPS 2025 | A* |

### 🖼️ Single-image and panorama view synthesis

| # | Paper | Venue | Rank |
|:-:|:--|:-:|:-:|
| 13 | 📄 [**3D Photography using Context-aware Layered Depth Inpainting**](https://openaccess.thecvf.com/content_CVPR_2020/papers/Shih_3D_Photography_Using_Context-Aware_Layered_Depth_Inpainting_CVPR_2020_paper.pdf)<br><sub>M.-L. Shih, S.-Y. Su, J. Kopf, J.-B. Huang</sub> | CVPR 2020 | A* |
| 14 | 📄 [**SynSin: End-to-end View Synthesis from a Single Image**](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wiles_SynSin_End-to-End_View_Synthesis_From_a_Single_Image_CVPR_2020_paper.pdf)<br><sub>O. Wiles, G. Gkioxari, R. Szeliski, J. Johnson</sub> | CVPR 2020 | A* |
| 15 | 📄 [**Single-View View Synthesis with Multiplane Images**](https://openaccess.thecvf.com/content_CVPR_2020/papers/Tucker_Single-View_View_Synthesis_With_Multiplane_Images_CVPR_2020_paper.pdf)<br><sub>R. Tucker, N. Snavely</sub> | CVPR 2020 | A* |
| 16 | 📄 [**Worldsheet: Wrapping the World in a 3D Sheet for View Synthesis from a Single Image**](https://openaccess.thecvf.com/content/ICCV2021/papers/Hu_Worldsheet_Wrapping_the_World_in_a_3D_Sheet_for_View_ICCV_2021_paper.pdf)<br><sub>R. Hu, N. Ravi, A. C. Berg, D. Pathak</sub> | ICCV 2021 | A* |
| 17 | 📄 [**Layout-Guided Novel View Synthesis from a Single Indoor Panorama (PNVS)**](https://openaccess.thecvf.com/content/CVPR2021/papers/Xu_Layout-Guided_Novel_View_Synthesis_From_a_Single_Indoor_Panorama_CVPR_2021_paper.pdf)<br><sub>J. Xu, J. Zheng, Y. Xu, R. Tang, S. Gao</sub> | CVPR 2021 | A* |
| 18 | 📄 [**PERF: Panoramic Neural Radiance Field from a Single Panorama**](https://arxiv.org/pdf/2310.16831)<br><sub>G. Wang, P. Wang, Z. Chen, W. Wang, C. C. Loy, Z. Liu</sub> | IEEE TPAMI 2024 | Q1 |

### 🏗️ 3D scene generation and representation

| # | Paper | Venue | Rank |
|:-:|:--|:-:|:-:|
| 19 | 📄 [**DreamScene360: Unconstrained Text-to-3D Scene Generation with Panoramic Gaussian Splatting**](https://arxiv.org/pdf/2404.06903)<br><sub>S. Zhou et al.</sub> | ECCV 2024 | A* |
| 20 | 📄 [**Text2Room: Extracting Textured 3D Meshes from 2D Text-to-Image Models**](https://openaccess.thecvf.com/content/ICCV2023/papers/Hollein_Text2Room_Extracting_Textured_3D_Meshes_from_2D_Text-to-Image_Models_ICCV_2023_paper.pdf)<br><sub>L. Höllein, A. Cao, A. Owens, J. Johnson, M. Nießner</sub> | ICCV 2023 | A* |
| 21 | 📄 [**3D Gaussian Splatting for Real-Time Radiance Field Rendering**](https://arxiv.org/pdf/2308.04079)<br><sub>B. Kerbl, G. Kopanas, T. Leimkühler, G. Drettakis</sub> | ACM TOG 2023 (SIGGRAPH) | Q1 |

### 🗂️ Indoor 3D datasets

| # | Paper | Venue | Rank |
|:-:|:--|:-:|:-:|
| 22 | 📄 [**Structured3D: A Large Photo-realistic Dataset for Structured 3D Modeling**](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123540494.pdf)<br><sub>J. Zheng et al.</sub> | ECCV 2020 | A* |
| 23 | 📄 [**3D Semantic Parsing of Large-Scale Indoor Spaces (S3DIS)**](https://openaccess.thecvf.com/content_cvpr_2016/papers/Armeni_3D_Semantic_Parsing_CVPR_2016_paper.pdf)<br><sub>I. Armeni et al.</sub> | CVPR 2016 | A* |
| 24 | 📄 [**ScanNet++: A High-Fidelity Dataset of 3D Indoor Scenes**](https://openaccess.thecvf.com/content/ICCV2023/papers/Yeshwanth_ScanNet_A_High-Fidelity_Dataset_of_3D_Indoor_Scenes_ICCV_2023_paper.pdf)<br><sub>C. Yeshwanth, Y.-C. Liu, M. Nießner, A. Dai</sub> | ICCV 2023 | A* |

### 🔎 Open-vocabulary object detection

| # | Paper | Venue | Rank |
|:-:|:--|:-:|:-:|
| 25 | 📄 [**YOLO-World: Real-Time Open-Vocabulary Object Detection**](https://openaccess.thecvf.com/content/CVPR2024/papers/Cheng_YOLO-World_Real-Time_Open-Vocabulary_Object_Detection_CVPR_2024_paper.pdf)<br><sub>T. Cheng, L. Song, Y. Ge, W. Liu, X. Wang, Y. Shan</sub> | CVPR 2024 | A* |

---
## 🙏 Acknowledgements

[MoGe-2](https://github.com/microsoft/MoGe) · [Depth Any Panoramas](https://huggingface.co/Insta360-Research/DAP-weights) · [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [Ultralytics YOLO and YOLO-World](https://github.com/ultralytics/ultralytics) · [three.js](https://threejs.org/) · [FastAPI](https://fastapi.tiangolo.com/) · [Streamlit](https://streamlit.io/)

---

## 👥 Team

<div align="center">

| Role | Name |
|:--|:--|
| HiFi reconstruction, backend and this repository | [Rameshwor Poudel](https://github.com/Rameshwor34) |
| Team member | Abishek Bhandari |
| Team leader | Aarogya Parajuli |
| Team member | [Prayush Bikram Khadka](https://github.com/Pr4yush) |
| Project supervisor (teaching assistant) | Rakshya Lama Moktan |

Original project idea: Aarogya Parajuli

<br>
Built by <a href="https://github.com/Rameshwor34">Rameshwor Poudel</a>, Abishek Bhandari, Aarogya Parajuli and <a href="https://github.com/Pr4yush">Prayush Bikram Khadka</a> as part of the <b>Fusemachines AI Fellowship '26</b>.<br>
Supervised by <b>Rakshya Lama Moktan</b> (project supervisor and teaching assistant), with special thanks for always encouraging us.
</div>
