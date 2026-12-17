<div align="center">

# DepthRoom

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

<div align="center">

<a href="https://drive.google.com/file/d/1dX5zREi3bQyo-2YLfP_z45OxTsEW6p1F/view" title="Play DepthRoom_Demo.mp4 (3:00)">
  <img src="docs/assets/readme/demo_title_screen.jpg" alt="Play DepthRoom_Demo.mp4 (3:00)" width="85%">
</a>

<sub><b>DepthRoom_Demo.mp4</b> · 3:00 · click the thumbnail to watch the 3-minute demo in Google Drive's video player</sub>

</div>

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
- **Licence note:** MoGe-2 weights are CC BY-NC-SA 4.0 (non-commercial). DAP weights are Apache-2.0. Revisit before any commercial use.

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
| Team member | Aarogya Parajuli |
| Team member | [Prayush Bikram Khadka](https://github.com/Pr4yush) |
| Project supervisor (teaching assistant) | Rakshya Lama Moktan |

<br>
Built by <a href="https://github.com/Rameshwor34">Rameshwor Poudel</a>, Abishek Bhandari, Aarogya Parajuli and <a href="https://github.com/Pr4yush">Prayush Bikram Khadka</a> as part of the <b>Fusemachines AI Fellowship '26</b>.<br>
Supervised by <b>Rakshya Lama Moktan</b> (project supervisor and teaching assistant), with special thanks for always encouraging us.
</div>
