# DepthRoom — Monocular Panorama Reconstruction

DepthRoom is a monocular 360° panorama reconstruction system that transforms a single equirectangular image into six perspective views, estimates metric depth, detects objects, and reconstructs room geometry as downloadable 3D point clouds and surface meshes.

The system combines room-layout constraints, geometric plane estimation, occlusion-aware background reconstruction, depth-edge filtering, and mesh-seam welding to produce structured 3D outputs from panoramic imagery.

## Demo

Click the play button to watch the two-minute demo right here in the README:

<video src="docs/DepthRoom_Demo.mp4" controls width="100%" title="DepthRoom demo (2 minutes)"></video>

- [Open the demo video](docs/DepthRoom_Demo.mp4)
- [Download the MP4](docs/DepthRoom_Demo.mp4)

## Features

- **360° panorama projection** into six perspective views: front, right, back, left, up, and down.
- **Object detection** with YOLO on every projected view.
- **Metric depth estimation** with Depth Anything V2.
- **Room-layout constraints** with robust far-depth handling, cross-face depth-scale reconciliation, and a room-height prior.
- **Room-shell reconstruction** that snaps coherent depth regions to estimated floor, ceiling, and wall planes.
- **Occlusion-aware background reconstruction** behind detected foreground objects and furniture.
- **Layered point-cloud and surface-mesh generation** with normals, depth-edge filtering, and seam welding.
- **Interactive visualization** through the [Streamlit dashboard](frontend/app.py), with downloadable PLY geometry and ZIP depth diagnostics.
- **Docker support** with standard and GPU-oriented Compose configurations.

## How it works

1. **Project** — decode the uploaded equirectangular panorama and project it into six perspective views.
2. **Analyze** — run YOLO object detection and Depth Anything V2 metric depth estimation on each view.
3. **Constrain** — apply room-layout constraints, estimate the room shell, snap supported depth regions, and fill occlusion-aware background layers.
4. **Reconstruct** — build layered point clouds and meshes, weld seams, and return previews, downloads, and diagnostics to the dashboard.

```mermaid
flowchart LR
    U[User / 360° Panorama] --> F[Streamlit Frontend]
    F --> API[FastAPI Backend]
    API --> P[Panorama Projection]
    P --> V[Six Perspective Views]
    V --> Y[YOLO Object Detection]
    V --> D[Depth Anything V2]
    Y --> C[Room-Layout Constraints]
    D --> C
    C --> S[Room-Shell Estimation]
    S --> SN[Depth Snapping to Supported Planes]
    SN --> BG[Occlusion-Aware Background Estimation]
    BG --> PC[Layered Point-Cloud Reconstruction]
    BG --> M[Layered Surface-Mesh Reconstruction]
    PC --> N[Point-Cloud Filtering and Normals]
    M --> W[Seam Welding and Mesh Validation]
    N --> O2[PLY Point Cloud]
    W --> O[PLY Surface Mesh]
    O --> R[Reconstruction Diagnostics]
    O2 --> R
    R --> F
```

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | [Streamlit dashboard](frontend/app.py) |
| Backend API | FastAPI — [app entrypoint](backend/app/main.py), [API routes](backend/app/api/routes.py) |
| Image processing | OpenCV, Pillow, NumPy |
| Object detection | YOLO |
| Metric depth estimation | Depth Anything V2 |
| 3D reconstruction | Custom Python geometry and mesh modules in [backend/app/vision/](backend/app/vision/) |
| API validation | Pydantic |
| Testing | pytest |
| Deployment | Docker, Docker Compose — [docker-compose.yml](docker-compose.yml), [docker-compose.gpu.yml](docker-compose.gpu.yml) |
| Output formats | PLY (geometry), ZIP (depth diagnostics) |

## Repository structure

- [`frontend/app.py`](frontend/app.py) — Streamlit dashboard for uploads, previews, and downloads.
- [`backend/app/main.py`](backend/app/main.py) — FastAPI application entrypoint.
- [`backend/app/api/routes.py`](backend/app/api/routes.py) — API endpoints for analysis, reconstruction, and downloads.
- [`backend/app/vision/`](backend/app/vision/) — projection, depth, detection, room-layout, and reconstruction modules.
- [`backend/tests/`](backend/tests/) and [`frontend/tests/`](frontend/tests/) — automated test suites.
- [`docs/engineering/`](docs/engineering/) and [`docs/testing/`](docs/testing/) — engineering logs, decisions, and validation reports.
- [`requirements.txt`](requirements.txt) — Python dependencies.
- [`docs/DepthRoom_Demo.mp4`](docs/DepthRoom_Demo.mp4) — the two-minute demo video embedded above.

## Requirements

- Python 3.11 or newer, with pip and virtual-environment support.
- Model checkpoints under `backend/weights/`: `yolo/yolov8n.pt` and `depth_anything_v2/depth_anything_v2_metric_hypersim_vitb.pth`.
- Docker Engine with Docker Compose v2 for containerized execution (optional).
- An NVIDIA GPU is optional; GPU execution requires compatible drivers and a suitable PyTorch installation.

## Running locally on Windows

### 1. Create and activate the virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Start the FastAPI backend

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### 4. Start the Streamlit frontend

```powershell
python -m streamlit run frontend\app.py
```

### 5. Verify the services

| Service | Link |
|---|---|
| [Streamlit dashboard](http://localhost:8501) | http://localhost:8501 |
| [Backend health check](http://localhost:8000/health) | http://localhost:8000/health |
| [Interactive API docs](http://localhost:8000/docs) | http://localhost:8000/docs |

## Docker deployment

Standard deployment from the repository root:

```powershell
docker compose up --build
```

GPU-oriented deployment:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Stop the containers with `docker compose down`.

## API reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Backend health check |
| POST | `/api/analyze` | YOLO object detection on a single uploaded image |
| POST | `/api/panorama/analyze` | Full panorama-analysis and 3D reconstruction pipeline |
| GET | `/api/pointcloud/{filename}` | Download a generated PLY point cloud or surface mesh |
| GET | `/api/diagnostics/{artifact_id}` | Download depth maps with a JSON manifest |

`POST /api/panorama/analyze` accepts a JPEG/PNG `file` plus an optional `room_height_m` (default `2.6`, range 2.0–5.0 metres) and returns face previews, detections, depth-scale factors, PLY download URLs, and reconstruction diagnostics. While the backend runs, use the [interactive API docs](http://localhost:8000/docs) and the [health check](http://localhost:8000/health).

The API has no authentication; do not expose it to an untrusted network without an access-control layer. Avoid committing private panoramas, generated outputs, or model checkpoints to Git.

## Testing and validation

```powershell
$env:PYTHONPATH = "$PWD\backend;$PWD\EXIF pipeline\src"
python -m pytest -q -p no:cacheprovider backend\tests frontend\tests "EXIF pipeline\tests"
```

Passing tests demonstrate the behavior covered by the suite; they do not independently establish reconstruction accuracy on all real-world panoramas or production performance. See [`docs/testing/validation-report.md`](docs/testing/validation-report.md) for recorded evidence and [`docs/testing/test-strategy.md`](docs/testing/test-strategy.md) for coverage strategy.

## Known limitations

- Monocular depth estimation is inherently ambiguous and may produce scale or structural errors.
- The room-height input is a scale prior, not a measurement extracted from the panorama.
- A single panorama cannot reveal all hidden surfaces or occluded geometry.
- Reflective, transparent, textureless, dark, and poorly illuminated regions can reduce depth quality.
- Reconstructed meshes may contain holes, disconnected regions, or imperfect surfaces.
- Generated PLY files and diagnostic artifacts require storage management.

## Engineering documentation

- [`docs/engineering/optimization-log.md`](docs/engineering/optimization-log.md) — engineering changes, optimization work, and measured validation results.
- [`docs/engineering/technical-decisions.md`](docs/engineering/technical-decisions.md) — implementation decisions and engineering trade-offs.

---

Developed as part of the **Fusemachines AI Fellowship '26**.
