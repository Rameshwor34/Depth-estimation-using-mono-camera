# DepthRoom — Monocular Panorama Reconstruction

DepthRoom is a monocular 360° panorama reconstruction system that transforms a single equirectangular image into six perspective views, estimates metric depth, detects objects, and reconstructs room geometry as downloadable 3D point clouds and surface meshes.

The system combines room-layout constraints, geometric plane estimation, occlusion-aware background reconstruction, depth-edge filtering, and mesh-seam welding to produce structured 3D outputs from panoramic imagery.

## Features

- **360° panorama projection:** Converts an equirectangular panorama into six perspective views: front, right, back, left, up, and down.
- **Object detection:** Uses YOLO to identify objects in each projected view.
- **Metric depth estimation:** Uses Depth Anything V2 to estimate depth maps for the six views.
- **Room-layout constraints:** Applies robust far-depth outlier handling, cross-face depth-scale reconciliation, and a room-height prior.
- **Room-shell reconstruction:** Estimates supported floor, ceiling, and vertical wall planes and snaps coherent depth regions to the estimated shell.
- **Occlusion-aware reconstruction:** Estimates background layers behind detected foreground objects and furniture.
- **3D point-cloud generation:** Produces colored point clouds with normals and filtered depth-edge samples.
- **Surface-mesh generation:** Builds layered meshes, handles cube-face seams, and tracks welded vertices.
- **Reconstruction diagnostics:** Saves per-face depth diagnostics and reports room-shell, occlusion, and reconstruction statistics.
- **Interactive visualization:** Provides point-cloud and surface-mesh previews through a Streamlit dashboard.
- **Downloadable outputs:** Exports reconstructed point clouds and meshes in PLY format, plus raw and room-constrained depth maps with a JSON diagnostics manifest in ZIP format.
- **Docker support:** Includes standard and GPU-oriented Docker Compose configurations.

The system estimates geometry from image data. Reconstruction quality depends on panorama quality, depth-model behavior, scene characteristics, and the room-height assumption. Outputs should not be treated as surveyed or guaranteed-accurate architectural measurements.

## Architecture

```mermaid
flowchart TD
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
    BG --> M[Layered Surface-Mesh Reconstruction]
    BG --> PC[Layered Point-Cloud Reconstruction]

    M --> W[Seam Welding and Mesh Validation]
    PC --> N[Point-Cloud Filtering and Normals]

    W --> O[PLY Surface Mesh]
    N --> O2[PLY Point Cloud]

    O --> R[Reconstruction Diagnostics]
    O2 --> R
    R --> F
```

### Reconstruction pipeline

The panorama-analysis pipeline follows these stages:

1. Validate and decode the uploaded image.
2. Project the panorama into six perspective views.
3. Run YOLO detection and Depth Anything V2 depth estimation on each view.
4. Preserve raw depth maps for diagnostic comparison.
5. Apply room-layout depth constraints, including robust far-depth handling and cross-face scale reconciliation.
6. Estimate room-shell planes and snap supported depth regions to the estimated planes.
7. Estimate background depth layers behind foreground occluders.
8. Reconstruct layered point clouds and surface meshes.
9. Weld mesh seams and generate downloadable PLY artifacts.
10. Return previews, geometry counts, scale factors, and reconstruction diagnostics to the frontend.

The room-height parameter is a scale prior used by the room-layout pipeline. It is not a direct measurement of the room from the panorama.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend API | FastAPI |
| Image processing | OpenCV, Pillow |
| Numerical computation | NumPy |
| Object detection | YOLO |
| Metric depth estimation | Depth Anything V2 |
| 3D reconstruction | Custom Python geometry and mesh-processing modules |
| API validation | Pydantic |
| Testing | pytest |
| Deployment | Docker, Docker Compose |
| Output formats | PLY (geometry), ZIP (depth diagnostics) |

## Repository Structure

```text
.
+-- backend/
¦   +-- app/
¦   ¦   +-- api/
¦   ¦   ¦   +-- routes.py
¦   ¦   +-- core/
¦   ¦   ¦   +-- config.py
¦   ¦   ¦   +-- ...
¦   ¦   +-- models/
¦   ¦   ¦   +-- schemas.py
¦   ¦   +-- vision/
¦   ¦   ¦   +-- depth_anything_v2.py
¦   ¦   ¦   +-- layered_depth.py
¦   ¦   ¦   +-- panorama.py
¦   ¦   ¦   +-- panorama_projection.py
¦   ¦   ¦   +-- pointcloud.py
¦   ¦   ¦   +-- reconstruction.py
¦   ¦   ¦   +-- reconstruction_diagnostics.py
¦   ¦   ¦   +-- room_layout.py
¦   ¦   ¦   +-- room_shell.py
¦   ¦   ¦   +-- fusion.py
¦   ¦   ¦   +-- yolo.py
¦   ¦   +-- main.py
¦   ¦   +-- ...
¦   +-- tests/
¦   +-- scripts/
¦   +-- vendor/
¦   +-- weights/
¦   +-- data/
+-- frontend/
¦   +-- app.py
¦   +-- tests/
+-- EXIF pipeline/
¦   +-- src/
¦   +-- tests/
+-- docs/
¦   +-- engineering/
¦   ¦   +-- optimization-log.md
¦   ¦   +-- technical-decisions.md
¦   +-- testing/
¦       +-- test-strategy.md
¦       +-- validation-report.md
+-- Dockerfile
+-- docker-compose.yml
+-- docker-compose.gpu.yml
+-- requirements.txt
+-- README.md
```

Some directories, particularly `backend/data/`, may be created at runtime. Model checkpoints are local assets and should not be committed unless explicitly intended.

## Requirements

- Python 3.11 or newer (use a Python version compatible with the installed dependencies).
- pip and virtual-environment support.
- Model checkpoints installed at the expected paths.
- Docker Engine and Docker Compose v2 for containerized execution.
- An NVIDIA GPU is optional; GPU execution requires compatible drivers, container support where applicable, and a suitable PyTorch installation.

### Model checkpoints

Place the required model weights at:

```text
backend/weights/
+-- yolo/
¦   +-- yolov8n.pt
+-- depth_anything_v2/
    +-- depth_anything_v2_metric_hypersim_vitb.pth
```

The Depth Anything V2 model implementation is included under:

```text
backend/vendor/depth_anything_v2_metric/
```

Check the relevant upstream model and checkpoint licenses before redistribution.

## Running Locally on Windows

### 1. Create and activate the virtual environment

Run from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Configure model weights

Ensure the required YOLO and Depth Anything V2 checkpoints are available under `backend/weights/`.

### 4. Start the FastAPI backend

Open a PowerShell terminal at the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### 5. Start the Streamlit frontend

Open a second PowerShell terminal:

```powershell
Set-Location "$HOME\Desktop\Depth-estimation-using-mono-camera"
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend\app.py
```

### 6. Open the application

| Service | URL |
|---|---|
| Streamlit dashboard | http://localhost:8501 |
| Backend health check | http://localhost:8000/health |
| FastAPI documentation | http://localhost:8000/docs |

## Docker Deployment

The repository includes standard and GPU-oriented Docker configurations.

### Standard deployment

From the repository root:

```powershell
docker compose up --build
```

### GPU-oriented deployment

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

GPU execution depends on the host NVIDIA driver, Docker GPU support, and the container's installed CUDA/PyTorch compatibility.

Stop the containers with:

```powershell
docker compose down
```

## API Reference

The FastAPI backend exposes the following primary endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Backend health check |
| POST | `/api/analyze` | Runs YOLO object detection on a single uploaded image |
| POST | `/api/panorama/project` | Projects an equirectangular panorama into six perspective views |
| POST | `/api/panorama/analyze` | Runs the complete panorama-analysis and 3D reconstruction pipeline |
| GET | `/api/pointcloud/{filename}` | Downloads a generated PLY point cloud or surface mesh |
| GET | `/api/diagnostics/{artifact_id}` | Downloads raw and room-constrained depth maps with a JSON manifest |

### Panorama analysis

`POST /api/panorama/analyze`

Multipart form parameters:

| Parameter | Type | Default | Constraints |
|---|---|---|---|
| `file` | JPEG/PNG upload | Required | Must be a supported image |
| `room_height_m` | Float | `2.6` | 2.0–5.0 metres |

The response includes:

- Six analyzed perspective faces.
- Annotated image and depth-preview data for each face.
- Object detections and confidence scores.
- Point-cloud filename, download URL, and point count.
- Surface-mesh filename, download URL, vertex count, and triangle count.
- Point-cloud and surface-mesh visualization previews.
- Depth-scale factors.
- Mesh seam-welding count.
- Room-layout and reconstruction diagnostics.

The API returns generated PLY files through the point-cloud download endpoint. It does not expose a separate raw depth-map download endpoint.

Invalid uploads return a client error. Internal failures from image analysis
and panorama reconstruction return generic error details; exception details
are kept in the backend logs so local checkpoint paths and other internal
information are not sent in API responses.

### Example request using PowerShell

```powershell
$panorama = "C:\path\to\panorama.jpg"

curl.exe -X POST "http://localhost:8000/api/panorama/analyze" `
    -F "file=@$panorama;type=image/jpeg" `
    -F "room_height_m=2.6"
```

For the exact interactive request and response schemas, visit:

http://localhost:8000/docs

## Configuration and Data Storage

The backend configuration supports environment-based storage and upload settings.

| Setting | Purpose |
|---|---|
| `DATA_ROOT` | Changes the backend data-storage root |
| `MAX_UPLOAD_BYTES` | Sets the maximum accepted upload size |
| `DEPTHROOM_DEVICE` | Selects `auto` (default), `cuda`, or `cpu` for depth inference |
| `DEPTHROOM_PRECISION` | Selects CUDA precision: `fp32` (default), `tf32`, or `fp16`; CPU remains FP32 |
| `DEPTHROOM_FACE_WORKERS` | Sets a positive per-face worker count; default is at most six |

By default, application data is stored under `backend/data/`. The upload limit
defaults to 100 MiB, with an additional request-body allowance for multipart
overhead.

The single-image analysis route stores uploaded images and annotated results.
Panorama analysis writes PLY reconstruction files and per-face diagnostic
artifacts. These files are retained indefinitely; the application currently
has no expiration or automatic cleanup policy. They can consume significant
disk space over time. Operators should choose a storage location with
appropriate access controls, monitor its capacity, and define a retention and
backup policy before hosting persistent user data. The API currently has no
authentication, so do not expose it to an untrusted network without adding an
access-control layer.

`DEPTHROOM_DEVICE=auto` selects CUDA only when CUDA is available and passes a
kernel smoke test; otherwise, it logs and uses CPU. Setting
`DEPTHROOM_DEVICE=cuda` makes unavailable or unusable CUDA an explicit error.
The CPU path always uses FP32, even if a CUDA-only precision is configured. On
CUDA, `DEPTHROOM_PRECISION` accepts `fp32`, `tf32`, and `fp16`.
`DEPTHROOM_FACE_WORKERS=1` disables face-level threading; invalid or
non-positive values are rejected.

Avoid committing private panoramas, generated reconstruction outputs, temporary files, or model checkpoints to Git.

## Testing and Validation

Run the backend and EXIF pipeline test suites from the repository root:

```powershell
$env:PYTHONPATH = "$PWD\backend;$PWD\EXIF pipeline\src"

python -m pytest -q -p no:cacheprovider `
    backend\tests `
    frontend\tests `
    "EXIF pipeline\tests"
```

Compile the Python modules:

```powershell
python -m compileall -q backend frontend "EXIF pipeline"
```

Check dependency consistency:

```powershell
python -m pip check
```

The test suite covers API behavior, configuration, middleware, panorama projection, point-cloud generation, room-layout constraints, room-shell estimation, reconstruction diagnostics, frontend workflows, and EXIF functionality.

Passing tests demonstrate the behavior covered by those tests. They do not independently establish reconstruction accuracy on all real-world panoramas, production GPU performance, or deployment behavior under load.

See the engineering and testing documentation for detailed validation evidence and known limitations.

## Known Limitations

- Monocular depth estimation is inherently ambiguous and may produce scale or structural errors.
- The room-height input is a scale prior, not a measurement extracted from the panorama.
- A single panorama cannot reveal all hidden surfaces or occluded geometry.
- Reflective, transparent, textureless, dark, and poorly illuminated regions can reduce depth quality.
- Background-layer estimation depends on the quality of the foreground detections and depth predictions.
- Reconstructed meshes may contain holes, disconnected regions, or imperfect surfaces.
- GPU performance and concurrent-request behavior require validation in the target deployment environment.
- Diagnostic artifacts and generated PLY files require storage management.

## Engineering Documentation

The repository includes engineering and testing records:

- `docs/engineering/optimization-log.md` — engineering changes, optimization work, and measured validation results.
- `docs/engineering/technical-decisions.md` — implementation decisions and engineering trade-offs.
- `docs/testing/test-strategy.md` — test organization and coverage strategy.
- `docs/testing/validation-report.md` — recorded validation evidence and limitations.

These documents provide additional context on the development and verification of the reconstruction system.

---

Developed as part of the **Fusemachines AI Fellowship '26**.

## Scene modes
Use scene_mode=room|object|open_scene in the API.

