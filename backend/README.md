# DepthRoom

DepthRoom analyzes a 360° equirectangular panorama, projects it into six
perspective views, runs object detection and metric depth estimation, and
generates a colored point cloud and surface mesh.

## Local setup

From the repository root, create and activate a Python environment, then
install the project requirements:

```powershell
python -m venv depthvenv
.\depthvenv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Model checkpoints are intentionally excluded from Git. Place the files here:

- `backend/weights/yolo/yolov8n.pt`
- `backend/weights/depth_anything_v2/depth_anything_v2_metric_hypersim_vitb.pth`

The Depth Anything V2 model code and its license are included under
`backend/vendor/depth_anything_v2_metric/`.

## Run the application

Start the backend from the repository root:

```powershell
.\depthvenv\Scripts\python.exe -m uvicorn app.main:app --reload --app-dir backend
```

In a second terminal, start the frontend:

```powershell
.\depthvenv\Scripts\python.exe -m streamlit run frontend\app.py
```

Open the Streamlit URL shown in the terminal (normally
`http://localhost:8501`). The backend health check is at
`http://localhost:8000/health`, and interactive API docs are at
`http://localhost:8000/docs`.

## Panorama API

`POST /api/panorama/analyze` accepts a JPEG or PNG equirectangular panorama.
The response includes the six projected views, depth previews, detections,
room diagnostics, and download URLs for the colored point cloud and surface
mesh.

Generated files are saved on the backend host under `backend/data/outputs_3d/`.
Per-face diagnostic images, depth arrays, and point clouds are saved in its
`face_diagnostics/` subfolder. These generated files and local model weights
are ignored by Git.

Analysis failures return generic API error details. The backend logs the
exception for local diagnosis without returning checkpoint paths or other
internal details to the client.
