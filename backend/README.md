# DepthRoom prototype

## Start the backend

From the repository root:


```bash
PYTHONPATH=backend venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend health check:

```bash
curl http://localhost:8000/health
```

Open the interactive API documentation at
[http://localhost:8000/docs](http://localhost:8000/docs).

## Start the frontend

Open a second terminal at the repository root:

```bash
venv/bin/streamlit run frontend/app.py
```

The frontend opens at [http://localhost:8501](http://localhost:8501).
Upload one JPG or PNG image to save it, run YOLO detection, and display the
annotated image with detected object names and confidence scores.

## API endpoints

### `GET /health`

Returns the backend liveness status.

```json
{"status": "ok"}
```

### `POST /api/analyze`

Upload one image using the multipart field name `file`. The endpoint saves the
image under `backend/data/uploads/`, runs YOLO, saves the annotated output under
`backend/data/outputs_2d/`, and returns the annotated image plus detections.

Example:

```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@path/to/image.jpg"
```

Response shape:

```json
{
  "filename": "image.jpg",
  "annotated_image": "<base64-encoded JPEG>",
  "detections": [
    {
      "label": "car",
      "confidence": 0.86,
      "box": [100.0, 120.0, 420.0, 360.0]
    }
  ]
}
```
