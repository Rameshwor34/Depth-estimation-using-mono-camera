# Depth Estimation Using Monocular Camera

> Per-pixel depth prediction from a single RGB image for the Fusemachines AI Fellowship '26.

## Overview

This project estimates scene depth from one ordinary camera image, without stereo cameras or dedicated depth sensors. The predicted depth map can support scene understanding, distance estimation, and downstream computer-vision applications.

**Key features**

- Monocular depth estimation using transformer-based depth models.
- Optional object detection with YOLO.
- Python model wrappers, preprocessing, training utilities, and test assets.
- Docker and Docker Compose deployment configuration.

## Demo / Screenshots

Add a side-by-side example showing the uploaded RGB image and its predicted depth map:

![Input image and predicted depth map](<path-to-screenshot-or-gif>)

## Architecture

```mermaid
flowchart LR
    U[User] --> F[Frontend: <frontend-technology>]
    F --> A[API: FastAPI]
    A --> M[Depth model]
    M --> D[Depth map]
    D --> F
```

- **Frontend:** Uploads an image and displays the RGB input and depth result.
- **API:** Validates requests and invokes the inference pipeline.
- **Model:** Predicts a depth value for each image pixel.
- **Output:** A normalized or metric depth map, returned as an image and/or JSON metadata.

## Project Structure

```text
.
├── models/                         # Depth and object-detection wrappers
├── training/                       # Loss functions and training utilities
├── Pre-Processing_Pipeline/        # Dataset inspection and preprocessing
├── test/                           # Inference checks and sample outputs
├── frontend/                       # <frontend source and configuration>
├── backend/                        # <FastAPI source and data directories>
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Container image definition
├── docker-compose.yml              # Local container orchestration
└── .dockerignore                   # Docker build exclusions
```

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| Language | Python 3.11 | Application and ML code |
| Deep learning | PyTorch, Torchvision | Model inference and training |
| Depth models | Depth Anything V2, ZoeDepth | Monocular depth prediction |
| Vision | OpenCV, Pillow | Image processing |
| Detection | Ultralytics YOLO | Optional object detection |
| API | FastAPI, Uvicorn | REST service |
| Frontend | Streamlit | Image upload and visualization |
| Deployment | Docker, Docker Compose | Reproducible runtime |

## Getting Started

### Prerequisites

- Docker Engine and Docker Compose v2.
- Python 3.11+ for local execution.
- **GPU is optional** but recommended for practical inference speed.
- Internet access for Hugging Face and PyTorch model downloads.

### Option A: Run with Docker (recommended)

1. Clone the repository.

```bash
git clone <repository-url>
```

2. Enter the project directory.

```bash
cd Depth-estimation-using-mono-camera
```

3. Build and start the service.

```bash
docker compose up --build
```

4. Open the frontend at `http://localhost:8501`.

> **Note:** Set the frontend entrypoint in `Dockerfile` if your application file is not `frontend/app.py`.

### Option B: Run locally

1. Create and activate a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Download or configure the model weights.

```bash
<model-download-command>
```

4. Start the API.

```bash
uvicorn <backend-module>:app --reload --host 0.0.0.0 --port 8000
```

5. Start the frontend in a second terminal.

```bash
streamlit run <frontend-entrypoint>
```

## Usage

Upload an RGB image through the frontend, select the available model, and view the generated depth map. An example API request is:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@<image-path>"
```

Example response:

```json
{
  "depth_map_url": "<output-url>",
  "width": 640,
  "height": 480,
  "model": "<model-name>"
}
```

## API Reference

| Endpoint | Method | Request | Response |
|---|---|---|---|
| `/health` | GET | None | `{"status": "ok"}` |
| `/predict` | POST | Multipart image field `file` | Depth-map URL or image response |
| `<additional-endpoint>` | `<method>` | `<parameters>` | `<response-format>` |

## Model Details

The repository includes wrappers for **Depth Anything V2** and **ZoeDepth**, plus YOLO for optional detection. Model checkpoints are loaded from Hugging Face or configured local files. Record the selected backbone, input resolution, training dataset, and evaluation metrics here: `<model-details-and-metrics>`.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `STREAMLIT_SERVER_PORT` | `8501` | Frontend port |
| `STREAMLIT_SERVER_ADDRESS` | `0.0.0.0` | Frontend bind address |
| `MODEL_NAME` | `<model-name>` | Depth model or checkpoint |
| `DEVICE` | `<cuda-or-cpu>` | Inference device |

## Troubleshooting

- **Out-of-memory:** Use CPU, a smaller checkpoint, or reduce input resolution.
- **Slow first request:** Model weights are downloaded and cached on first use.
- **Port already in use:** Change the host port, for example `8502:8501`.
- **Missing frontend module:** Update the Dockerfile and local start command to the actual entrypoint.

## Roadmap

- [ ] Add benchmark results for NYU Depth V2 and/or KITTI.
- [ ] Add downloadable depth-map and point-cloud exports.
- [ ] Add automated API and frontend integration tests.

## Team

| Member | Role |
|---|---|
| Aarogya Parajuli | Role: TBD |
| Prayush Khadka | Role: TBD |
| Abhishek Bhandari | Role: TBD |
| Rameshwor Paudel | Role: TBD |

This project was developed as part of the **Fusemachines AI Fellowship '26**.

## Acknowledgements

Thanks to the **Fusemachines AI Fellowship '26** mentors and community. This work builds on the referenced depth-estimation models, PyTorch, Hugging Face, Ultralytics YOLO, and any datasets used for training or evaluation: `<citations-and-datasets>`.

## License

`<license-name-or-license-undecided>`
