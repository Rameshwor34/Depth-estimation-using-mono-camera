# DepthMap Studio

Real-time monocular depth estimation web application powered by neural vision transformers and metric estimation models.

![DepthMap Studio Preview](./assets/depthmap_studio_ui.png)

## Core Features

- **Model Flexibility**: Toggle between state-of-the-art depth architectures (**ZoeDepth** and **MiDaS v3.1**).
- **Flexible Input Sources**: Process static images or live webcam feeds seamlessly.
- **Configurable Resolutions**: Adjust processing resolutions (384p, 512p, 1024p) to balance performance and accuracy.
- **REST API Integration**: Connect to custom backend prediction endpoints (`/predict`).

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the application:
   ```bash
   streamlit run app.py
   ```

## Configuration

Set your custom backend API endpoint directly in the sidebar settings or via environment variables:

```bash
export BACKEND_API_URL="http://localhost:8000/predict"
```
