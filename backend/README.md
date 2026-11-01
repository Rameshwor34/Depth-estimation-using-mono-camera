# DepthRoom backend

The backend is organized by responsibility:

- `app/api/` contains HTTP routes and request dependencies.
- `app/core/` contains configuration and shared exceptions.
- `app/vision/` contains panorama, depth, detection, fusion, and point-cloud code.
- `app/models/` contains Pydantic request and response schemas.
- `app/services/` coordinates the asynchronous `Split -> Infer -> Stitch` pipeline.
- `data/` is local runtime storage for uploads, intermediate files, and outputs.
- `weights/` contains local model binaries and is excluded from Git.

The root `requirements.txt` remains the project dependency manifest. Add
backend-specific dependencies there unless the project later adopts separate
deployment environments.
