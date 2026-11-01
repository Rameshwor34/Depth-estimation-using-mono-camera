"""FastAPI application entry point for the DepthRoom backend."""

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import ensure_storage_directories

ensure_storage_directories()

app = FastAPI(title="DepthRoom API", version="0.1.0")
app.include_router(router)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Return a lightweight liveness response for local and container checks."""
    return {"status": "ok"}