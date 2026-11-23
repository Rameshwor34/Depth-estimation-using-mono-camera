"""FastAPI application entry point for the DepthRoom backend."""

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import MAX_REQUEST_BODY_BYTES, ensure_storage_directories
from app.middleware import RequestBodyLimitMiddleware

ensure_storage_directories()

app = FastAPI(title="DepthRoom API", version="0.1.0")
app.add_middleware(
    RequestBodyLimitMiddleware,
    max_bytes=MAX_REQUEST_BODY_BYTES,
)
app.include_router(router)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Return a lightweight liveness response for local and container checks."""
    return {"status": "ok"}