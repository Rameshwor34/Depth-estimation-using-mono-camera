"""FastAPI application entry point for the DepthRoom backend."""

import mimetypes
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import MAX_REQUEST_BODY_BYTES, ensure_storage_directories
from app.middleware import RequestBodyLimitMiddleware

@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_storage_directories()
    yield


app = FastAPI(title="DepthRoom API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    RequestBodyLimitMiddleware,
    max_bytes=MAX_REQUEST_BODY_BYTES,
)
app.include_router(router)
# Windows registries often map .js to text/plain, which browsers refuse for ES
# modules; pin the types the viewer needs.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("model/gltf-binary", ".glb")
# Textured-surface viewer (three.js, vendored so it works offline in Docker).
app.mount(
    "/viewer",
    StaticFiles(directory=Path(__file__).resolve().parent / "static" / "viewer", html=True),
    name="viewer",
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Return a lightweight liveness response for local and container checks."""
    return {"status": "ok"}