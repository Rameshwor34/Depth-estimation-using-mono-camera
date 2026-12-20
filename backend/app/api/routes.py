"""HTTP endpoints for panorama projection and YOLO image detection."""

import base64
import io
import json
import logging
import re
import shutil
import warnings
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Concatenate, ParamSpec, TypeVar
from uuid import uuid4

import cv2
from anyio import CapacityLimiter
from anyio.lowlevel import RunVar
import numpy as np
from fastapi.concurrency import run_in_threadpool
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import (
    ALLOWED_IMAGE_TYPES,
    MAX_UPLOAD_BYTES,
    OUTPUTS_2D_DIR,
    OUTPUTS_3D_DIR,
    UPLOADS_DIR,
)
from app.core.exceptions import InvalidUploadError
from app.models.schemas import (
    DetectionResult,
    PanoramaAnalysisFace,
    PanoramaAnalysisResult,
    PanoramaProjectionResult,
    ProjectedFace,
)
from app.vision.panorama_projection import project_equirectangular
from app.vision.depth_anything_v2 import estimate_depth
from app.vision.pointcloud import (
    preview_point_cloud,
    preview_surface_mesh,
    save_mesh_ply,
    save_ply,
)
from app.vision.reconstruction import reconstruct_room_surfaces
from app.vision.reconstruction_diagnostics import save_face_diagnostics
from app.vision.room_layout import (
    constrain_depth_maps_to_room,
    diagnose_vertical_wall_planes,
)
from app.vision.scene_mode import SceneMode, normalize_scene_mode
from app.vision.yolo import detect_image
from app.hifi import config as hifi_config
from app.hifi import service as hifi_service

# Phase B: accept panoramas up to 16384x8192 (134 Mpx). Pillow's default bomb
# limit (~89.5 Mpx) rejected them; larger images are still refused.
Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 16384 * 8192)

router = APIRouter(prefix="/api", tags=["analysis"])
logger = logging.getLogger(__name__)
_DIAGNOSTICS_ID = re.compile(r"^[0-9a-f]{32}$")
_FACE_ORDER = ("front", "right", "back", "left", "up", "down")


# One image pipeline per event loop keeps model and reconstruction memory bounded.
# Queued requests have not yet copied their spooled uploads into memory.
_image_pipeline_limiter: RunVar[CapacityLimiter | None] = RunVar(
    "image_pipeline_limiter", default=None
)
_P = ParamSpec("_P")
_Result = TypeVar("_Result")


async def _run_image_pipeline(
    process: Callable[Concatenate[bytes, str, str | None, _P], _Result],
    file: UploadFile,
    default_filename: str,
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _Result:
    limiter = _image_pipeline_limiter.get()
    if limiter is None:
        limiter = CapacityLimiter(1)
        _image_pipeline_limiter.set(limiter)
    async with limiter:
        data = await _read_upload(file)
        filename = Path(file.filename or default_filename).name
        return await run_in_threadpool(
            process, data, filename, file.content_type, *args, **kwargs
        )


def _write_depth_diagnostics_archive(
    diagnostic_dir: Path,
    archive_path: Path,
    views: dict[str, Image.Image],
    room_height_m: float,
    depth_scale_factors: dict[str, float],
    diagnostics: dict[str, object],
    *,
    compresslevel: int = 1,
) -> None:
    """Package only numeric raw/used depth maps and safe JSON metadata."""
    safe_diagnostics = dict(diagnostics)
    face_diagnostics = safe_diagnostics.get("face_diagnostics")
    if isinstance(face_diagnostics, dict):
        safe_face_diagnostics = dict(face_diagnostics)
        safe_face_diagnostics.pop("directory", None)
        safe_diagnostics["face_diagnostics"] = safe_face_diagnostics
    manifest = {
        "format_version": 1,
        "directions": list(_FACE_ORDER),
        "depth_dtype": "float32",
        "depth_units": "meters",
        "room_height_prior_m": room_height_m,
        "faces": {
            direction: {
                "width": views[direction].width,
                "height": views[direction].height,
            }
            for direction in _FACE_ORDER
        },
        "depth_scale_factors": depth_scale_factors,
        "diagnostics": safe_diagnostics,
    }
    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=compresslevel,
    ) as archive:
        for direction in _FACE_ORDER:
            for suffix in ("raw", "used"):
                member = f"{direction}_depth_{suffix}_m.npy"
                archive.write(diagnostic_dir / member, arcname=member)
        archive.writestr(
            "manifest.json",
            json.dumps(jsonable_encoder(manifest), indent=2),
        )


def _encode_jpeg(image: Image.Image, quality: int = 88) -> str:
    """Encode a Pillow image as a base64 JPEG for API responses."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _depth_preview(depth: np.ndarray) -> tuple[Image.Image, float, float]:
    """Colorize one metric depth map for display without changing its values."""
    near, far = np.percentile(depth, [2, 98]).astype(float)
    if far - near < 1e-6:
        normalized = np.zeros(depth.shape, dtype=np.uint8)
    else:
        normalized = np.clip((depth - near) / (far - near), 0, 1)
        normalized = (normalized * 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(colored_rgb), float(depth.min()), float(depth.max())


def _analyze_views(
    views: dict[str, Image.Image],
) -> tuple[list[PanoramaAnalysisFace], dict[str, np.ndarray]]:
    """Run both local models and retain metric depth for reconstruction."""
    results: list[PanoramaAnalysisFace] = []
    depth_maps: dict[str, np.ndarray] = {}
    for direction, view in views.items():
        annotated_base64, detections = detect_image(view)
        depth = estimate_depth(view)
        depth_maps[direction] = depth
        preview, min_depth, max_depth = _depth_preview(depth)
        normalized_detections = [
            {
                **detection,
                "box": [
                    detection["box"][0] / view.width,
                    detection["box"][1] / view.height,
                    detection["box"][2] / view.width,
                    detection["box"][3] / view.height,
                ],
            }
            for detection in detections
        ]
        results.append(
            PanoramaAnalysisFace(
                direction=direction,
                width=view.width,
                height=view.height,
                annotated_image_base64=annotated_base64,
                depth_image_base64=_encode_jpeg(preview),
                detections=normalized_detections,
                min_depth_m=min_depth,
                max_depth_m=max_depth,
            )
        )
    return results, depth_maps


async def _read_upload(file: UploadFile) -> bytes:
    """Read an upload within the configured application-level size limit."""
    try:
        if file.content_type not in ALLOWED_IMAGE_TYPES:
            raise InvalidUploadError("Only JPEG and PNG images are supported.")

        data = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()

    if not data:
        raise InvalidUploadError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Upload exceeds the {MAX_UPLOAD_BYTES} byte limit.",
        )

    return data


def _decode_uploaded_image(data: bytes, content_type: str | None) -> Image.Image:
    """Validate the actual image format and fully decode a safe RGB image."""
    expected_formats = {
        "image/jpeg": "JPEG",
        "image/png": "PNG",
    }

    expected_format = expected_formats.get(content_type)
    if expected_format is None:
        raise InvalidUploadError("Only JPEG and PNG images are supported.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            with Image.open(io.BytesIO(data)) as image:
                if image.format != expected_format:
                    raise InvalidUploadError(
                        "Uploaded image content does not match its declared MIME type."
                    )

                if getattr(image, "n_frames", 1) != 1:
                    raise InvalidUploadError("Animated images are not supported.")
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")

    except InvalidUploadError:
        raise
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
    ) as exc:
        raise InvalidUploadError(
            f"Invalid, truncated, or unsafe image: {exc}"
        ) from exc


@router.post("/panorama/project", response_model=PanoramaProjectionResult)
async def project_panorama(file: UploadFile = File(...)) -> PanoramaProjectionResult:
    """Convert an equirectangular upload into six perspective JPEG views."""
    try:
        return await _run_image_pipeline(_project_panorama, file, "panorama.jpg")
    except InvalidUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Panorama projection failed: {exc}") from exc
    except (OSError, RuntimeError) as exc:
        logger.exception("Panorama projection failed")
        raise HTTPException(
            status_code=500,
            detail="Panorama projection failed.",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Panorama projection failed")
        raise HTTPException(
            status_code=500,
            detail="Panorama projection failed.",
        ) from exc


def _project_panorama(
    data: bytes, filename: str, content_type: str | None
) -> PanoramaProjectionResult:
    image = _decode_uploaded_image(data, content_type)
    views = project_equirectangular(image)

    faces = []
    for direction, view in views.items():
        encoded_view = io.BytesIO()
        view.save(encoded_view, format="JPEG", quality=90)
        faces.append(
            ProjectedFace(
                direction=direction,
                filename=f"{Path(filename).stem}_{direction}.jpg",
                width=view.width,
                height=view.height,
                image_base64=base64.b64encode(encoded_view.getvalue()).decode("ascii"),
            )
        )
    return PanoramaProjectionResult(filename=filename, faces=faces)


@router.post("/panorama/analyze", response_model=PanoramaAnalysisResult)
async def analyze_panorama(
    file: UploadFile = File(...),
    room_height_m: float = Form(2.6, ge=2.0, le=5.0),
    scene_mode: str = Form("room"),
) -> PanoramaAnalysisResult:
    """Project a panorama, then run object detection and metric depth per view."""
    try:
        mode = normalize_scene_mode(scene_mode)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        return await _run_image_pipeline(
            _analyze_panorama, file, "panorama.jpg", room_height_m, mode
        )
    except HTTPException:
        raise
    except InvalidUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Panorama analysis failed")
        raise HTTPException(
            status_code=500,
            detail="Panorama analysis failed.",
        ) from exc


def _analyze_panorama(
    data: bytes,
    filename: str,
    content_type: str | None,
    room_height_m: float,
    scene_mode: SceneMode,
) -> PanoramaAnalysisResult:
    created_artifacts: list[Path] = []
    diagnostic_parent: Path | None = None
    diagnostic_parent_preexisting = False
    completed = False
    try:
        image = _decode_uploaded_image(data, content_type)
        quality = hifi_config.quality_name()
        if quality != "standard":
            # HiFi path (0B, Phases B-F): every response field comes from the fused
            # spherical reconstruction; the standard pipeline below is not run.
            fields = hifi_service.analyse(
                np.asarray(image), filename, OUTPUTS_3D_DIR, room_height_m, scene_mode.value, quality, created_artifacts
            )
            fields.pop("_face_depths", None)
            result = PanoramaAnalysisResult(filename=filename, **fields)
            completed = True
            return result
        panorama_width = image.width
        views = project_equirectangular(image)
        faces, depth_maps = _analyze_views(views)
        raw_depth_maps = {
            direction: depth.copy() for direction, depth in depth_maps.items()
        }
        # Cap robust far-depth outliers, reconcile per-face scale at cube seams,
        # then set metric units with one global room-height scale.
        depth_maps, room_layout_diagnostics = constrain_depth_maps_to_room(
            depth_maps,
            room_height_prior_m=room_height_m,
        )
        # Do not snap every ray that crosses the floor/ceiling height to an
        # infinite plane. That operation flattened valid walls and furniture.
        room_layout_diagnostics["room_plane_depth_caps_enabled"] = False
        diagnostic_id = uuid4().hex[:8]
        diagnostic_dir = OUTPUTS_3D_DIR / "face_diagnostics" / (
            f"{Path(filename).stem}_{diagnostic_id}"
        )
        diagnostic_parent = diagnostic_dir.parent
        diagnostic_parent_preexisting = diagnostic_parent.exists()
        room_layout_diagnostics["face_diagnostics"] = save_face_diagnostics(
            views,
            raw_depth_maps,
            depth_maps,
            diagnostic_dir,
            stride=3,
        )
        created_artifacts.append(diagnostic_dir)
        detections_by_direction = {
            face.direction: face.detections for face in faces
        }
        room_layout_diagnostics["wall_plane_diagnostics"] = diagnose_vertical_wall_planes(
            views,
            depth_maps,
            detections_by_direction,
            room_layout_diagnostics,
        )
        depth_scale_factors = room_layout_diagnostics["vertical_depth_scale_factors"]
        # One mesh vertex per source panorama pixel: denser only repeats
        # upsampled colors, sparser blurs them.
        face_pixels_per_degree = views["front"].width / 90.0
        mesh_stride = int(np.clip(np.floor(face_pixels_per_degree * 360.0 / panorama_width), 1, 3))
        reconstruction = reconstruct_room_surfaces(
            views,
            depth_maps,
            detections_by_direction,
            mesh_stride=mesh_stride,
            scene_mode=scene_mode,
        )
        room_layout_diagnostics.update(reconstruction["diagnostics"])
        points, colors, triangles, welded_count = reconstruction["mesh"]
        cloud_points, cloud_colors, cloud_normals = reconstruction["point_cloud"]
        cloud_filename = f"{Path(filename).stem}_{uuid4().hex[:8]}_point_cloud.ply"
        cloud_path = OUTPUTS_3D_DIR / cloud_filename
        if cloud_path.exists():
            raise RuntimeError("Generated point-cloud filename already exists")
        created_artifacts.append(cloud_path)
        point_count = save_ply(cloud_points, cloud_colors, cloud_path, normals=cloud_normals)
        mesh_filename = f"{Path(filename).stem}_{uuid4().hex[:8]}_surface_mesh.ply"
        mesh_path = OUTPUTS_3D_DIR / mesh_filename
        if mesh_path.exists():
            raise RuntimeError("Generated surface-mesh filename already exists")
        created_artifacts.append(mesh_path)
        mesh_vertex_count, triangle_count = save_mesh_ply(
            points,
            colors,
            triangles,
            mesh_path,
        )
        diagnostics_id = uuid4().hex
        diagnostics_filename = f"{diagnostics_id}_depth_diagnostics.zip"
        diagnostics_path = OUTPUTS_3D_DIR / diagnostics_filename
        if diagnostics_path.exists():
            raise RuntimeError("Generated diagnostics filename already exists")
        created_artifacts.append(diagnostics_path)
        _write_depth_diagnostics_archive(
            diagnostic_dir,
            diagnostics_path,
            views,
            room_height_m,
            depth_scale_factors,
            room_layout_diagnostics,
        )
        # Subsampling triangles leaves a hatched pattern of holes; a coarser
        # complete grid fits the web preview budget instead.
        preview_points, preview_colors, preview_triangles, _ = reconstruction["preview_mesh"]
        result = PanoramaAnalysisResult(
            filename=filename,
            faces=faces,
            point_cloud_filename=cloud_filename,
            point_cloud_url=f"/api/pointcloud/{cloud_filename}",
            point_cloud_points=point_count,
            point_cloud_preview=preview_point_cloud(cloud_points, cloud_colors, max_points=20000),
            surface_mesh_filename=mesh_filename,
            surface_mesh_url=f"/api/pointcloud/{mesh_filename}",
            diagnostics_url=f"/api/diagnostics/{diagnostics_id}",
            surface_mesh_vertices=mesh_vertex_count,
            surface_mesh_triangles=triangle_count,
            surface_mesh_preview=preview_surface_mesh(
                preview_points,
                preview_colors,
                preview_triangles,
            ),
            depth_scale_factors=depth_scale_factors,
            seam_vertices_welded=welded_count,
            room_layout_diagnostics=room_layout_diagnostics,
        )
        completed = True
        return result
    finally:
        if not completed:
            for artifact_path in reversed(created_artifacts):
                if artifact_path.is_dir():
                    shutil.rmtree(artifact_path, ignore_errors=True)
                else:
                    try:
                        artifact_path.unlink(missing_ok=True)
                    except OSError:
                        pass

            if diagnostic_parent is not None and not diagnostic_parent_preexisting:
                try:
                    diagnostic_parent.rmdir()
                except OSError:
                    # Keep it if another request has populated or is using it.
                    pass


@router.get("/mesh/{filename}", tags=["reconstruction"])
def download_textured_mesh(filename: str) -> FileResponse:
    """Serve a generated textured GLB (HiFi path) to the 3D viewer."""
    if Path(filename).name != filename or not filename.lower().endswith(".glb"):
        raise HTTPException(status_code=400, detail="Invalid mesh filename.")
    mesh_path = OUTPUTS_3D_DIR / filename
    if mesh_path.is_symlink() or not mesh_path.is_file():
        raise HTTPException(status_code=404, detail="Mesh file was not found.")
    return FileResponse(
        mesh_path,
        media_type="model/gltf-binary",
        filename=filename,
        headers={"Cache-Control": "public, max-age=86400, immutable"},
    )


@router.get("/pointcloud/{filename}", tags=["reconstruction"])
def download_point_cloud(filename: str) -> FileResponse:
    """Download a generated colored PLY point cloud from the outputs folder."""
    if Path(filename).name != filename or not filename.lower().endswith(".ply"):
        raise HTTPException(status_code=400, detail="Invalid point-cloud filename.")
    cloud_path = OUTPUTS_3D_DIR / filename
    if cloud_path.is_symlink() or not cloud_path.is_file():
        raise HTTPException(status_code=404, detail="Point-cloud file was not found.")
    return FileResponse(
        cloud_path,
        media_type="application/octet-stream",
        filename=filename,
    )


@router.get("/diagnostics/{artifact_id}", tags=["reconstruction"])
def download_depth_diagnostics(artifact_id: str) -> FileResponse:
    """Download generated numeric depth maps and reconstruction metadata."""
    if not _DIAGNOSTICS_ID.fullmatch(artifact_id):
        raise HTTPException(status_code=400, detail="Invalid diagnostics identifier.")
    archive_path = OUTPUTS_3D_DIR / f"{artifact_id}_depth_diagnostics.zip"
    if archive_path.is_symlink() or not archive_path.is_file():
        raise HTTPException(status_code=404, detail="Diagnostics archive was not found.")
    return FileResponse(
        archive_path,
        media_type="application/zip",
        filename="depth_diagnostics.zip",
    )


@router.post("/analyze", response_model=DetectionResult)
async def analyze_image(file: UploadFile = File(...)) -> DetectionResult:
    """Save an uploaded image, run YOLO, and return annotated detections."""
    try:
        return await _run_image_pipeline(_analyze_image, file, "image.jpg")
    except HTTPException:
        raise
    except InvalidUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("YOLO processing failed")
        raise HTTPException(
            status_code=500,
            detail="YOLO processing failed.",
        ) from exc


def _analyze_image(data: bytes, filename: str, content_type: str | None) -> DetectionResult:
    created_upload_path: Path | None = None
    temporary_output_path: Path | None = None
    completed = False

    try:
        image = _decode_uploaded_image(data, content_type)
        image_base64, detections = detect_image(image)
        result = DetectionResult(
            filename=filename,
            annotated_image=image_base64,
            detections=detections,
        )

        upload_path = UPLOADS_DIR / filename
        output_path = OUTPUTS_2D_DIR / f"{upload_path.stem}_annotated.jpg"
        if upload_path.exists() or output_path.exists():
            stem = f"{upload_path.stem[:120]}_{uuid4().hex}"
            upload_path = UPLOADS_DIR / f"{stem}{upload_path.suffix}"
            output_path = OUTPUTS_2D_DIR / f"{stem}_annotated.jpg"
        created_upload_path = upload_path
        upload_path.write_bytes(data)
        temporary_output_path = OUTPUTS_2D_DIR / (
            f".{output_path.name}.{uuid4().hex}.tmp"
        )
        temporary_output_path.write_bytes(base64.b64decode(image_base64))
        temporary_output_path.replace(output_path)
        temporary_output_path = None
        completed = True
        return result
    finally:
        if not completed:
            for artifact_path in (temporary_output_path, created_upload_path):
                if artifact_path is not None:
                    try:
                        artifact_path.unlink(missing_ok=True)
                    except OSError:
                        pass
