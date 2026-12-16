"""Pydantic schemas for panorama projection and image detection APIs."""

from pydantic import BaseModel, Field


class Detection(BaseModel):
    """One object detection returned by YOLO."""

    label: str
    confidence: float = Field(ge=0, le=1)
    box: list[float] = Field(min_length=4, max_length=4)


class DetectionResult(BaseModel):
    """Annotated image and text detections consumed by the frontend."""

    filename: str
    annotated_image: str
    detections: list[Detection]


class ProjectedFace(BaseModel):
    """One perspective RGB view projected from a 360-degree panorama."""

    direction: str
    filename: str
    width: int
    height: int
    image_base64: str


class PanoramaProjectionResult(BaseModel):
    """Six projected perspective views returned for downstream processing."""

    filename: str
    faces: list[ProjectedFace] = Field(min_length=6, max_length=6)


class PanoramaAnalysisFace(BaseModel):
    """One projected panorama view with object and metric-depth predictions."""

    direction: str
    width: int
    height: int
    annotated_image_base64: str
    depth_image_base64: str
    detections: list[Detection]
    min_depth_m: float
    max_depth_m: float


class PointCloudPreview(BaseModel):
    """Small point sample for the interactive frontend viewer."""

    x: list[float]
    y: list[float]
    z: list[float]
    colors: list[str]
    depth: list[float]


class SurfaceMeshPreview(BaseModel):
    """Indexed triangle sample for rendering the reconstructed surface."""

    x: list[float]
    y: list[float]
    z: list[float]
    colors: list[str]
    i: list[int]
    j: list[int]
    k: list[int]


class PanoramaAnalysisResult(BaseModel):
    """Six analyzed views and a reconstructed colored point cloud."""

    filename: str
    faces: list[PanoramaAnalysisFace] = Field(min_length=6, max_length=6)
    point_cloud_filename: str
    point_cloud_url: str
    point_cloud_points: int
    point_cloud_preview: PointCloudPreview
    surface_mesh_filename: str
    surface_mesh_url: str
    diagnostics_url: str
    surface_mesh_vertices: int
    surface_mesh_triangles: int
    surface_mesh_preview: SurfaceMeshPreview
    depth_scale_factors: dict[str, float]
    seam_vertices_welded: int
    room_layout_diagnostics: dict[str, object]
    # HiFi path (DEPTHROOM_QUALITY=high|ultra): textured GLB for the 3D panel.
    quality: str = "standard"
    textured_mesh_url: str | None = None
    hifi_stats: dict[str, object] | None = None
