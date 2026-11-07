"""Software renderer for reconstruction meshes (no OpenGL dependency).

Triangles are area-sampled into dense points and z-buffered, so stretched
triangles appear as streaks exactly as in a mesh viewer. Each sample keeps
its triangle normal, which allows Lambert shading (geometry without texture)
and flagging back-facing triangles (surfaces seen from the wrong side).
"""

from __future__ import annotations

import numpy as np

BACKGROUND = np.array([235, 235, 240], dtype=np.uint8)


def triangle_normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = (points[triangles[:, i]].astype(np.float64) for i in range(3))
    normals = np.cross(b - a, c - a)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def sample_mesh(
    points: np.ndarray,
    colors: np.ndarray,
    triangles: np.ndarray,
    *,
    max_samples: int = 9_000_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sample positions, colors and owning-triangle normals."""
    rng = np.random.default_rng(seed)
    a, b, c = (points[triangles[:, i]].astype(np.float64) for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    density = max_samples / max(area.sum(), 1e-9)
    counts = np.minimum(np.maximum(np.ceil(area * density), 1), 4000).astype(np.int64)
    owner = np.repeat(np.arange(len(triangles)), counts)
    r1 = np.sqrt(rng.random(len(owner)))
    r2 = rng.random(len(owner))
    wa, wb, wc = 1 - r1, r1 * (1 - r2), r1 * r2
    tri = triangles[owner]
    positions = (
        wa[:, None] * points[tri[:, 0]] + wb[:, None] * points[tri[:, 1]] + wc[:, None] * points[tri[:, 2]]
    )
    sample_colors = (
        wa[:, None] * colors[tri[:, 0]] + wb[:, None] * colors[tri[:, 1]] + wc[:, None] * colors[tri[:, 2]]
    )
    return positions.astype(np.float32), sample_colors.astype(np.uint8), triangle_normals(points, triangles)[owner].astype(np.float32)


def look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(np.asarray(up, float), forward)
    right /= np.linalg.norm(right)
    return np.stack((right, np.cross(forward, right), forward))


def render(
    positions: np.ndarray,
    colors: np.ndarray,
    normals: np.ndarray,
    eye,
    target,
    *,
    size: int = 420,
    fov_degrees: float = 80.0,
    up=(0.0, 1.0, 0.0),
    keep: np.ndarray | None = None,
) -> dict[str, object]:
    """Render color, shaded geometry and a back-face map from one viewpoint."""
    eye = np.asarray(eye, float)
    rotation = look_at(eye, target, up)
    if keep is not None:
        positions, colors, normals = positions[keep], colors[keep], normals[keep]
    camera = (positions - eye) @ rotation.T
    front = camera[:, 2] > 0.05
    camera, colors, normals, positions = camera[front], colors[front], normals[front], positions[front]
    focal = size / 2.0 / np.tan(np.deg2rad(fov_degrees) / 2.0)
    u = np.round(focal * camera[:, 0] / camera[:, 2] + size / 2.0).astype(np.int64)
    v = np.round(-focal * camera[:, 1] / camera[:, 2] + size / 2.0).astype(np.int64)
    inside = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    index = v[inside] * size + u[inside]
    depth = camera[inside, 2]
    order = np.argsort(-depth, kind="stable")
    owner = np.full(size * size, -1, dtype=np.int64)
    owner[index[order]] = np.flatnonzero(inside)[order]  # nearest written last

    filled = owner >= 0
    color_image = np.tile(BACKGROUND, (size * size, 1))
    color_image[filled] = colors[owner[filled]]
    view_dirs = positions[owner[filled]] - eye
    view_dirs /= np.maximum(np.linalg.norm(view_dirs, axis=1, keepdims=True), 1e-9)
    facing = -np.sum(normals[owner[filled]] * view_dirs, axis=1)
    shade = np.tile(BACKGROUND, (size * size, 1))
    gray = (60 + 195 * np.clip(np.abs(facing), 0, 1)).astype(np.uint8)
    shaded = np.stack((gray, gray, gray), axis=1)
    back = facing < 0
    shaded[back] = np.stack((gray[back], (gray[back] * 0.35).astype(np.uint8), (gray[back] * 0.35).astype(np.uint8)), 1)
    shade[filled] = shaded
    return {
        "color": color_image.reshape(size, size, 3),
        "shaded": shade.reshape(size, size, 3),
        "hole_fraction": float(1.0 - filled.mean()),
        "backface_fraction": float(back.mean()) if len(back) else 0.0,
    }
