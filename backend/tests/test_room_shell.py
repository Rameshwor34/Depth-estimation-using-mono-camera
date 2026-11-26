import cv2
import numpy as np
from PIL import Image

from app.vision.pointcloud import stitch_surface_mesh
from app.vision.room_shell import _face_rays, _grid_normals, estimate_room_shell, snap_depth_to_shell

DIRECTIONS = ("front", "right", "back", "left", "up", "down")
SIZE = 96


def _box_depths(half_x=2.0, half_z=3.0, floor=-1.4, ceiling=1.2, noise=0.0, seed=0, size=SIZE):
    """Exact camera-axis depth for every face of an axis-aligned box room."""
    rng = np.random.default_rng(seed)
    depths = {}
    for direction in DIRECTIONS:
        rays = _face_rays(direction, size, size, 90.0)
        hits = []
        for axis, low, high in ((0, -half_x, half_x), (1, floor, ceiling), (2, -half_z, half_z)):
            component = rays[..., axis]
            with np.errstate(divide="ignore"):
                hits.append(np.where(component > 0, high / component, np.where(component < 0, low / component, np.inf)))
        depth = np.min(hits, axis=0).astype(np.float32)
        # Monocular depth error is low-frequency bias, not per-pixel speckle.
        field = cv2.resize(rng.standard_normal((6, 6)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        depths[direction] = depth * (1.0 + noise * field)
    return depths


def test_shell_recovers_box_planes_and_snaps_noise():
    depths = _box_depths(noise=0.01)
    shell = estimate_room_shell(depths, min_plane_points=50)
    by_label = {}
    for plane in shell["planes"]:
        by_label.setdefault(plane["label"], []).append(plane["offset"])
    assert shell["walls_supported"]
    assert np.isclose(by_label["floor"][0], 1.4, atol=0.03)
    assert np.isclose(by_label["ceiling"][0], 1.2, atol=0.03)
    assert sorted(np.round(by_label["wall"], 1)) == [2.0, 2.0, 3.0, 3.0]

    exact = _box_depths()
    snapped, plane_ids, _ = snap_depth_to_shell(depths, shell["planes"])
    before = np.mean([np.median(np.abs(depths[d] / exact[d] - 1)) for d in DIRECTIONS])
    after = np.mean([np.median(np.abs(snapped[d] / exact[d] - 1)) for d in DIRECTIONS])
    assert after < 0.5 * before
    assert all((plane_ids[d] >= 0).mean() > 0.5 for d in DIRECTIONS)


def test_shell_does_not_force_planes_onto_non_planar_scene():
    rng = np.random.default_rng(1)
    depths = {d: (1.0 + 2.0 * rng.random((SIZE, SIZE))).astype(np.float32) for d in DIRECTIONS}
    shell = estimate_room_shell(depths, min_plane_points=50)
    snapped, _, fractions = snap_depth_to_shell(depths, shell["planes"])
    for direction in DIRECTIONS:
        assert np.median(np.abs(snapped[direction] / depths[direction] - 1)) < 0.01
        assert fractions[direction] < 0.2


def test_mesh_triangles_face_the_capture_point():
    depths = _box_depths()
    views = {d: Image.new("RGB", (SIZE, SIZE), (128, 128, 128)) for d in DIRECTIONS}
    points, _, triangles, _ = stitch_surface_mesh(views, depths, stride=2)
    a, b, c = (points[triangles[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    facing = np.sum(normals * (a + b + c) / 3.0, axis=1)
    assert len(triangles) > 1000
    assert np.mean(facing < 0) > 0.99


def test_grid_normals_match_original_reference():
    """Optimized grid normals must remain exactly equal to the original algorithm."""

    def original_reference(points, step):
        along_columns = np.zeros_like(points)
        along_rows = np.zeros_like(points)
        along_columns[:, step:-step] = points[:, 2 * step:] - points[:, :-2 * step]
        along_rows[step:-step] = points[2 * step:] - points[:-2 * step]
        along_columns[:, :step] = along_columns[:, step:step + 1]
        along_columns[:, -step:] = along_columns[:, -step - 1:-step]
        along_rows[:step] = along_rows[step:step + 1]
        along_rows[-step:] = along_rows[-step - 1:-step]
        normals = np.cross(along_columns, along_rows)
        normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-12)
        normals[np.sum(normals * points, axis=2) > 0] *= -1.0
        return normals

    rng = np.random.default_rng(2026)

    for height, width in ((24, 32), (31, 29), (48, 64)):
        points = rng.normal(size=(height, width, 3)).astype(np.float32)
        points *= rng.uniform(0.1, 5.0, size=(height, width, 1)).astype(np.float32)

        # Include zero-valued regions and degenerate borders.
        points[height // 3:height // 3 + 4, width // 4:width // 2] = 0.0
        points[:2] = 0.0
        points[-2:] = 0.0

        for step in (1, 2, 4):
            expected = original_reference(points, step)
            actual = _grid_normals(points, step)
            np.testing.assert_array_equal(actual, expected)
