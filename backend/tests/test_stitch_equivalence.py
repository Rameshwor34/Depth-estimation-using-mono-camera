"""Threaded, view-based stitch_surface_mesh must match the original bit for bit."""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path.cwd() / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from app.vision import parallel
from app.vision.pointcloud import stitch_surface_mesh
from _scenes import room_scene
from _stitch_reference import stitch_surface_mesh_reference


def assert_same(reference, actual):
    assert actual[3] == reference[3]
    for got, want in zip(actual[:3], reference[:3]):
        assert got.dtype == want.dtype
        assert got.shape == want.shape
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("stride", [1, 2, 3, 5])
@pytest.mark.parametrize("size", [(40, 40), (53, 37)])
@pytest.mark.parametrize("max_stretch", [6.0, 1.5, np.inf])
@pytest.mark.parametrize("seed", [0, 1])
def test_matches_reference_bit_for_bit(monkeypatch, stride, size, max_stretch, seed):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 4)
    views, depths = room_scene(*size, seed=seed)
    kwargs = dict(stride=stride, seam_tolerance_m=0.15, seam_tolerance_ratio=0.0, max_stretch=max_stretch)
    assert_same(
        stitch_surface_mesh_reference(views, depths, **kwargs),
        stitch_surface_mesh(views, depths, **kwargs),
    )


@pytest.mark.parametrize("worker_count", [1, 3])
def test_matches_reference_with_default_tolerances(monkeypatch, worker_count):
    monkeypatch.setattr(parallel, "_worker_count", lambda: worker_count)
    views, depths = room_scene(48, 48, seed=5)
    assert_same(
        stitch_surface_mesh_reference(views, depths, stride=1),
        stitch_surface_mesh(views, depths, stride=1),
    )


def test_seams_actually_weld_in_the_synthetic_room(monkeypatch):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 4)
    views, depths = room_scene(40, 40, seed=0, holes=False, far_patch=False)
    welded = stitch_surface_mesh(views, depths, stride=1, seam_tolerance_m=0.15, seam_tolerance_ratio=0.0)[3]
    assert welded > 0


def test_face_without_valid_samples_is_skipped_like_the_reference(monkeypatch):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 4)
    views, depths = room_scene(40, 40, seed=2)
    depths["up"] = np.full_like(depths["up"], np.nan)
    kwargs = dict(stride=2, seam_tolerance_m=0.15, seam_tolerance_ratio=0.0)
    assert_same(
        stitch_surface_mesh_reference(views, depths, **kwargs),
        stitch_surface_mesh(views, depths, **kwargs),
    )


def test_error_messages_match_the_reference(monkeypatch):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 4)
    views, depths = room_scene(40, 40, seed=3)

    all_nan = {direction: np.full_like(depth, np.nan) for direction, depth in depths.items()}
    mismatched = dict(depths)
    mismatched["right"] = depths["right"][:30, :30]
    cases = [(views, all_nan), (views, mismatched)]
    for case_views, case_depths in cases:
        errors = []
        for fn in (stitch_surface_mesh_reference, stitch_surface_mesh):
            with pytest.raises(ValueError) as excinfo:
                fn(case_views, case_depths, stride=2)
            errors.append(str(excinfo.value))
        assert errors[0] == errors[1]