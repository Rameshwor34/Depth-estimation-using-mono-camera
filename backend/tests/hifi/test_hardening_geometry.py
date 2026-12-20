import math
import cv2
import numpy as np
import pytest
from app.hifi.inputs import _rotation_between, env_float, prepare
from app.hifi.projection import look_view, sample_erp
from app.hifi.sphere import ErpCoverage, erp_grid, lonlat_to_dirs


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nonfinite_environment_value_is_ignored(monkeypatch, value):
    monkeypatch.setenv("DEPTHROOM_PITCH_DEG", value)
    assert env_float("DEPTHROOM_PITCH_DEG") is None
    assert prepare(np.zeros((4, 8, 3), np.uint8), level=False).coverage.pitch_deg == 0


@pytest.mark.parametrize("pitch", [100, float("nan"), float("inf")])
def test_invalid_pitch_rejected(pitch):
    with pytest.raises(ValueError, match="pitch"):
        prepare(np.zeros((4, 8, 3), np.uint8), pitch_deg=pitch, level=False)


@pytest.mark.parametrize("rgb", [
    np.zeros((0, 8, 3), np.uint8),
    np.zeros((4, 8, 4), np.uint8),
    np.zeros((4, 8, 3), np.float32),
])
def test_raw_image_contract(rgb):
    with pytest.raises(ValueError, match="HxWx3 uint8"):
        prepare(rgb, level=False)


def test_antiparallel_rotation_maps_vector():
    a = np.array([0., -1., 0.])
    r = _rotation_between(a, -a)
    assert np.allclose(r @ a, -a)
    assert np.allclose(r.T @ r, np.eye(3))
    assert np.linalg.det(r) == pytest.approx(1)


def test_narrow_erp_sample_at_pixel_centers():
    coverage = ErpCoverage(4, 2)
    source = np.arange(8, dtype=np.uint8).reshape(2, 4)
    out, seen = sample_erp(source, coverage, lonlat_to_dirs(*erp_grid(4, 2)), cv2.INTER_LINEAR)
    assert seen.all()
    assert np.array_equal(out, source)


def test_horizon_is_stable_across_near_pole_basis_boundary():
    for pole in (-1, 1):
        a = look_view(77, pole * 88.99, 90, 8)
        b = look_view(77, pole * 89.01, 90, 8)
        assert np.dot(a.right, b.right) == pytest.approx(1)
        assert np.dot(a.up, b.up) > .999


def test_erp_source_shape_must_match_coverage():
    with pytest.raises(ValueError, match="source shape"):
        sample_erp(np.zeros((2, 4), np.uint8), ErpCoverage(6, 2), lonlat_to_dirs(*erp_grid(2, 2)))
