"""morphology._flat_filter must match the pre-optimization implementation bit for bit."""
import cv2
import numpy as np
import pytest

from _flat_reference import flat_filter_reference
from app.vision import morphology

OPS = [(np.minimum, np.float32(np.inf)), (np.maximum, np.float32(-np.inf))]
KINDS = ["uniform", "quantized", "sparse", "inverse_depth", "inf"]


def _half_widths(size):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = np.ascontiguousarray(kernel != 0, dtype=np.uint8)
    half_widths = morphology._row_half_widths(mask.tobytes(), size, size)
    assert half_widths is not None
    return half_widths


def _image(kind, shape, seed):
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return rng.uniform(0, 20, shape).astype(np.float32)
    if kind == "quantized":
        return rng.integers(0, 6, shape).astype(np.float32)
    if kind == "sparse":
        image = np.zeros(shape, dtype=np.float32)
        mask = rng.random(shape) < 0.05
        image[mask] = rng.uniform(0.05, 20, int(mask.sum()))
        return image
    if kind == "inf":
        image = rng.uniform(0, 20, shape).astype(np.float32)
        image[::9, ::7] = np.inf
        image[3::11, ::5] = -np.inf
        return image
    depth = rng.uniform(0.01, 12, shape)
    valid = rng.random(shape) < 0.8
    return np.where(valid, 1.0 / np.maximum(depth, 0.05), 0.0).astype(np.float32)


@pytest.mark.parametrize("ufunc,identity", OPS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", [(64, 80), (97, 41), (200, 333)])
@pytest.mark.parametrize("size", [15, 31, 101])
def test_flat_filter_matches_reference(size, shape, kind, ufunc, identity):
    half_widths = _half_widths(size)
    image = _image(kind, shape, seed=size + shape[0])
    np.testing.assert_array_equal(
        morphology._flat_filter(image, half_widths, ufunc, identity),
        flat_filter_reference(image, half_widths, ufunc, identity),
    )


@pytest.mark.parametrize("ufunc,identity", OPS)
def test_production_sized_face_matches_reference(ufunc, identity):
    half_widths = _half_widths(101)
    image = _image("inverse_depth", (612, 612), seed=7)
    np.testing.assert_array_equal(
        morphology._flat_filter(image, half_widths, ufunc, identity),
        flat_filter_reference(image, half_widths, ufunc, identity),
    )