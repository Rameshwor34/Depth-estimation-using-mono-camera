"""morph_open must match cv2.morphologyEx(MORPH_OPEN) exactly."""

import pathlib
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path.cwd() / "backend"))

from app.vision import morphology
from app.vision.morphology import _row_half_widths, morph_open


def reference(source, kernel):
    return cv2.morphologyEx(source, cv2.MORPH_OPEN, kernel)


def make_image(kind, shape, seed):
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return rng.uniform(0, 20, shape).astype(np.float32)
    if kind == "quantized":  # many exact ties
        return rng.integers(0, 6, shape).astype(np.float32)
    if kind == "sparse":
        image = np.zeros(shape, dtype=np.float32)
        mask = rng.random(shape) < 0.05
        image[mask] = rng.uniform(0.05, 20, int(mask.sum()))
        return image
    depth = rng.uniform(0.01, 12, shape)  # "inverse_depth": like the real input
    valid = rng.random(shape) < 0.8
    return np.where(valid, 1.0 / np.maximum(depth, 0.05), 0.0).astype(np.float32)


KINDS = ["uniform", "quantized", "sparse", "inverse_depth"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("size", [15, 31, 51])
@pytest.mark.parametrize("shape", [(64, 80), (200, 333), (97, 41)])
def test_ellipse_matches_opencv(kind, size, shape):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    image = make_image(kind, shape, seed=size + shape[0])
    np.testing.assert_array_equal(morph_open(image, kernel), reference(image, kernel))


@pytest.mark.parametrize("kind", KINDS)
def test_production_sized_disk_matches_opencv(kind):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
    image = make_image(kind, (612, 612), seed=7)
    np.testing.assert_array_equal(morph_open(image, kernel), reference(image, kernel))


def test_image_smaller_than_kernel_matches_opencv():
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
    image = make_image("uniform", (40, 70), seed=3)
    np.testing.assert_array_equal(morph_open(image, kernel), reference(image, kernel))


@pytest.mark.parametrize(
    "shape_flag,ksize",
    [
        (cv2.MORPH_RECT, (21, 21)),
        (cv2.MORPH_CROSS, (31, 31)),
        (cv2.MORPH_ELLIPSE, (61, 31)),
        (cv2.MORPH_ELLIPSE, (31, 61)),
    ],
)
def test_other_symmetric_kernels_match_opencv(shape_flag, ksize):
    kernel = cv2.getStructuringElement(shape_flag, ksize)
    image = make_image("quantized", (150, 170), seed=11)
    np.testing.assert_array_equal(morph_open(image, kernel), reference(image, kernel))


def test_fast_path_is_taken_for_the_production_disk(monkeypatch):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
    image = make_image("uniform", (150, 150), seed=5)
    expected = reference(image, kernel)

    def boom(*args, **kwargs):
        raise AssertionError("fell back to cv2.morphologyEx")

    monkeypatch.setattr(morphology.cv2, "morphologyEx", boom)
    np.testing.assert_array_equal(morph_open(image, kernel), expected)


def test_ineligible_kernels_fall_back_and_still_match():
    triangle = np.tril(np.ones((31, 31), dtype=np.uint8))  # not centered runs
    even = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (30, 30))
    for kernel in (triangle, even):
        mask = np.ascontiguousarray(kernel != 0, dtype=np.uint8)
        assert _row_half_widths(mask.tobytes(), *mask.shape) is None
        image = make_image("uniform", (90, 90), seed=9)
        np.testing.assert_array_equal(morph_open(image, kernel), reference(image, kernel))


def test_nan_and_non_float32_inputs_fall_back_and_still_match():
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    with_nan = make_image("uniform", (80, 80), seed=1)
    with_nan[10, 10] = np.nan
    np.testing.assert_array_equal(morph_open(with_nan, kernel), reference(with_nan, kernel))
    as_uint8 = (make_image("uniform", (80, 80), seed=2) * 10).astype(np.uint8)
    np.testing.assert_array_equal(morph_open(as_uint8, kernel), reference(as_uint8, kernel))


def test_small_kernels_use_opencv_unchanged():
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    image = make_image("uniform", (60, 60), seed=4)
    np.testing.assert_array_equal(morph_open(image, kernel), reference(image, kernel))