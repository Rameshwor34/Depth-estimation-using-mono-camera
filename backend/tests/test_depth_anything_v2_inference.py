from contextlib import nullcontext

import numpy as np
import pytest
import torch
from PIL import Image

from app.vision import depth_anything_v2 as depth_module


class FakeDepthModel:
    def __init__(self, result):
        self.result = result
        self.received_image = None

    def infer_image(self, image):
        self.received_image = image.copy()
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _install_fake_model(monkeypatch, model):
    monkeypatch.setattr(
        depth_module,
        "get_model",
        lambda: (model, torch.device("cpu")),
    )
    monkeypatch.setattr(
        depth_module,
        "inference_context",
        nullcontext,
    )


def test_estimate_depth_rejects_non_pillow_input_before_loading_model(
    monkeypatch,
):
    monkeypatch.setattr(
        depth_module,
        "get_model",
        lambda: pytest.fail("Model should not load for invalid input"),
    )

    with pytest.raises(TypeError, match="Pillow Image"):
        depth_module.estimate_depth(np.zeros((4, 4, 3), dtype=np.uint8))


def test_estimate_depth_returns_float32_at_input_resolution(monkeypatch):
    expected = np.full((3, 5), 2.5, dtype=np.float64)
    model = FakeDepthModel(expected)
    _install_fake_model(monkeypatch, model)

    result = depth_module.estimate_depth(
        Image.new("RGB", (5, 3), color=(20, 40, 60))
    )

    assert result.shape == (3, 5)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, 2.5)


def test_estimate_depth_converts_rgb_input_to_bgr(monkeypatch):
    pixels = np.array(
        [[[10, 40, 200], [30, 80, 160]]],
        dtype=np.uint8,
    )
    image = Image.fromarray(pixels, mode="RGB")
    model = FakeDepthModel(np.ones((1, 2), dtype=np.float32))
    _install_fake_model(monkeypatch, model)

    depth_module.estimate_depth(image)

    expected_bgr = pixels[:, :, ::-1]
    np.testing.assert_array_equal(model.received_image, expected_bgr)


def test_estimate_depth_rejects_wrong_output_shape(monkeypatch):
    model = FakeDepthModel(np.ones((2, 2), dtype=np.float32))
    _install_fake_model(monkeypatch, model)

    with pytest.raises(RuntimeError, match="expected"):
        depth_module.estimate_depth(Image.new("RGB", (3, 2)))


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
    ids=["nan", "positive-infinity", "negative-infinity"],
)
def test_estimate_depth_rejects_nonfinite_output(monkeypatch, invalid_value):
    output = np.ones((2, 3), dtype=np.float32)
    output[0, 0] = invalid_value
    model = FakeDepthModel(output)
    _install_fake_model(monkeypatch, model)

    with pytest.raises(RuntimeError, match="non-finite"):
        depth_module.estimate_depth(Image.new("RGB", (3, 2)))


def test_estimate_depth_translates_cuda_oom_and_clears_cache(monkeypatch):
    model = FakeDepthModel(torch.cuda.OutOfMemoryError("synthetic OOM"))
    _install_fake_model(monkeypatch, model)

    calls = []
    monkeypatch.setattr(
        depth_module.torch.cuda,
        "empty_cache",
        lambda: calls.append("empty_cache"),
    )

    with pytest.raises(RuntimeError, match="CUDA out of memory") as exc_info:
        depth_module.estimate_depth(Image.new("RGB", (3, 2)))

    assert isinstance(exc_info.value.__cause__, torch.cuda.OutOfMemoryError)
    assert calls == ["empty_cache"]


def test_is_loaded_does_not_trigger_model_loading():
    depth_module.get_model.cache_clear()

    assert depth_module.is_loaded() is False
    assert depth_module.get_model.cache_info().currsize == 0