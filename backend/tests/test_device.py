from contextlib import nullcontext

import pytest
import torch

from app.vision import device


@pytest.fixture(autouse=True)
def clear_device_caches():
    """Prevent cached environment and hardware decisions leaking between tests."""
    device.get_device.cache_clear()
    device.get_precision.cache_clear()
    device.configure_backends.cache_clear()
    yield
    device.get_device.cache_clear()
    device.get_precision.cache_clear()
    device.configure_backends.cache_clear()


def test_forced_cpu_does_not_probe_cuda(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_DEVICE", "cpu")
    monkeypatch.setattr(
        device.torch.cuda,
        "is_available",
        lambda: pytest.fail("CUDA availability should not be queried"),
    )

    assert device.get_device() == torch.device("cpu")


def test_auto_falls_back_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_DEVICE", "auto")
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: False)

    assert device.get_device() == torch.device("cpu")


def test_forced_cuda_fails_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_DEVICE", "cuda")
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is not available"):
        device.get_device()


def test_invalid_device_setting_is_rejected(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_DEVICE", "tpu")

    with pytest.raises(ValueError, match="DEPTHROOM_DEVICE"):
        device.get_device()


def test_auto_falls_back_when_cuda_smoke_test_fails(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_DEVICE", "auto")
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        device,
        "_cuda_smoke_test",
        lambda: "RuntimeError: synthetic CUDA failure",
    )

    assert device.get_device() == torch.device("cpu")


def test_forced_cuda_fails_when_smoke_test_fails(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_DEVICE", "cuda")
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        device,
        "_cuda_smoke_test",
        lambda: "RuntimeError: synthetic CUDA failure",
    )

    with pytest.raises(RuntimeError, match="CUDA kernels failed"):
        device.get_device()


def test_cuda_is_selected_when_smoke_test_succeeds(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_DEVICE", "cuda")
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device, "_cuda_smoke_test", lambda: None)
    monkeypatch.setattr(
        device.torch.cuda,
        "get_device_name",
        lambda index: "Synthetic GPU",
    )

    assert device.get_device() == torch.device("cuda:0")


def test_device_selection_is_cached(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_DEVICE", "cpu")
    first = device.get_device()

    monkeypatch.setenv("DEPTHROOM_DEVICE", "cuda")

    assert device.get_device() == first


def test_cpu_ignores_requested_fp16_precision(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_DEVICE", "cpu")
    monkeypatch.setenv("DEPTHROOM_PRECISION", "fp16")

    assert device.get_precision() == "fp32"


def test_invalid_precision_is_rejected_even_on_cpu(monkeypatch):
    monkeypatch.setenv("DEPTHROOM_DEVICE", "cpu")
    monkeypatch.setenv("DEPTHROOM_PRECISION", "bf16")

    with pytest.raises(ValueError, match="DEPTHROOM_PRECISION"):
        device.get_precision()


@pytest.mark.parametrize("precision", ["fp32", "tf32", "fp16"])
def test_cuda_preserves_requested_precision(monkeypatch, precision):
    monkeypatch.setenv("DEPTHROOM_PRECISION", precision)
    monkeypatch.setattr(
        device,
        "get_device",
        lambda: torch.device("cuda:0"),
    )

    assert device.get_precision() == precision


@pytest.mark.parametrize(
    ("precision", "expected"),
    [
        ("tf32", "high"),
        ("fp32", "highest"),
        ("fp16", "highest"),
    ],
)
def test_backend_configuration_sets_matmul_precision(
    monkeypatch, precision, expected
):
    calls = []
    monkeypatch.setattr(
        device,
        "get_device",
        lambda: torch.device("cuda:0"),
    )
    monkeypatch.setattr(device, "get_precision", lambda: precision)
    monkeypatch.setattr(
        device.torch,
        "set_float32_matmul_precision",
        lambda value: calls.append(value),
    )

    device.configure_backends()

    assert calls == [expected]


def test_cpu_backend_configuration_does_not_change_matmul_precision(monkeypatch):
    calls = []
    monkeypatch.setattr(
        device,
        "get_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        device.torch,
        "set_float32_matmul_precision",
        lambda value: calls.append(value),
    )

    device.configure_backends()

    assert calls == []


@pytest.mark.parametrize("precision", ["fp32", "tf32"])
def test_non_fp16_inference_context_uses_inference_mode(
    monkeypatch, precision
):
    monkeypatch.setattr(device, "configure_backends", lambda: None)
    monkeypatch.setattr(device, "get_precision", lambda: precision)

    with device.inference_context():
        assert torch.is_inference_mode_enabled()


def test_fp16_inference_context_uses_cuda_autocast(monkeypatch):
    calls = []

    class RecordingContext:
        def __enter__(self):
            calls.append("enter")

        def __exit__(self, exc_type, exc_value, traceback):
            calls.append("exit")

    def fake_autocast(*, device_type, dtype):
        calls.append((device_type, dtype))
        return RecordingContext()

    monkeypatch.setattr(device, "configure_backends", lambda: None)
    monkeypatch.setattr(device, "get_precision", lambda: "fp16")
    monkeypatch.setattr(device.torch, "autocast", fake_autocast)

    with device.inference_context():
        assert torch.is_inference_mode_enabled()

    assert calls == [
        ("cuda", torch.float16),
        "enter",
        "exit",
    ]


def test_describe_returns_cpu_runtime_summary(monkeypatch):
    monkeypatch.setattr(
        device,
        "get_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(device, "get_precision", lambda: "fp32")

    result = device.describe()

    assert result["device"] == "cpu"
    assert result["precision"] == "fp32"
    assert result["torch"] == torch.__version__
    assert result["cuda_runtime"] == torch.version.cuda
    assert "gpu" not in result
    assert "vram_total_mib" not in result