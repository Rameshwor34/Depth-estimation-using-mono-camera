"""Compute-device and precision policy: GPU when usable, CPU otherwise.

Environment:
  DEPTHROOM_DEVICE     auto (default) | cuda | cpu
  DEPTHROOM_PRECISION  fp32 (default) | tf32 | fp16
                       CUDA only; the CPU path always runs fp32.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Iterator

import torch

logger = logging.getLogger(__name__)

_DEVICE_CHOICES = {"auto", "cuda", "cpu"}
_PRECISION_CHOICES = {"fp32", "tf32", "fp16"}


def _cuda_smoke_test() -> str | None:
    """Return None if CUDA kernels really run, otherwise the failure reason."""
    try:
        x = torch.randn(64, 64, device="cuda")
        (x @ x).sum().item()
        torch.cuda.synchronize()
        return None
    except Exception as exc:  # noqa: BLE001 - any CUDA failure means "unusable"
        return f"{type(exc).__name__}: {exc}"


@lru_cache(maxsize=1)
def get_device() -> torch.device:
    """Pick the compute device once per process (GPU with CPU fallback)."""
    requested = os.getenv("DEPTHROOM_DEVICE", "auto").strip().lower()
    if requested not in _DEVICE_CHOICES:
        raise ValueError(
            f"DEPTHROOM_DEVICE must be one of {sorted(_DEVICE_CHOICES)}, "
            f"got '{requested}'."
        )
    if requested == "cpu":
        logger.info("Compute device: cpu (forced by DEPTHROOM_DEVICE)")
        return torch.device("cpu")

    if not torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError("DEPTHROOM_DEVICE=cuda but CUDA is not available.")
        logger.warning("CUDA not available; falling back to cpu")
        return torch.device("cpu")

    failure = _cuda_smoke_test()
    if failure is not None:
        if requested == "cuda":
            raise RuntimeError(
                f"DEPTHROOM_DEVICE=cuda but CUDA kernels failed: {failure}"
            )
        logger.warning("CUDA is visible but unusable (%s); falling back to cpu", failure)
        return torch.device("cpu")

    logger.info("Compute device: cuda:0 (%s)", torch.cuda.get_device_name(0))
    return torch.device("cuda:0")


@lru_cache(maxsize=1)
def get_precision() -> str:
    """Effective inference precision: fp32 | tf32 | fp16 (CPU is always fp32)."""
    requested = os.getenv("DEPTHROOM_PRECISION", "fp32").strip().lower()
    if requested not in _PRECISION_CHOICES:
        raise ValueError(
            f"DEPTHROOM_PRECISION must be one of {sorted(_PRECISION_CHOICES)}, "
            f"got '{requested}'."
        )
    if get_device().type != "cuda":
        if requested != "fp32":
            logger.info("Precision %s ignored on cpu; using fp32", requested)
        return "fp32"
    return requested


@lru_cache(maxsize=1)
def configure_backends() -> None:
    """Apply matmul precision once. cuDNN keeps PyTorch's default behavior."""
    if get_device().type != "cuda":
        return
    torch.set_float32_matmul_precision(
        "high" if get_precision() == "tf32" else "highest"
    )


@contextmanager
def inference_context() -> Iterator[None]:
    """inference_mode, plus fp16 autocast when DEPTHROOM_PRECISION=fp16 on CUDA."""
    configure_backends()
    with torch.inference_mode():
        if get_precision() == "fp16":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                yield
        else:
            yield


def describe() -> dict[str, Any]:
    """JSON-serializable runtime summary (for logs and a /health endpoint)."""
    device = get_device()
    info: dict[str, Any] = {
        "device": str(device),
        "precision": get_precision(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        free, total = torch.cuda.mem_get_info(device)
        info.update(
            gpu=props.name,
            compute_capability=f"{props.major}.{props.minor}",
            vram_total_mib=total >> 20,
            vram_free_mib=free >> 20,
            torch_allocated_mib=torch.cuda.memory_allocated(device) >> 20,
        )
    return info