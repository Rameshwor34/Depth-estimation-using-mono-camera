"""Confirm the fast opening changes nothing in estimate_background_layers (real data).

Run after rebuilding the backend image and copying jado.jpg to /tmp:
  Get-Content backend\tests\verify_background_layers.py -Raw | docker compose exec -T -w /app/backend backend python -
"""

import copy
import importlib
import os
import sys
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

IMAGE = os.getenv("PROFILE_IMAGE", "/tmp/jado.jpg")
ROOM_HEIGHT = float(os.getenv("PROFILE_ROOM_HEIGHT", "4.3"))

layered = importlib.import_module("app.vision.layered_depth")
if not hasattr(layered, "morph_open"):
    sys.exit("layered_depth.morph_open is missing: apply the patch and rebuild first")
original_estimate = layered.estimate_background_layers
fast_open = layered.morph_open
captured = []


def rebind(original, replacement):
    for module in list(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith("app"):
            continue
        for attr, obj in list(vars(module).items()):
            if obj is original:
                setattr(module, attr, replacement)


def recorder(*args, **kwargs):
    if not captured:
        captured.append((copy.deepcopy(args), copy.deepcopy(kwargs)))
    return original_estimate(*args, **kwargs)


def flatten(value, path="result"):
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from flatten(value[key], f"{path}[{key!r}]")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from flatten(item, f"{path}[{index}]")
    else:
        yield path, np.asarray(value)


def timed_run(opener):
    layered.morph_open = opener
    best, result = None, None
    for _ in range(2):
        args, kwargs = copy.deepcopy(captured[0])
        start = time.perf_counter()
        result = original_estimate(*args, **kwargs)
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    return best, result


rebind(original_estimate, recorder)
from app.main import app as fastapi_app

with open(IMAGE, "rb") as handle:
    payload = handle.read()
with TestClient(fastapi_app) as client:
    response = client.post(
        "/api/panorama/analyze",
        data={"room_height_m": str(ROOM_HEIGHT)},
        files={"file": (os.path.basename(IMAGE), payload, "image/jpeg")},
    )
rebind(recorder, original_estimate)
print(f"request: HTTP {response.status_code}")
if not captured:
    sys.exit("estimate_background_layers was never called")

t_cv, out_cv = timed_run(lambda source, kernel: cv2.morphologyEx(source, cv2.MORPH_OPEN, kernel))
t_fast, out_fast = timed_run(fast_open)

mismatches = 0
count = 0
for (path, a), (_, b) in zip(flatten(out_cv), flatten(out_fast)):
    count += 1
    equal_nan = a.dtype.kind in "fc"
    if a.shape != b.shape or not np.array_equal(a, b, equal_nan=equal_nan):
        mismatches += 1
        print(f"MISMATCH at {path}: shape {a.shape} vs {b.shape}")
print(f"compared {count} outputs | mismatches={mismatches}")
print(f"estimate_background_layers: cv2 {t_cv:.3f}s -> fast {t_fast:.3f}s ({t_cv / t_fast:.1f}x)")