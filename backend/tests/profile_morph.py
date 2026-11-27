"""Log arguments and cost of every cv2.morphologyEx call during one real request.

Run:
  Get-Content backend\tests\profile_morph.py -Raw | docker compose exec -T -w /app/backend backend python -
"""

import importlib
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
from fastapi.testclient import TestClient

IMAGE = os.getenv("PROFILE_IMAGE", "/tmp/jado.jpg")
ROOM_HEIGHT = float(os.getenv("PROFILE_ROOM_HEIGHT", "4.3"))
OP_NAMES = {0: "ERODE", 1: "DILATE", 2: "OPEN", 3: "CLOSE", 4: "GRADIENT",
            5: "TOPHAT", 6: "BLACKHAT", 7: "HITMISS"}


def brief(value):
    if isinstance(value, np.ndarray):
        return f"ndarray{value.shape}:{value.dtype}"
    if isinstance(value, dict):
        items = list(value.items())
        inner = ", ".join(f"{k}: {brief(v)}" for k, v in items[:2])
        return "{" + inner + (f", ... ({len(items)} items)" if len(items) > 2 else "") + "}"
    if hasattr(value, "size") and hasattr(value, "mode"):
        return f"Image{value.size}:{value.mode}"
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


STATS = defaultdict(lambda: [0, 0.0])
BIGGEST = {"count": 0, "kernel": None}
original_morph = cv2.morphologyEx


def morph(src, op, kernel, *args, **kwargs):
    start = time.perf_counter()
    result = original_morph(src, op, kernel, *args, **kwargs)
    elapsed = time.perf_counter() - start
    shape = tuple(kernel.shape) if kernel is not None else None
    ones = int(np.count_nonzero(kernel)) if kernel is not None else 0
    key = (OP_NAMES.get(int(op), int(op)), tuple(src.shape), str(src.dtype), shape, ones,
           repr(args) + repr(kwargs))
    STATS[key][0] += 1
    STATS[key][1] += elapsed
    if ones > BIGGEST["count"]:
        BIGGEST["count"], BIGGEST["kernel"] = ones, np.array(kernel)
    return result


cv2.morphologyEx = morph


def rebind(original, replacement):
    for module in list(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith("app"):
            continue
        for attr, obj in list(vars(module).items()):
            if obj is original:
                setattr(module, attr, replacement)


layered = importlib.import_module("app.vision.layered_depth")
original_estimate = layered.estimate_background_layers
logged = []


def recorder(*args, **kwargs):
    if not logged:
        logged.append((args, kwargs))
    return original_estimate(*args, **kwargs)


rebind(original_estimate, recorder)

print(f"cv2 {cv2.__version__} | threads={cv2.getNumThreads()} | optimized={cv2.useOptimized()} "
      f"| os.cpu_count={os.cpu_count()}")

from app.main import app as fastapi_app

with open(IMAGE, "rb") as handle:
    payload = handle.read()
with TestClient(fastapi_app) as client:
    response = client.post(
        "/api/panorama/analyze",
        data={"room_height_m": str(ROOM_HEIGHT)},
        files={"file": (os.path.basename(IMAGE), payload, "image/jpeg")},
    )
print(f"request: HTTP {response.status_code}")

if logged:
    args, kwargs = logged[0]
    print("\nestimate_background_layers called with:")
    for index, value in enumerate(args):
        print(f"  arg{index}: {brief(value)}")
    for name, value in kwargs.items():
        print(f"  {name}: {brief(value)}")

print(f"\n{'op':<9}{'src shape':<18}{'dtype':<9}{'kernel':<12}{'ones':>6}{'calls':>6}{'total s':>9}{'ms/call':>9}  extra")
for (op, shape, dtype, kshape, ones, extra), (calls, total) in sorted(
        STATS.items(), key=lambda kv: -kv[1][1]):
    print(f"{op:<9}{str(shape):<18}{dtype:<9}{str(kshape):<12}{ones:>6}{calls:>6}"
          f"{total:>9.3f}{total / calls * 1000:>9.1f}  {extra}")

kernel = BIGGEST["kernel"]
if kernel is not None:
    widths = [int(row.sum()) for row in kernel]
    contiguous = all(
        np.flatnonzero(row).size == 0 or np.ptp(np.flatnonzero(row)) + 1 == np.flatnonzero(row).size
        for row in kernel
    )
    centered = all(np.array_equal(row, row[::-1]) for row in kernel)
    print(f"\nlargest kernel {kernel.shape} dtype={kernel.dtype}: row widths = {widths}")
    print(f"each row is one contiguous run: {contiguous} | rows symmetric: {centered}")