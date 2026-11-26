"""Per-function wall-time profile of POST /api/panorama/analyze (inclusive times).

Every plain top-level function in app.* is wrapped with a CUDA-synchronized timer
and rebound in every module that imported it. Run inside the backend container:

    Get-Content backend\tests\profile_request.py -Raw | docker compose exec -T -w /app/backend backend python -

Env: PROFILE_IMAGE (/tmp/jado.jpg), PROFILE_ROOM_HEIGHT (4.3), PROFILE_RUNS (2), PROFILE_TOP (30)
"""

import functools
import importlib
import inspect
import os
import pkgutil
import sys
import threading
import time
from collections import defaultdict

import torch
from fastapi.testclient import TestClient

IMAGE = os.getenv("PROFILE_IMAGE", "/tmp/jado.jpg")
ROOM_HEIGHT = float(os.getenv("PROFILE_ROOM_HEIGHT", "4.3"))
RUNS = int(os.getenv("PROFILE_RUNS", "2"))
TOP = int(os.getenv("PROFILE_TOP", "30"))
CUDA = torch.cuda.is_available()

STATS = defaultdict(lambda: [0, 0.0])
LOCK = threading.Lock()


def _sync():
    if CUDA:
        torch.cuda.synchronize()


def timed(name, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _sync()
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _sync()
            elapsed = time.perf_counter() - start
            with LOCK:
                entry = STATS[name]
                entry[0] += 1
                entry[1] += elapsed

    return wrapper


def load_app_modules():
    package = importlib.import_module("app")
    names = ["app"]
    for info in pkgutil.walk_packages(package.__path__, "app."):
        names.append(info.name)
    loaded = []
    for name in names:
        try:
            loaded.append(importlib.import_module(name))
        except Exception as exc:  # noqa: BLE001 - profiling must not abort on one module
            print(f"skip {name}: {type(exc).__name__}: {exc}")
    return loaded


def instrument(modules):
    wrapped_by_original = {}
    for module in modules:
        for attr, obj in list(vars(module).items()):
            if (
                inspect.isfunction(obj)
                and obj.__module__ == module.__name__
                and not hasattr(obj, "cache_info")  # keep lru_cache wrappers intact
                and not inspect.isgeneratorfunction(obj)
                and not inspect.iscoroutinefunction(obj)
            ):
                label = f"{module.__name__.removeprefix('app.')}.{attr}"
                wrapper = timed(label, obj)
                wrapped_by_original[obj] = wrapper
                setattr(module, attr, wrapper)
    # Rebind names that other modules imported with `from x import f`.
    for module in list(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith("app"):
            continue
        for attr, obj in list(vars(module).items()):
            if inspect.isfunction(obj) and obj in wrapped_by_original:
                setattr(module, attr, wrapped_by_original[obj])
    return len(wrapped_by_original)


def post(client):
    with open(IMAGE, "rb") as handle:
        payload = handle.read()
    start = time.perf_counter()
    response = client.post(
        "/api/panorama/analyze",
        data={"room_height_m": str(ROOM_HEIGHT)},
        files={"file": (os.path.basename(IMAGE), payload, "image/jpeg")},
    )
    _sync()
    return response, time.perf_counter() - start


def main():
    modules = load_app_modules()
    from app.main import app as fastapi_app

    count = instrument(modules)
    print(f"instrumented {count} functions | cuda={CUDA} | image={IMAGE} | runs={RUNS}")

    with TestClient(fastapi_app) as client:
        response, elapsed = post(client)
        print(f"warm-up: HTTP {response.status_code} in {elapsed:.2f}s (model load + first run)")
        if response.status_code != 200:
            print(response.text[:800])
            return

        STATS.clear()
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        walls = []
        for _ in range(RUNS):
            response, elapsed = post(client)
            if response.status_code != 200:
                print(f"HTTP {response.status_code}: {response.text[:800]}")
                return
            walls.append(elapsed)

    wall = sum(walls) / len(walls)
    print(f"\nrequest wall: mean {wall:.2f}s (runs: {', '.join(f'{w:.2f}' for w in walls)}) "
          f"| response {len(response.content) / 1e6:.1f} MB")
    if CUDA:
        print(f"peak CUDA allocated: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")

    rows = sorted(STATS.items(), key=lambda kv: kv[1][1], reverse=True)[:TOP]
    print(f"\n{'function (inclusive)':<54}{'calls/run':>10}{'s/run':>9}{'ms/call':>10}{'% wall':>8}")
    for name, (calls, total) in rows:
        per_run = total / RUNS
        print(
            f"{name:<54}{calls / RUNS:>10.1f}{per_run:>9.3f}"
            f"{total / calls * 1000:>10.1f}{per_run / wall * 100:>7.1f}%"
        )


main()