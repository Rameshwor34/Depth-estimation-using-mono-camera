"""Function-level timing (inclusive) of reconstruct_room_surfaces on the saved fixture.

Run after Invoke-Replay has copied /tmp/replay_fixture into the container:
  Get-Content backend\tests\profile_replay.py -Raw | docker exec -i -w /app/backend <container> python -

Env: REPLAY_FIXTURE (/tmp/replay_fixture), MESH_STRIDE (3), PREVIEW_STRIDE (6),
     PROFILE_RUNS (2), PROFILE_TOP (28)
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

import numpy as np
from PIL import Image

FIXTURE = os.getenv("REPLAY_FIXTURE", "/tmp/replay_fixture")
MESH_STRIDE = int(os.getenv("MESH_STRIDE", "3"))
PREVIEW_STRIDE = int(os.getenv("PREVIEW_STRIDE", "6"))
RUNS = int(os.getenv("PROFILE_RUNS", "2"))
TOP = int(os.getenv("PROFILE_TOP", "28"))
DIRECTIONS = ("front", "right", "back", "left", "up", "down")

STATS = defaultdict(lambda: [0, 0.0])
LOCK = threading.Lock()


def timed(name, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            with LOCK:
                entry = STATS[name]
                entry[0] += 1
                entry[1] += elapsed

    return wrapper


def load_app_modules():
    package = importlib.import_module("app")
    loaded = [package]
    for info in pkgutil.walk_packages(package.__path__, "app."):
        try:
            loaded.append(importlib.import_module(info.name))
        except Exception as exc:  # noqa: BLE001
            print(f"skip {info.name}: {type(exc).__name__}: {exc}")
    return loaded


def instrument(modules):
    wrapped = {}
    for module in modules:
        for attr, obj in list(vars(module).items()):
            if (
                inspect.isfunction(obj)
                and obj.__module__ == module.__name__
                and not hasattr(obj, "cache_info")
                and not inspect.isgeneratorfunction(obj)
                and not inspect.iscoroutinefunction(obj)
            ):
                label = f"{module.__name__.removeprefix('app.')}.{attr}"
                wrapper = timed(label, obj)
                wrapped[obj] = wrapper
                setattr(module, attr, wrapper)
    for module in list(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith("app"):
            continue
        for attr, obj in list(vars(module).items()):
            if inspect.isfunction(obj) and obj in wrapped:
                setattr(module, attr, wrapped[obj])
    return len(wrapped)


def load_inputs():
    views, depths = {}, {}
    for direction in DIRECTIONS:
        with Image.open(f"{FIXTURE}/{direction}_rgb.png") as image:
            views[direction] = image.convert("RGB")
        depths[direction] = np.load(f"{FIXTURE}/{direction}_depth_used_m.npy").astype(
            np.float32, copy=False
        )
    return views, depths


def main():
    modules = load_app_modules()
    count = instrument(modules)
    reconstruction = importlib.import_module("app.vision.reconstruction")
    entry = reconstruction.reconstruct_room_surfaces  # already the timed wrapper
    print(f"instrumented {count} functions | runs={RUNS} | mesh_stride={MESH_STRIDE}")

    views, depths = load_inputs()
    entry(views, depths, None, mesh_stride=MESH_STRIDE, preview_stride=PREVIEW_STRIDE)  # warm-up
    STATS.clear()
    walls = []
    for _ in range(RUNS):
        views, depths = load_inputs()
        start = time.perf_counter()
        entry(views, depths, None, mesh_stride=MESH_STRIDE, preview_stride=PREVIEW_STRIDE)
        walls.append(time.perf_counter() - start)

    wall = sum(walls) / len(walls)
    print(f"\nreconstruct_room_surfaces wall: mean {wall:.2f}s (runs: {', '.join(f'{w:.2f}' for w in walls)})")
    rows = sorted(STATS.items(), key=lambda kv: kv[1][1], reverse=True)[:TOP]
    print(f"\n{'function (inclusive)':<54}{'calls/run':>10}{'s/run':>9}{'ms/call':>10}{'% wall':>8}")
    for name, (calls, total) in rows:
        per_run = total / RUNS
        print(f"{name:<54}{calls / RUNS:>10.1f}{per_run:>9.3f}{total / calls * 1000:>10.1f}{per_run / wall * 100:>7.1f}%")


main()