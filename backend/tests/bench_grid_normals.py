"""A/B benchmark: pre-optimization _grid_normals vs current on 6 production-sized faces (step 3), single-threaded."""
import statistics
import time
import tracemalloc

import numpy as np

from _scenes import room_scene
from _snap_reference import _grid_normals_reference
from app.vision.room_shell import _face_rays, _grid_normals

SIZE, STEP = 512, 3
_, depths = room_scene(SIZE, SIZE, seed=0)
faces = []
for direction, depth in depths.items():
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.05)
    faces.append(np.where(valid, depth, np.float32(0.0))[..., None] * _face_rays(direction, SIZE, SIZE, 90.0))


def run(fn):
    return [fn(points, STEP) for points in faces]


def peak_mib(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 2**20


run_ref = lambda: run(_grid_normals_reference)
run_new = lambda: run(_grid_normals)
identical = all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(run_ref(), run_new()))
times = {"ref": [], "new": []}
for _ in range(9):
    for name, fn in (("ref", run_ref), ("new", run_new)):
        t0 = time.perf_counter()
        fn()
        times[name].append(time.perf_counter() - t0)
ref_ms = statistics.median(times["ref"]) * 1000
new_ms = statistics.median(times["new"]) * 1000
print(f"6 faces x {SIZE}x{SIZE}, step={STEP}, single-threaded, identical={identical}")
print(f"ref: {ref_ms:.1f} ms  peak {peak_mib(run_ref):.1f} MiB")
print(f"new: {new_ms:.1f} ms  peak {peak_mib(run_new):.1f} MiB  speedup {ref_ms / new_ms:.2f}x")