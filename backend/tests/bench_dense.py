"""A/B benchmark: pre-optimization build_dense_point_cloud vs current, single-threaded. Usage: bench_dense.py [size]"""
import statistics
import sys
import time
import tracemalloc

import numpy as np
from PIL import Image

from _dense_reference import build_dense_point_cloud_reference
from _scenes import room_scene
from app.vision import parallel
from app.vision.pointcloud import build_dense_point_cloud

parallel._worker_count = lambda: 1
size = int(sys.argv[1]) if len(sys.argv) > 1 else 512
_, depths = room_scene(size, size, seed=0)
rng = np.random.default_rng(0)
views = {k: Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8)) for k in depths}


def peak_mib(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 2**20


run_ref = lambda: build_dense_point_cloud_reference(views, depths)
run_new = lambda: build_dense_point_cloud(views, depths)
ref, new = run_ref(), run_new()
identical = all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(ref[:3], new[:3])) and ref[3] == new[3]
times = {"ref": [], "new": []}
for _ in range(7):
    for name, fn in (("ref", run_ref), ("new", run_new)):
        t0 = time.perf_counter()
        fn()
        times[name].append(time.perf_counter() - t0)
ref_ms = statistics.median(times["ref"]) * 1000
new_ms = statistics.median(times["new"]) * 1000
print(f"size={size} points={len(ref[0])} threads=1 identical={identical}")
print(f"ref: {ref_ms:.1f} ms  peak {peak_mib(run_ref):.1f} MiB")
print(f"new: {new_ms:.1f} ms  peak {peak_mib(run_new):.1f} MiB  speedup {ref_ms / new_ms:.2f}x")