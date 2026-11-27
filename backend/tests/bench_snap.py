"""A/B benchmark: pre-optimization snap_depth_to_shell vs current, single-threaded. Usage: bench_snap.py [size]"""
import statistics
import sys
import time
import tracemalloc

import numpy as np

from _scenes import room_scene
from _snap_reference import snap_face_reference
from app.vision import parallel
from app.vision.room_shell import estimate_room_shell, snap_depth_to_shell

parallel._worker_count = lambda: 1
size = int(sys.argv[1]) if len(sys.argv) > 1 else 512
_, depths = room_scene(size, size, seed=0)
planes = estimate_room_shell(depths)["planes"]
order = list(depths)


def run_ref():
    return [snap_face_reference(d, depths[d], planes) for d in order]


def run_new():
    snapped, ids, fractions = snap_depth_to_shell(depths, planes)
    return [(snapped[d], ids[d], fractions[d]) for d in order]


def peak_mib(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 2**20


ref, new = run_ref(), run_new()
identical = all(
    np.array_equal(a[0], b[0], equal_nan=True) and np.array_equal(a[1], b[1]) and a[2] == b[2]
    for a, b in zip(ref, new)
)
times = {"ref": [], "new": []}
for _ in range(7):
    for name, fn in (("ref", run_ref), ("new", run_new)):
        t0 = time.perf_counter()
        fn()
        times[name].append(time.perf_counter() - t0)
ref_ms = statistics.median(times["ref"]) * 1000
new_ms = statistics.median(times["new"]) * 1000
print(f"size={size} planes={len(planes)} threads=1 identical={identical}")
print(f"ref: {ref_ms:.1f} ms  peak {peak_mib(run_ref):.1f} MiB")
print(f"new: {new_ms:.1f} ms  peak {peak_mib(run_new):.1f} MiB  speedup {ref_ms / new_ms:.2f}x")