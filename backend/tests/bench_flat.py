"""A/B benchmark: pre-optimization _flat_filter vs current on 6 production-sized faces (erode+dilate), single-threaded."""
import statistics
import time
import tracemalloc

import cv2
import numpy as np

from _flat_reference import flat_filter_reference
from _scenes import room_scene
from app.vision import morphology

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
mask = np.ascontiguousarray(kernel != 0, dtype=np.uint8)
half_widths = morphology._row_half_widths(mask.tobytes(), 101, 101)
_, depths = room_scene(512, 512, seed=0)
faces = []
for depth in depths.values():
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.05)
    inverse = np.where(valid, 1.0 / np.maximum(depth, 0.05), 0.0).astype(np.float32)
    faces.append(np.pad(inverse, 50, mode="reflect"))


def run(flat_filter):
    out = []
    for face in faces:
        eroded = flat_filter(face, half_widths, np.minimum, np.float32(np.inf))
        out.append(flat_filter(eroded, half_widths, np.maximum, np.float32(-np.inf)))
    return out


def peak_mib(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 2**20


run_ref = lambda: run(flat_filter_reference)
run_new = lambda: run(morphology._flat_filter)
identical = all(np.array_equal(a, b) for a, b in zip(run_ref(), run_new()))
times = {"ref": [], "new": []}
for _ in range(7):
    for name, fn in (("ref", run_ref), ("new", run_new)):
        t0 = time.perf_counter()
        fn()
        times[name].append(time.perf_counter() - t0)
ref_ms = statistics.median(times["ref"]) * 1000
new_ms = statistics.median(times["new"]) * 1000
print(f"6 faces x (erode+dilate), 612x612, 101x101 ellipse, threads=1 identical={identical}")
print(f"ref: {ref_ms:.1f} ms  peak {peak_mib(run_ref):.1f} MiB")
print(f"new: {new_ms:.1f} ms  peak {peak_mib(run_new):.1f} MiB  speedup {ref_ms / new_ms:.2f}x")