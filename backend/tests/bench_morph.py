"""Time cv2.morphologyEx OPEN vs morph_open on a production-sized input."""

import pathlib
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path.cwd() / "backend"))
from app.vision.morphology import morph_open

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
rng = np.random.default_rng(0)
depth = rng.uniform(0.01, 12, (612, 612))
image = np.where(rng.random((612, 612)) < 0.8, 1.0 / np.maximum(depth, 0.05), 0.0).astype(np.float32)
print(f"cv2 {cv2.__version__} threads={cv2.getNumThreads()} | kernel ones={int(np.count_nonzero(kernel))} (production log: 7957)")


def best(fn, runs=5):
    times, out = [], None
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return min(times), out


t_cv, ref = best(lambda: cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel))
t_fast, new = best(lambda: morph_open(image, kernel))
print(f"identical={np.array_equal(ref, new)} | cv2: {t_cv * 1000:.0f} ms | morph_open: {t_fast * 1000:.0f} ms | speedup {t_cv / t_fast:.1f}x")