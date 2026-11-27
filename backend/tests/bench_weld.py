"""Time the original vs optimized seam welder on a ~1.5M-vertex cube mesh.

BENCH_ISOLATED (default 20000) appends vertices no triangle references, so the
general compaction path is timed. Set it to 0 to time the all-vertices-used path.
"""

import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path.cwd() / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from app.vision.pointcloud import FACE_SEAMS, _face_edge, _weld_cube_seams
from _weld_reference import weld_cube_seams_reference

G = 500
ISOLATED = int(os.getenv("BENCH_ISOLATED", "20000"))
FACES = sorted({s[0] for s in FACE_SEAMS} | {s[2] for s in FACE_SEAMS})
rng = np.random.default_rng(0)

grids, tri_parts, base = {}, [], 0
for face in FACES:
    ids = np.arange(base, base + G * G, dtype=np.int64).reshape(G, G)
    base += G * G
    grids[face] = ids
    a, b = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    c, d = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    tri_parts += [np.stack([a, c, b], 1), np.stack([b, c, d], 1)]
triangles = np.concatenate(tri_parts).astype(np.int32)

total = base + ISOLATED
points = rng.uniform(-3, 3, (total, 3)).astype(np.float32)
colors = rng.integers(0, 256, (total, 3), dtype=np.uint8)
for first, fs, second, ss, rev in FACE_SEAMS:
    a, b = _face_edge(grids[first], fs), _face_edge(grids[second], ss)
    if rev:
        b = b[::-1]
    direction = rng.normal(size=(len(a), 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    points[b] = (points[a] + 1e-3 * direction).astype(np.float32)

kwargs = dict(seam_tolerance_m=0.01, seam_tolerance_ratio=0.0)
print(f"vertices={len(points):,} (isolated={ISOLATED:,}) triangles={len(triangles):,}")


def best_of(fn, runs):
    times, out = [], None
    for _ in range(runs):
        t = time.perf_counter()
        out = fn(points, colors, triangles, grids, **kwargs)
        times.append(time.perf_counter() - t)
    return min(times), out


t_ref, ref = best_of(weld_cube_seams_reference, 2)
t_new, new = best_of(_weld_cube_seams, 5)

same = new[3] == ref[3] and all(np.array_equal(x, y) for x, y in zip(new[:3], ref[:3]))
print(f"welded={new[3]:,}  identical_output={same}")
print(f"reference: {t_ref:.3f} s | optimized: {t_new:.3f} s | speedup: {t_ref / t_new:.1f}x")