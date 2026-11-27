"""A/B on the saved real fixture: reference vs current stitch_surface_mesh and save_face_diagnostics.

Run inside the container after Invoke-Replay has copied /tmp/replay_fixture:
  Get-Content backend\tests\bench_stitch_diag.py -Raw | docker exec -i -w /app/backend <container> python -
"""

import filecmp
import os
import shutil
import sys
import tempfile
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.getenv("TESTS_DIR", "/app/backend/tests"))

from app.vision.pointcloud import stitch_surface_mesh
from app.vision.reconstruction_diagnostics import save_face_diagnostics
from _diagnostics_reference import save_face_diagnostics_reference
from _stitch_reference import stitch_surface_mesh_reference

FIXTURE = os.getenv("REPLAY_FIXTURE", "/tmp/replay_fixture")
DIRECTIONS = ("front", "right", "back", "left", "up", "down")

views, used, raw = {}, {}, {}
for direction in DIRECTIONS:
    with Image.open(f"{FIXTURE}/{direction}_rgb.png") as image:
        views[direction] = image.convert("RGB")
    used[direction] = np.load(f"{FIXTURE}/{direction}_depth_used_m.npy").astype(np.float32)
    raw[direction] = np.load(f"{FIXTURE}/{direction}_depth_raw_m.npy").astype(np.float32)


def best(fn, runs):
    times, out = [], None
    for _ in range(runs):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return min(times), out


print(f"{'stride':>6} {'reference':>10} {'current':>9} {'speedup':>8}  identical")
for stride in (1, 3, 6):
    kwargs = dict(stride=stride, seam_tolerance_m=0.15, seam_tolerance_ratio=0.04)
    t_ref, ref = best(lambda: stitch_surface_mesh_reference(views, used, **kwargs), 2)
    t_new, new = best(lambda: stitch_surface_mesh(views, used, **kwargs), 3)
    same = new[3] == ref[3] and all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(new[:3], ref[:3]))
    print(f"{stride:>6} {t_ref:>9.3f}s {t_new:>8.3f}s {t_ref / t_new:>7.1f}x  {same}  ({len(new[0]):,} vertices, {len(new[2]):,} triangles)")

root = tempfile.mkdtemp(prefix="diagbench-")
try:
    def timed(function, name):
        start = time.perf_counter()
        result = function(views, raw, used, os.path.join(root, name), stride=3)
        return time.perf_counter() - start, result

    t_ref, ref = timed(save_face_diagnostics_reference, "reference")
    t_new, new = timed(save_face_diagnostics, "current")
    a, b = os.path.join(root, "reference"), os.path.join(root, "current")
    names_a, names_b = sorted(os.listdir(a)), sorted(os.listdir(b))
    files_equal = names_a == names_b and all(
        filecmp.cmp(os.path.join(a, n), os.path.join(b, n), shallow=False) for n in names_a
    )
    summaries_equal = ref["faces"] == new["faces"] and list(ref["faces"]) == list(new["faces"])
    print(f"\ndiagnostics: reference {t_ref:.2f}s | current {t_new:.2f}s | {t_ref / t_new:.1f}x "
          f"| {len(names_a)} files byte-identical={files_equal} | summaries identical={summaries_equal}")
finally:
    shutil.rmtree(root, ignore_errors=True)