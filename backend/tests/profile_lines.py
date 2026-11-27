"""Line-level profile of the hottest reconstruction functions on a real request.

1. Sends one real POST /api/panorama/analyze (warms the models and records the
   arguments the route passes to reconstruct_room_surfaces).
2. Replays reconstruct_room_surfaces once on the main thread under line_profiler.

Run:
  Get-Content backend\tests\profile_lines.py -Raw | docker compose exec -T -w /app/backend -e PYTHONPATH=/tmp/lp backend python -

Env: PROFILE_IMAGE (/tmp/jado.jpg), PROFILE_ROOM_HEIGHT (4.3),
     PROFILE_TOP_LINES (8), PROFILE_FUNCS (comma-separated dotted paths)
"""

import copy
import importlib
import linecache
import os
import sys
import time

from fastapi.testclient import TestClient
from line_profiler import LineProfiler

IMAGE = os.getenv("PROFILE_IMAGE", "/tmp/jado.jpg")
ROOM_HEIGHT = float(os.getenv("PROFILE_ROOM_HEIGHT", "4.3"))
TOP_LINES = int(os.getenv("PROFILE_TOP_LINES", "8"))
ENTRY = "app.vision.reconstruction.reconstruct_room_surfaces"
DEFAULT_TARGETS = [
    "app.vision.pointcloud.stitch_surface_mesh",
    "app.vision.room_shell.snap_depth_to_shell",
    "app.vision.room_shell._grid_normals",
    "app.vision.reconstruction_diagnostics.save_face_diagnostics",
    "app.vision.layered_depth.estimate_background_layers",
    "app.vision.layered_depth.build_layered_point_cloud",
    "app.vision.pointcloud.build_dense_point_cloud",
]
TARGETS = [t for t in os.getenv("PROFILE_FUNCS", ",".join(DEFAULT_TARGETS)).split(",") if t]


def resolve(path):
    module_name, _, attr = path.rpartition(".")
    return getattr(importlib.import_module(module_name), attr)


def rebind(original, replacement):
    """Swap a function in every app module that holds a reference to it."""
    for module in list(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith("app"):
            continue
        for attr, obj in list(vars(module).items()):
            if obj is original:
                setattr(module, attr, replacement)


def main():
    from app.main import app as fastapi_app

    entry = resolve(ENTRY)
    captured = {}

    def recorder(*args, **kwargs):
        captured.setdefault("call", (copy.deepcopy(args), copy.deepcopy(kwargs)))
        return entry(*args, **kwargs)

    rebind(entry, recorder)
    with open(IMAGE, "rb") as handle:
        payload = handle.read()
    with TestClient(fastapi_app) as client:
        response = client.post(
            "/api/panorama/analyze",
            data={"room_height_m": str(ROOM_HEIGHT)},
            files={"file": (os.path.basename(IMAGE), payload, "image/jpeg")},
        )
    rebind(recorder, entry)
    print(f"request: HTTP {response.status_code}")
    if response.status_code != 200 or "call" not in captured:
        print(response.text[:800] if response.status_code != 200 else f"{ENTRY} was never called")
        return

    args, kwargs = captured["call"]
    profiler = LineProfiler()
    for path in TARGETS:
        profiler.add_function(resolve(path))

    start = time.perf_counter()
    profiler.enable_by_count()
    try:
        entry(*args, **kwargs)
    finally:
        profiler.disable_by_count()
    print(f"replay of {ENTRY.rpartition('.')[2]} under line_profiler: "
          f"{time.perf_counter() - start:.2f}s (inflated by tracing)\n")

    stats = profiler.get_stats()
    unit = stats.unit
    ranked = sorted(stats.timings.items(), key=lambda kv: -sum(t for _, _, t in kv[1]))
    for (filename, first, name), entries in ranked:
        total = sum(t for _, _, t in entries) * unit
        if total <= 0:
            continue
        shown = os.path.relpath(filename, "/app/backend")
        print(f"{name}  ({shown}:{first})  inclusive {total:.3f}s")
        for lineno, hits, t in sorted(entries, key=lambda e: -e[2])[:TOP_LINES]:
            source = linecache.getline(filename, lineno).strip()
            print(f"  L{lineno:<5}{hits:>8} hits{t * unit * 1000:>10.1f} ms{t * unit / total * 100:>6.1f}%  {source[:96]}")
        print()


main()