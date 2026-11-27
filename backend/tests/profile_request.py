"""Reproducible end-to-end and inclusive stage profile for the panorama API.

Run from the repository root or paste this file into the backend container.
Set DATA_ROOT to an isolated directory and PROFILE_IMAGE to a fixed panorama.
GPU timings synchronize CUDA around each request. The request timing pass is
uninstrumented; a separate request collects inclusive function timings.

Environment: PROFILE_IMAGE (default /tmp/jado.jpg), PROFILE_ROOM_HEIGHT (2.6),
PROFILE_RUNS (5), PROFILE_TOP (40).
"""

from __future__ import annotations

import functools
import importlib
import inspect
import os
import pkgutil
import statistics
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from PIL import Image

try:
    import psutil
except ImportError:  # Optional: useful on hosts without a process monitor.
    psutil = None

IMAGE = Path(os.getenv("PROFILE_IMAGE", "/tmp/jado.jpg"))
ROOM_HEIGHT = float(os.getenv("PROFILE_ROOM_HEIGHT", "2.6"))
RUNS = max(3, int(os.getenv("PROFILE_RUNS", "5")))
TOP = int(os.getenv("PROFILE_TOP", "40"))
CUDA = torch.cuda.is_available()

STATS: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
LOCK = threading.Lock()


def _sync() -> None:
    if CUDA:
        torch.cuda.synchronize()


def timed(name, fn, *, sync_cuda: bool = False):
    def record(start: float) -> None:
        if sync_cuda:
            _sync()
        elapsed = time.perf_counter() - start
        with LOCK:
            entry = STATS[name]
            entry[0] += 1
            entry[1] += elapsed

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def async_wrapper(*args, **kwargs):
            if sync_cuda:
                _sync()
            start = time.perf_counter()
            try:
                return await fn(*args, **kwargs)
            finally:
                record(start)

        return async_wrapper

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if sync_cuda:
            _sync()
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            record(start)

    return wrapper


def load_app_modules():
    package = importlib.import_module("app")
    names = ["app"]
    names.extend(info.name for info in pkgutil.walk_packages(package.__path__, "app."))
    loaded = []
    for name in names:
        try:
            loaded.append(importlib.import_module(name))
        except Exception as exc:  # noqa: BLE001 - profile independent modules when possible
            print(f"skip {name}: {type(exc).__name__}: {exc}")
    return loaded


def instrument_stages() -> tuple[int, set[str]]:
    """Wrap major route stages and selected overlapping reconstruction subtasks."""
    from app.api import routes
    from app.vision import layered_depth, morphology, pointcloud, reconstruction
    from app.vision import room_shell
    from app.vision import panorama_projection, reconstruction_diagnostics, room_layout

    # These route-level timers are disjoint and their sum gives a useful
    # estimate of work outside request parsing, response serialization, and
    # transport. Child timers below are diagnostic and intentionally overlap.
    route_targets = (
        (routes, "_read_upload", False),
        (routes, "_decode_uploaded_image", False),
        (routes, "project_equirectangular", False),
        (routes, "_analyze_views", False),
        (routes, "constrain_depth_maps_to_room", False),
        (routes, "save_face_diagnostics", False),
        (routes, "diagnose_vertical_wall_planes", False),
        (routes, "reconstruct_room_surfaces", False),
        (routes, "save_ply", False),
        (routes, "save_mesh_ply", False),
        (routes, "_write_depth_diagnostics_archive", False),
        (routes, "preview_point_cloud", False),
        (routes, "preview_surface_mesh", False),
    )
    child_targets = (
        (routes, "detect_image", False),
        (routes, "estimate_depth", True),
        (panorama_projection, "project_equirectangular", False),
        (room_layout, "constrain_depth_maps_to_room", False),
        (room_layout, "diagnose_vertical_wall_planes", False),
        (reconstruction, "estimate_room_shell", False),
        (reconstruction, "snap_depth_to_shell", False),
        (reconstruction, "estimate_background_layers", False),
        (reconstruction, "stitch_layered_surface_mesh", False),
        (reconstruction, "build_layered_point_cloud", False),
        (layered_depth, "_prepare_background_face", False),
        (layered_depth, "morph_open", False),
        (morphology, "_flat_filter", False),
        (layered_depth, "stitch_surface_mesh", False),
        (layered_depth, "build_dense_point_cloud", False),
        (pointcloud, "stitch_surface_mesh", False),
        (pointcloud, "build_dense_point_cloud", False),
        (room_shell, "_grid_normals", False),
        (room_shell, "snap_depth_to_shell", False),
        (reconstruction_diagnostics, "save_face_diagnostics", False),
    )

    root_names = {f"route.{name}" for _, name, _ in route_targets}
    count = 0
    patched = set()
    for module, attr, sync_cuda in route_targets + child_targets:
        key = (id(module), attr)
        if key in patched:
            continue
        original = getattr(module, attr)
        label = f"{module.__name__.removeprefix('app.')}.{attr}"
        if module is routes:
            label = f"route.{attr}"
        setattr(module, attr, timed(label, original, sync_cuda=sync_cuda))
        patched.add(key)
        count += 1
    return count, root_names


class PeakRSS:
    """Sample process RSS during one request; psutil remains optional."""

    def __init__(self, interval_s: float = 0.01) -> None:
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid()) if psutil is not None else None
        self.started = threading.Event()
        self.stopped = threading.Event()
        self.thread: threading.Thread | None = None
        self.start_bytes: int | None = None
        self.peak_bytes: int | None = None

    def _sample(self) -> int | None:
        if self.process is None:
            return None
        return int(self.process.memory_info().rss)

    def _run(self) -> None:
        self.started.set()
        while not self.stopped.is_set():
            sample = self._sample()
            if sample is not None:
                self.peak_bytes = max(self.peak_bytes or sample, sample)
            self.stopped.wait(self.interval_s)

    def __enter__(self):
        self.start_bytes = self._sample()
        self.peak_bytes = self.start_bytes
        if self.process is not None:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
            self.started.wait()
        return self

    def __exit__(self, *_exc) -> None:
        self.stopped.set()
        if self.thread is not None:
            self.thread.join()
        final_bytes = self._sample()
        if final_bytes is not None:
            self.peak_bytes = max(self.peak_bytes or final_bytes, final_bytes)


def post(client, payload: bytes):
    _sync()
    with PeakRSS() as memory:
        start = time.perf_counter()
        response = client.post(
            "/api/panorama/analyze",
            data={"room_height_m": str(ROOM_HEIGHT)},
            files={"file": (IMAGE.name, payload, "image/jpeg")},
        )
        _sync()
        elapsed = time.perf_counter() - start
    return response, elapsed, memory


def artifact_sizes(body: dict) -> dict[str, int]:
    from app.core.config import OUTPUTS_3D_DIR

    files = [body["point_cloud_filename"], body["surface_mesh_filename"]]
    artifact_id = body["diagnostics_url"].rsplit("/", 1)[-1]
    files.append(f"{artifact_id}_depth_diagnostics.zip")
    sizes = {
        name: (OUTPUTS_3D_DIR / name).stat().st_size
        for name in files
        if (OUTPUTS_3D_DIR / name).is_file()
    }
    face_dir = body.get("room_layout_diagnostics", {}).get("face_diagnostics", {}).get("directory")
    if face_dir and Path(face_dir).is_dir():
        sizes["face_diagnostics_directory"] = sum(
            path.stat().st_size for path in Path(face_dir).rglob("*") if path.is_file()
        )
    return sizes


def report_geometry(response) -> dict[str, object]:
    if response.status_code != 200:
        return {"http_status": response.status_code, "error": response.text[:500]}
    body = response.json()
    return {
        "http_status": response.status_code,
        "response_bytes": len(response.content),
        "point_count": body["point_cloud_points"],
        "vertex_count": body["surface_mesh_vertices"],
        "triangle_count": body["surface_mesh_triangles"],
        "artifact_bytes": artifact_sizes(body),
    }


def compare_zip_levels(client, payload: bytes, repeats: int) -> None:
    """Compare actual API request time with only the ZIP level varied."""
    from app.api import routes

    original = routes._write_depth_diagnostics_archive
    times: dict[int, list[float]] = {1: [], 6: []}
    sizes: dict[int, list[int]] = {1: [], 6: []}

    def at_level(level: int):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            kwargs["compresslevel"] = level
            return original(*args, **kwargs)

        return wrapped

    try:
        for repeat in range(repeats):
            levels = (6, 1) if repeat % 2 == 0 else (1, 6)
            for level in levels:
                routes._write_depth_diagnostics_archive = at_level(level)
                response, elapsed, _memory = post(client, payload)
                if response.status_code != 200:
                    raise RuntimeError(
                        f"ZIP level {level} comparison failed: "
                        f"HTTP {response.status_code} {response.text[:400]}"
                    )
                times[level].append(elapsed)
                details = report_geometry(response)
                archive_size = next(
                    size
                    for name, size in details["artifact_bytes"].items()
                    if name.endswith("_depth_diagnostics.zip")
                )
                sizes[level].append(archive_size)
    finally:
        routes._write_depth_diagnostics_archive = original

    for level in (6, 1):
        values = times[level]
        print(
            f"ZIP level {level} end-to-end requests: median={statistics.median(values):.3f}s "
            f"min={min(values):.3f}s max={max(values):.3f}s "
            f"archive_median={statistics.median(sizes[level])/1e6:.3f}MB "
            f"runs={','.join(f'{value:.3f}' for value in values)}"
        )
    old = statistics.median(times[6])
    new = statistics.median(times[1])
    print(
        f"paired ZIP-level comparison: speedup={old/new:.2f}x "
        f"runtime_reduction={(old-new)/old*100:.1f}%"
    )


def main() -> None:
    if not IMAGE.is_file():
        sys.exit(f"profile fixture not found: {IMAGE}")
    with Image.open(IMAGE) as image:
        image_dimensions = image.size
    payload = IMAGE.read_bytes()
    modules = load_app_modules()
    from app.core.config import OUTPUTS_3D_DIR
    from app.main import app as fastapi_app
    from app.vision.device import describe

    print(
        f"fixture={IMAGE.name} | dimensions={image_dimensions} | input_bytes={len(payload)}"
    )
    print(
        f"runtime={describe()} | room_height_m={ROOM_HEIGHT} | runs={RUNS} "
        f"| output_root={OUTPUTS_3D_DIR} | psutil={'available' if psutil else 'unavailable'}"
    )

    with TestClient(fastapi_app) as client:
        warmup, warmup_s, _ = post(client, payload)
        print(f"warm-up: HTTP {warmup.status_code} in {warmup_s:.2f}s")
        if warmup.status_code != 200:
            print(warmup.text[:800])
            return

        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        samples = []
        memory_samples = []
        last_response = warmup
        for _ in range(RUNS):
            response, elapsed, memory = post(client, payload)
            if response.status_code != 200:
                print(f"HTTP {response.status_code}: {response.text[:800]}")
                return
            samples.append(elapsed)
            last_response = response
            if memory.peak_bytes is not None and memory.start_bytes is not None:
                memory_samples.append(
                    (memory.start_bytes, memory.peak_bytes, memory.peak_bytes - memory.start_bytes)
                )

        print(
            "uninstrumented request wall: "
            f"median={statistics.median(samples):.3f}s "
            f"mean={statistics.mean(samples):.3f}s min={min(samples):.3f}s "
            f"max={max(samples):.3f}s runs={','.join(f'{s:.3f}' for s in samples)}"
        )
        print(f"geometry/artifacts={report_geometry(last_response)}")
        if memory_samples:
            print(
                "sampled process RSS MiB (start, peak, delta): "
                + "; ".join(
                    f"({start/2**20:.0f}, {peak/2**20:.0f}, {delta/2**20:.0f})"
                    for start, peak, delta in memory_samples
                )
            )
        if CUDA:
            print(
                "CUDA peak allocated/reserved MiB: "
                f"{torch.cuda.max_memory_allocated()/2**20:.0f}/"
                f"{torch.cuda.max_memory_reserved()/2**20:.0f}"
            )

        sweep_repeats = int(os.getenv("PROFILE_ZIP_SWEEP", "0"))
        if sweep_repeats:
            compare_zip_levels(client, payload, max(3, sweep_repeats))

        # This diagnostic pass measures selected route and child stages.
        # Route-root timers are disjoint; child timings overlap by design.
        instrumented_count, route_root_names = instrument_stages()
        STATS.clear()
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        profiled_response, profiled_wall, _ = post(client, payload)
        if profiled_response.status_code != 200:
            print(f"profile request failed: HTTP {profiled_response.status_code}")
            return
        route_root_s = sum(STATS[name][1] for name in route_root_names if name in STATS)
        print(
            f"\nselective stage profile (instrumented wall={profiled_wall:.3f}s; "
            f"{instrumented_count} boundaries):"
        )
        rows = sorted(STATS.items(), key=lambda item: item[1][1], reverse=True)[:TOP]
        print(f"{'stage (inclusive; child totals overlap)':<56}{'calls':>8}{'ms total':>12}")
        for name, (calls, total) in rows:
            print(f"{name:<56}{int(calls):>8}{total*1000:>12.1f}")
        print(
            "route residual (request wall minus disjoint route-stage timers; "
            f"includes framework, serialization, and transport): {profiled_wall-route_root_s:.3f}s"
        )


main()
