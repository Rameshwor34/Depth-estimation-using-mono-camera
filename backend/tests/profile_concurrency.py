"""Run a bounded real-model concurrent-upload check for one panorama fixture.

Run from the repository root with an isolated DATA_ROOT, for example:

    DATA_ROOT=/tmp/depthroom-concurrency python backend/tests/profile_concurrency.py

The script performs one warm-up followed by a bounded concurrent batch. It
retains generated artifacts in DATA_ROOT for inspection and never cleans them.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from PIL import Image

try:
    import psutil
except ImportError:  # Request timing and output checks still work without it.
    psutil = None

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = BACKEND_ROOT.parent
sys.path.insert(0, str(BACKEND_ROOT))
IMAGE = Path(os.getenv("PROFILE_IMAGE", REPOSITORY_ROOT / "jado.jpg")).resolve()
ROOM_HEIGHT = os.getenv("PROFILE_ROOM_HEIGHT", "2.6")
CONCURRENCY = max(1, min(4, int(os.getenv("PROFILE_CONCURRENCY", "2"))))
SAMPLE_INTERVAL = 0.05


def main() -> None:
    if not IMAGE.is_file():
        raise SystemExit(f"profile fixture not found: {IMAGE}")
    with Image.open(IMAGE) as image:
        dimensions = image.size
    payload = IMAGE.read_bytes()
    from app.core.config import DATA_ROOT, OUTPUTS_3D_DIR
    from app.main import app
    from app.vision.device import describe
    from app.vision.parallel import _worker_count

    process = psutil.Process() if psutil is not None else None
    stop_sampling = threading.Event()
    rss_samples: list[int] = []
    cpu_samples: list[float] = []
    gpu_util_samples: list[float] = []

    def sample() -> None:
        if process is None:
            return
        process.cpu_percent(interval=None)
        while not stop_sampling.wait(SAMPLE_INTERVAL):
            try:
                rss_samples.append(process.memory_info().rss)
                cpu_samples.append(process.cpu_percent(interval=None))
            except (psutil.Error, OSError):
                return

    def request(payload_bytes: bytes, index: int) -> tuple[int, float, dict, int, dict[str, str]]:
        started = time.perf_counter()
        with TestClient(app) as client:
            response = client.post(
                "/api/panorama/analyze",
                data={"room_height_m": ROOM_HEIGHT},
                files={"file": (IMAGE.name, payload_bytes, "image/jpeg")},
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"request {index} failed ({response.status_code}): {response.text[:500]}"
                )
            body = response.json()
            archive_response = client.get(body["diagnostics_url"])
            if archive_response.status_code != 200:
                raise RuntimeError(
                    f"request {index} diagnostics failed ({archive_response.status_code})"
                )
            with zipfile.ZipFile(io.BytesIO(archive_response.content)) as archive:
                depth_hashes = {
                    name: hashlib.sha256(archive.read(name)).hexdigest()
                    for name in archive.namelist()
                    if name.endswith(".npy")
                }
            if len(depth_hashes) != 12:
                raise RuntimeError(
                    f"request {index} diagnostics contained {len(depth_hashes)} depth maps; expected 12"
                )
        elapsed = time.perf_counter() - started
        return response.status_code, elapsed, body, len(response.content), depth_hashes

    runtime = describe()
    print(
        f"fixture={IMAGE.name} dimensions={dimensions} input_bytes={len(payload)} "
        f"room_height_m={ROOM_HEIGHT} device={runtime} concurrency={CONCURRENCY} "
        f"face_workers={_worker_count()} logical_cpus={os.cpu_count()} "
        f"data_root={DATA_ROOT}"
    )
    warmup = request(payload, 0)
    print(f"warm-up: HTTP {warmup[0]} elapsed={warmup[1]:.3f}s")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    gpu_monitor = None
    gpu_reader = None
    if str(runtime.get("device", "")).startswith("cuda"):
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            try:
                gpu_monitor = subprocess.Popen(
                    [
                        nvidia_smi,
                        "--id=0",
                        "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits",
                        "--loop-ms=250",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )

                def read_gpu_samples() -> None:
                    if gpu_monitor is None or gpu_monitor.stdout is None:
                        return
                    for line in gpu_monitor.stdout:
                        try:
                            gpu_util_samples.append(float(line.strip().split(",", 1)[0]))
                        except ValueError:
                            continue

                gpu_reader = threading.Thread(
                    target=read_gpu_samples,
                    name="depthroom-gpu-sampler",
                    daemon=True,
                )
                gpu_reader.start()
            except OSError:
                gpu_monitor = None
    output_bytes_before = sum(
        path.stat().st_size
        for path in OUTPUTS_3D_DIR.rglob("*")
        if path.is_file()
    )
    if process is not None:
        rss_samples.append(process.memory_info().rss)
    sampler = threading.Thread(
        target=sample,
        name="depthroom-resource-sampler",
        daemon=True,
    )
    if process is not None:
        sampler.start()
    try:
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
            futures = [executor.submit(request, payload, i + 1) for i in range(CONCURRENCY)]
            results = [future.result() for future in futures]
        batch_elapsed = time.perf_counter() - started
    finally:
        stop_sampling.set()
        if process is not None:
            sampler.join(timeout=2)
        if gpu_monitor is not None:
            if gpu_monitor.poll() is None:
                gpu_monitor.terminate()
            try:
                gpu_monitor.wait(timeout=2)
            except subprocess.TimeoutExpired:
                gpu_monitor.kill()
                gpu_monitor.wait(timeout=2)
        if gpu_reader is not None:
            gpu_reader.join(timeout=2)

    print(f"concurrent batch wall={batch_elapsed:.3f}s")
    output_bytes_after = sum(
        path.stat().st_size
        for path in OUTPUTS_3D_DIR.rglob("*")
        if path.is_file()
    )
    print(
        f"generated output growth={output_bytes_after - output_bytes_before} bytes "
        f"across {len(results)} request(s)"
    )
    for index, (status, elapsed, body, response_bytes, _) in enumerate(results, start=1):
        layout = body["room_layout_diagnostics"]
        candidates = layout["wall_plane_diagnostics"]["candidate_walls"]
        face_stats = layout["face_diagnostics"]["faces"]
        valid_depth_pixels = {
            name: values["used_depth"]["valid_pixels"]
            for name, values in face_stats.items()
        }
        print(
            f"request={index} HTTP={status} elapsed={elapsed:.3f}s "
            f"response_bytes={response_bytes} "
            f"point_count={body.get('point_cloud_points')} "
            f"vertices={body.get('surface_mesh_vertices')} "
            f"triangles={body.get('surface_mesh_triangles')} "
            f"height_m={layout['estimated_room_height_m']} "
            f"height_reason={layout['vertical_constraint_reason']!r} "
            f"wall_residuals_m={[wall['median_residual_m'] for wall in candidates]} "
            f"valid_depth_pixels={valid_depth_pixels}"
        )
    if len(results) > 1:
        reference_hashes = results[0][4]
        same_depth_maps = all(result[4] == reference_hashes for result in results[1:])
        if not same_depth_maps:
            raise RuntimeError("Depth-map archive bytes differed across identical fixture requests")
        print(
            f"repeatability: arrays_exact={same_depth_maps} "
            f"verified_maps={len(reference_hashes)}"
        )
    if rss_samples:
        print(
            f"process RSS start={rss_samples[0]/2**20:.0f}MiB "
            f"sampled_peak={max(rss_samples)/2**20:.0f}MiB "
            f"sampled_delta={(max(rss_samples)-rss_samples[0])/2**20:.0f}MiB"
        )
    elif psutil is None:
        print("process RSS/CPU samples unavailable (optional psutil package not installed)")
    if cpu_samples:
        print(f"process CPU sampled peak={max(cpu_samples):.1f}%")
    if gpu_util_samples:
        print(
            f"GPU utilization sampled peak={max(gpu_util_samples):.0f}% "
            f"samples={len(gpu_util_samples)}"
        )
    elif str(runtime.get("device", "")).startswith("cuda"):
        print("GPU utilization samples unavailable (nvidia-smi missing or unavailable)")
    if torch.cuda.is_available():
        print(
            f"CUDA peak allocated={torch.cuda.max_memory_allocated()/2**20:.0f}MiB "
            f"reserved={torch.cuda.max_memory_reserved()/2**20:.0f}MiB"
        )
    print(f"output_root={OUTPUTS_3D_DIR}")


if __name__ == "__main__":
    main()
