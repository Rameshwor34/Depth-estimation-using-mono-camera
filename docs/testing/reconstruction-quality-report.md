# Reconstruction quality and repeatability evaluation

**Date:** 2026-11-28
**Fixture:** repository `jado.jpg`, 2047 × 708 pixels (389,224 input bytes)
**Parameters:** room-height input 2.6 m; six 512 × 512 cube faces; FP32.
**Scope:** fixed-fixture geometry consistency and repeatability only. This is not a reconstruction-accuracy study.

## Method

The real-model panorama endpoint was run using isolated `DATA_ROOT` directories on the local Windows host. One CUDA warm-up was followed by two concurrent identical panorama requests. Each response and diagnostics ZIP was checked; the six raw and six constrained depth-map arrays were compared by SHA-256 after decompression. A separate CPU-forced run used one warm-up and one measured request, also in an isolated output root. Same-device array repeatability was checked across each run's outputs. The concurrency harness is `backend/tests/profile_concurrency.py`; it records request status and latency, process RSS and CPU samples, CUDA memory where applicable, geometry counts, plane residuals, depth validity, and exact diagnostic-array hashes.

## Results

| Run | Device / concurrency | Warm-up | Request results | Sampled process RSS / CPU | Output storage | CUDA peak |
|---|---|---:|---|---:|---:|---:|
| CUDA | RTX 5060 Laptop, FP32 / 2 requests; 6 face workers; 20 logical CPUs | 15.095 s | 13.285 s and 14.540 s; both HTTP 200; batch 14.914 s | 1,717 MiB start; 2,453 MiB peak; +736 MiB; CPU peak 705.6% | 420,741,444 bytes across warm-up and two requests (123 files) | 785 MiB allocated / 900 MiB reserved |
| CPU | Host CPU, FP32 / 1 request | 59.087 s | 47.287 s; HTTP 200 | 1,998 MiB start; 2,832 MiB peak; +835 MiB; CPU peak 1,030.6% | 280,467,206 bytes across warm-up and one request (82 files) | 34 MiB allocated / 58 MiB reserved (incidental process CUDA context; model ran on CPU) |

Both CUDA requests and both CPU-run outputs had byte-identical raw and constrained NPY maps within their own device configuration. Across CPU and CUDA, the largest absolute raw-depth difference was 0.00602 m (mean absolute difference 0.000273 m across the six maps); constrained-depth maximum difference was 0.00228 m (mean 0.000111 m). Each of the six constrained maps contained 262,144 valid pixels at 512 × 512. This supports repeatability for this fixture and these runtime settings, not performance or accuracy guarantees for other machines or panoramas.

The quality diagnostics identified four cross-view wall candidates with median plane residuals between 0.0402 m and 0.0522 m. The room height result was 2.6 m under the supplied 2.6 m room-height prior; it therefore cannot be counted as a recovered-height accuracy result. The baseline output had 1,618,893 point samples, 1,612,344 mesh vertices, and 3,189,086 triangles. These counts and plane residuals are internal geometry-consistency measures.

## Limitations and interpretation

No surveyed room dimensions, reference depth maps, or ground-truth panorama geometry are present in the repository. Therefore width, length, height error, depth error, completeness, and true reconstruction accuracy cannot be computed. The residuals are distances to planes fitted from this model's own predictions; a low residual does not prove that a wall is in the correct physical location. The single `jado.jpg` fixture does not represent the range of rooms, materials, lighting, lens stitching, or occlusions seen in use.

A separate resumed run on 2026-11-28 could not initialize the native torchvision extension: Windows Application Control blocked `torchvision/_C_stable.pyd`. The existing Docker daemon was stopped, so container execution was not retried or restarted. This environment restriction prevents a fresh repeat of the earlier successful model-backed runs at this checkpoint; it is reported separately from the successful run measurements above.

GPU utilization was not sampled during those earlier host runs. The final post-lock host runs and Docker GPU-overlay run below subsequently sampled utilization with `nvidia-smi`; all measurements remain bounded single-host observations, not capacity guarantees.

A larger curated panorama suite (for example, 20–50 stratified scenes) is useful for detecting robustness regressions, and 200–300 scenes can support stronger coverage if the set is maintained. Those images alone still do not produce accuracy scores without reference geometry. A large new image collection is not required to finish this engineering audit; a smaller licensed, stratified set and a ground-truth subset would be a more useful next evaluation milestone.

## Post-lock host verification — 2026-11-28

After the single-flight cache and YOLO inference lock changes, the bounded profiler completed a CPU run and CUDA runs at concurrency two and four. All requests returned HTTP 200. Device was selected by the application and reported accurately; room-height input was 2.6 m, inference precision FP32, and the CUDA host exposed 20 logical CPUs with six face workers.

| Device / batch | Warm-up | Measured request times | Batch wall | Output growth | Host RSS start → peak | CPU peak | GPU utilization peak | CUDA allocation / reservation |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| CUDA, 2 requests | 30.779 s | 16.835 s; 15.340 s | 16.839 s | 280,494,296 bytes | 1,726 → 2,460 MiB (+735 MiB) | 883.2% | 56% (65 samples) | 785 / 900 MiB |
| CPU, 1 request | 52.849 s | 49.076 s | 49.078 s | 140,233,603 bytes | 2,219 → 2,867 MiB (+648 MiB) | 1,030.6% | Not applicable | 34 / 58 MiB process context only |
| CUDA, 4 requests | 25.082 s | 29.710 s; 30.723 s; 30.674 s; 30.646 s | 30.726 s | 560,988,592 bytes | 1,727 → 3,004 MiB (+1,278 MiB) | 964.1% | 63% (118 samples) | 1,064 / 1,188 MiB |

All twelve raw and constrained depth arrays were byte-identical across requests within each CUDA batch. The one CPU request also completed with all six 512 × 512 depth maps valid. CPU-to-CUDA depth differences remained at most 0.00602 m raw and 0.00228 m constrained. At four-request concurrency, all four outputs had identical point, vertex, and triangle counts to one another. No OOM or artifact collision occurred.

These are bounded measurements on one host and one panorama, not a production capacity guarantee. The four-request batch generated about 561 MB of persistent output; the confirmed policy is to retain outputs indefinitely and have the operator manage cleanup. The full suite was rerun after the lock changes: **796 passed, 1 existing Starlette deprecation warning** in 37.47 seconds.

## Docker deployment integration — 2026-11-28

The already-running project services were inspected without restarting or stopping them. The backend was healthy according to Docker, `/health` returned HTTP 200 with `{"status":"ok"}`, and the Streamlit frontend returned HTTP 200. Both existing services had restart count zero after the checks. The active backend was launched from the default Compose file and had no GPU device request, so that running deployment is CPU-only; it was left unchanged.

The merged GPU Compose configuration was run with `docker compose ... run --rm --no-deps` as a disposable backend container. It did not recreate project services or use the persistent `DATA_ROOT`: the test set `DATA_ROOT=/tmp/depthroom-docker-validation` inside the temporary container. PyTorch reported `2.15.0+cu132`, CUDA 13.2, and the NVIDIA GeForce RTX 5060 Laptop GPU (compute capability 12.0). A CUDA tensor operation succeeded. The same isolated run then exercised the actual panorama-analysis API path on `jado.jpg` (2047 × 708, 389,224 input bytes), with FP32, automatic device selection, 2.6 m room-height input, six face workers, and one concurrent measured request.

| Runtime | Warm-up | Request | Batch / output growth | Sampled process RSS | CPU peak | GPU peak / CUDA memory |
|---|---:|---:|---:|---:|---:|---:|
| Docker GPU overlay, CUDA FP32 | 15.345 s | HTTP 200, 4.393 s | 4.394 s / 138,949,047 bytes for one measured request | 3,187 → 3,768 MiB (+581 MiB) | 2,048.4% | 74% (18 samples); 687 MiB allocated / 764 MiB reserved |

The response was 6,981,038 bytes and reported 1,620,342 point samples, 1,613,781 mesh vertices, and 3,192,127 triangles. All six constrained depth maps had 262,144 valid pixels at 512 × 512. The diagnostics-download request returned successfully and contained twelve NPY depth maps. Wall-plane residuals were 0.0424, 0.0361, 0.0460, and 0.0400 m. These are model-internal consistency measurements, not ground-truth accuracy measurements. The run used one fixture and one measured request, so it is not a Docker capacity or repeatability claim.

The temporary run container exited and was automatically removed. The existing backend/frontend containers remained running with restart count zero; no existing container was stopped, restarted, or replaced. The disposable output directory lived in the removed container, not the persistent artifact volume. The Compose overlay therefore has verified GPU passthrough and an end-to-end real-model request, while the current default-stack backend remains CPU-only unless deployed with the documented GPU override.
