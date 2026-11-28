# Engineering Optimization Log

## Project

DepthRoom — monocular 360-degree panorama reconstruction.

This log records engineering changes, investigations, validation results,
and known limitations. Entries describe verified work rather than planned
or assumed improvements.

---

## 2026-11-22 — Upload validation and bounded application reads

### Problem

The three image-upload endpoints previously read the entire uploaded file
before checking the configured maximum upload size. This meant the
application-level size check happened after the file had already been
loaded into memory.

The endpoints also needed consistent validation of the declared MIME type
and the actual image content.

### Implementation

A shared asynchronous `_read_upload` helper was introduced.

It:

- Accepts only the configured JPEG and PNG MIME types.
- Reads at most `MAX_UPLOAD_BYTES + 1` bytes.
- Rejects empty uploads.
- Returns HTTP 413 when the configured size limit is exceeded.
- Closes the uploaded file in a `finally` block.

A shared `_decode_uploaded_image` helper was introduced.

It:

- Checks that the decoded image format matches the declared MIME type.
- Fully loads the image before downstream processing.
- Converts accepted images to RGB.
- Treats Pillow decompression-bomb warnings as errors.
- Converts malformed, truncated, unidentified, or unsafe image errors
  into the application's invalid-upload error.

The shared validation is used by:

- `POST /api/analyze`
- `POST /api/panorama/project`
- `POST /api/panorama/analyze`

The single-image analysis endpoint now validates and decodes the upload
before persisting the original uploaded bytes.

### Regression coverage

New tests cover:

- Empty uploads.
- Uploads exceeding the configured limit.
- Uploads exactly at the configured limit.
- Invalid image bytes.
- MIME type and image-format mismatches.
- Truncated PNG files.
- Valid PNG and JPEG uploads.
- Oversized uploads across all three endpoints.
- Malformed images across all three endpoints.
- Ensuring malformed uploads are not persisted.
- Verifying successful persistence of original and annotated images.
- Isolating persistence tests with temporary directories.

### Local validation results

Environment: project virtual environment, Python 3.12.10.

| Check | Result |
|---|---:|
| Backend test suite | 23 passed |
| EXIF test suite | 36 passed |
| Combined tests | 59 passed |
| Python syntax compilation | Passed |
| `pip check` | No broken requirements |
| `git diff --check` | Passed |

The backend test run reports one Starlette deprecation warning concerning
the use of HTTPX with `starlette.testclient`. It did not cause test failure
and remains a separate compatibility investigation.

### Request-body ingress protection

A `RequestBodyLimitMiddleware` ASGI middleware was added to enforce a
complete request-body limit on the same three upload routes.

Configuration:

- `MAX_UPLOAD_BYTES`: per-file limit, default 100 MiB.
- `MULTIPART_OVERHEAD_BYTES`: additional request allowance, fixed at 64 KiB.
- `MAX_REQUEST_BODY_BYTES`: sum of the two values, used by the middleware.

The middleware:

- Rejects a declared oversized `Content-Length` before invoking the
  downstream application.
- Counts streamed request-body bytes, so missing or understated
  `Content-Length` values do not bypass the limit.
- Returns HTTP 413 when the request exceeds the configured body limit
  before response transmission begins.
- Applies only to POST requests on the three configured upload paths.

The per-file reader remains necessary: the request-body limit includes
multipart framing and form data, while `_read_upload` enforces the actual
file-size limit.

### Remaining limitations

The ASGI middleware provides an application-level request-body limit. It
does not establish a separate network-ingress, reverse-proxy, or
deployment-level limit.

Upload-concurrency safety, aggregate memory pressure, and protection
against every upload-related resource-exhaustion scenario remain
unverified. The fixed 64 KiB multipart allowance should be revisited if
the endpoints begin accepting multiple files or substantially larger
form metadata.

### Status

Implementation and local regression verification completed on
2026-11-22. Changes have not yet been committed.

## Final verification update — 2026-11-22

The upload-ingress hardening and point-cloud singleton-dimension work were
verified after restoration of the point-cloud test parametrization.

### Point-cloud regression coverage

- Restored the parametrized cases in `backend/tests/test_pointcloud.py`.
- The restored test module contains 45 test functions, 30 parametrization
  decorators, and 105 parameter entries.
- Pytest collects 145 point-cloud test cases.
- The existing singleton-depth-dimension regression test was retained.
- Host Python 3.12 point-cloud suite: **145 passed**.

### Final regression results

- Host Python 3.12 backend suite: **179 passed**.
- Host Python 3.12 backend plus EXIF suite: **223 passed**.
- Docker Python 3.11 backend plus EXIF suite: **223 passed**.
- The latest host combined run completed in 18.56 seconds; the Docker combined
  run completed in 13.13 seconds.
- `git diff --check` passed during the repository integrity audit.

The Docker test run used a read-only repository mount and a separate temporary
writable mount for EXIF output. The temporary output directory was cleaned
after execution.

### Singleton-dimension normal calculation

The point-cloud normal calculation now uses the ordinary spatial gradient
when an image dimension has at least two samples. For a singleton dimension,
it uses the corresponding camera-ray tangent as a geometric fallback. This
avoids calling `numpy.gradient` on an axis with insufficient samples.

The fallback assumes locally constant depth along the singleton dimension.
It cannot recover an unobserved depth derivative along that axis. The normal
cross-product, normalization, and inward-facing correction remain unchanged.

These results extend the earlier 59-test upload-hardening baseline; that
baseline remains a historical record rather than the final test count.

No changes were committed as part of this verification.
## Baseline verification ? 2026-11-24

The repository was revalidated before beginning the next performance
optimization and end-to-end benchmarking phase.

### Host environment

- Python: 3.12.10.
- PyTorch: 2.14.1+cu132.
- PyTorch CUDA runtime: 13.2.
- CUDA available: yes.
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU.
- GPU count: 1.
- `pip check`: no broken requirements.

### Full regression baseline

The following suites were run together:

- `backend/tests`
- `frontend/tests`
- `EXIF pipeline/tests`

Result: **262 passed, 1 warning in 11.45 seconds**.

The warning is the existing Starlette deprecation warning concerning
HTTPX integration with `starlette.testclient`. It did not cause a test
failure and has not been changed as part of this baseline.

### Documentation and API audit

- README API response fields were checked against the Pydantic schemas.
- The room-layout preprocessing and room-shell reconstruction call chain
  were checked against the API route and reconstruction orchestrator.
- Frontend point-cloud and surface-mesh visualization fields were checked
  against the dashboard implementation.
- The request-body middleware was verified to enforce both declared and
  streamed request-body limits on the configured upload endpoints.
- The separate per-file upload limit remains enforced by `_read_upload`.
- README UTF-8 decoding and `git diff --check` passed.

No README replacement or broad rewrite was necessary.

### Benchmark readiness blockers

The required local model checkpoint files were not present:

- `backend/weights/yolo/yolov8n.pt`
- `backend/weights/depth_anything_v2/depth_anything_v2_metric_hypersim_vitb.pth`

The external benchmark input directory currently contains zero panoramas.
At least three fixed, authorized panorama inputs are required before the
planned benchmark can proceed.

Consequently, no model-backed end-to-end benchmark timings or reconstruction
quality measurements are claimed in this entry.

### Repository state

- Branch: `main`.
- HEAD: `2d9f2d6fc5493b50c4a899cd9deb8fa0f1ba8f28`.
- Three local commits ahead of `origin/main`.
- README modification retained.
- Three untracked room-layout test backups retained.
- No staging, commit, or push performed.

This entry records the verification baseline, not a performance improvement.
Optimization decisions must be based on measurements from the fixed benchmark
dataset once the missing inputs and licensed model checkpoints are available.

## 2026-11-27 — Current reconstruction and API profile

### Runtime and fixture

- Host Python 3.12.10; NumPy 2.5.4; OpenCV 4.14.0; PyTorch 2.14.1+cu132.
- CUDA was available on an NVIDIA GeForce RTX 5060 Laptop GPU with 8,150 MiB
  reported VRAM.
- YOLO and Depth Anything V2 checkpoints were present locally for this run.
- The end-to-end input was the fixed repository fixture `jado.jpg`; room-height
  prior was 2.6 m, device selection was `auto`, and precision was `fp32`.

### End-to-end API measurement

`backend/tests/profile_request.py` ran one warm-up request followed by three
measured requests. The warm-up, including model loading and first inference,
took 19.68 s. Warm request times were 8.87, 9.08, and 9.09 s, with a mean of
9.01 s. The response was approximately 7.0 MB and peak CUDA allocated memory
was 721 MiB.

The largest inclusive function totals were reconstruction at 4.40 s,
per-face background preparation at 3.32 s across six tasks, image analysis at
1.37 s, and point-cloud/mesh processing. Inclusive timings overlap across
threads and must not be added together. Depth inference totaled 0.78 s across
six views. This fixture indicates that CPU reconstruction and output
processing dominate the warm request; it does not establish behavior for
other panoramas or concurrent users.

### Worker and OpenCV thread sweep

The fixed reconstruction replay used six 512×512 faces, mesh stride 3, preview
stride 6, one warm-up and five measured runs per configuration. All seven
configurations produced exactly equal reconstruction outputs.

| Face workers | OpenCV threads | Median | Min–max |
|---:|---:|---:|---:|
| 1 | 1 | 8,116 ms | 7,160–8,204 ms |
| 2 | 1 | 4,609 ms | 4,520–4,830 ms |
| 3 | 1 | 3,750 ms | 3,594–3,897 ms |
| 6 | 1 | 2,873 ms | 2,813–2,902 ms |
| 3 | 4 | 3,738 ms | 3,629–3,761 ms |
| 6 | 4 | 2,831 ms | 2,721–2,934 ms |
| 6 | 20 | 2,905 ms | 2,812–3,033 ms |

Six face workers were fastest among the tested worker counts. With six
workers, OpenCV thread counts 1, 4, and 20 were close; the 2.6% median spread
between 4 and 20 threads is too small to justify imposing a process-wide
OpenCV thread setting. The default worker count remains unchanged.

### Security and feature review

Analysis endpoints now return generic processing-failure details and log the
full exception server-side, avoiding exposure of checkpoint and filesystem
paths. Regression tests inject local paths and verify that they are absent
from responses. Ranked feature candidates, requirements, and the decisions
needed before implementation are recorded in
`docs/engineering/feature-gap-report.md`.

### Current regression result

The combined backend, frontend, and EXIF suites passed **786 tests** with one
existing Starlette deprecation warning. No end-to-end benchmark files or
reconstruction artifacts were written to the default output directories. The
profile used the unique `DATA_ROOT`
`backend/data/temp/codex-profile-0174774ca1354d8d975a083da670ef9d`; the
artifacts remain there because the local command policy rejected cleanup of
that generated directory.

### Diagnostics archive compression experiment — 2026-11-27

On the host (Python 3.12.10, PyTorch 2.14.1+cu132, RTX 5060 Laptop GPU), `jado.jpg` was processed with `auto` device selection, FP32, and a 2.6 m room height. The uninstrumented pass used one warm-up and five measured requests: 3.859, 3.813, 3.932, 3.858, and 4.029 s (median 3.859 s). The response was 6,973,850 bytes; it contained 1,618,893 point samples, 1,612,344 vertices, and 3,189,086 triangles. Peak sampled host RSS was 2,715 MiB; CUDA peak allocated/reserved memory was 753/896 MiB. Each request retained about 140 MB of generated point cloud, mesh, compressed archive, and face diagnostics. These numbers characterize one fixture and one local machine.

The new `backend/tests/bench_diagnostics_compression.py` compares stored ZIP, Deflate level 1, and the previous Deflate level 6 using seven interleaved repetitions of the twelve NPY maps and JSON manifest. It verifies the SHA-256 of every decompressed member on every run. In this run, level 1 had a 1.614 s median and 10.290 MB archive; level 6 had a 2.022 s median and 10.229 MB archive. That is a 20.2% compression-stage median reduction for a 0.59% size increase, with identical decompressed bytes. Stored ZIP was much faster (0.112 s median) but 22.5% larger than level 6, so it was not selected. Host timings had wide ranges and are not a service-level guarantee.

The private archive writer now uses Deflate level 1. Paired end-to-end level 1/level 6 request timings were highly variable (level 6 median 3.941 s, level 1 median 4.722 s) and inconclusive; therefore no request-level speedup is claimed. Existing output schema and geometry are unchanged. The fixture has no ground-truth panorama geometry, so output counts and cross-view plane residuals are consistency observations, not accuracy scores. The full regression result after this change is recorded in the validation report.

### Reconstruction quality and runtime consistency

See `docs/testing/reconstruction-quality-report.md` for a fixed-fixture CPU/CUDA and bounded-concurrency report. The results show exact same-device depth-map repeatability and sub-centimeter cross-device differences on jado.jpg; they do not establish accuracy without ground-truth room geometry. An earlier fresh repeat on 2026-11-28 was blocked by Windows Application Control refusing to load torchvision's native extension. A later run on the same date succeeded; its measurements and limits are recorded below.

## 2026-11-28 — Panorama endpoint latency diagnosis

### Reconstruction replay and grid normals

On the Windows host, `replay_reconstruction.py` ran in compare mode against
`replay_baseline.pkl` with the six-face `replay_fixture`, mesh stride 3, preview
stride 6, and two runs. The uninstrumented best run was 1.29 s. All 102 output
leaves matched the saved baseline exactly (zero mismatches), whose recorded
runtime was 2.93 s. This reproduces a 2.28x replay speedup; it is specific to
this fixture and does not establish end-to-end API latency.

The separate `profile_replay.py` pass instrumented 62 functions and averaged
4.51 s (4.60 and 4.42 s). Its inclusive `_grid_normals` total was 2.258 s per
replay. These traced values are not production timings and are not directly
comparable to the earlier 0.342 s component measurement, which used a
different tracing run.

The untraced `bench_grid_normals.py` benchmark used six 512x512 faces, step 3,
and checked exact equality. The reference median was 217.6 ms and the current
implementation was 179.7 ms (1.21x); measured peak allocations were 56.0 and
58.3 MiB respectively. This is a standalone single-threaded CPU benchmark.

### End-to-end API measurements

The host run used Python 3.12.10, NumPy 2.5.4, OpenCV 4.14.0, PyTorch
2.14.1+cu132, CUDA runtime 13.2, and an NVIDIA GeForce RTX 5060 Laptop GPU
(FP32, 8,150 MiB total VRAM). The input was `jado.jpg` (2047x708, 389,224
bytes), with a 2.6 m room-height prior. `profile_request.py` used an isolated
`DATA_ROOT`, one warm-up, three uninstrumented measured requests, and one
instrumented request. The warm-up took 23.240 s; measured request times were
14.028, 13.067, and 13.044 s (13.067 s median). The response was 6,973,839
bytes. The request produced a 43.7 MB point cloud, 65.6 MB mesh, 10.3 MB
diagnostics archive, and 20.6 MB face-diagnostics directory.

The instrumented request took 13.260 s. Disjoint route-stage timings were:

| Route stage | Time |
|---|---:|
| `reconstruct_room_surfaces` | 5.782 s |
| diagnostics ZIP writing | 2.080 s |
| six-view analysis | 1.471 s |
| panorama projection | 0.784 s |
| vertical wall diagnostics | 0.558 s |
| face-diagnostics writing | 0.546 s |
| mesh PLY writing | 0.534 s |
| depth constraints | 0.431 s |
| surface preview | 0.379 s |
| point-cloud PLY writing | 0.339 s |
| point-cloud preview | 0.136 s |

The residual after summing disjoint route stages was 0.189 s and includes
framework work, response serialization, and transport. The child-function
timings overlap their parent stages and must not be added to this table.
The diagnostics archive writer took 2.080 s in that single instrumented
request, but this duration did not reproduce in a focused follow-up. On the
same inputs, five alternating Deflate-1 writes took a median 0.549 s to
memory and 0.541 s to a file, with identical archived members. Three direct
calls to the route's file-backed archive helper took a median 0.530 s. The
manifest was 12,753 bytes; JSON encoding plus indented serialization took a
median 0.001 s. Stored ZIP took 0.049 s but increased archive size from 10.290
to 12.591 MB. These measurements do not identify a persistent disk-I/O
bottleneck and do not justify changing the current compression setting without
a paired end-to-end comparison.

A separate local Uvicorn run returned HTTP 200 in 31.217 s on its first
request and 13.392 s on the next request; both delivered the complete response.
From the running Compose frontend container to `http://backend:8000`, one
request returned HTTP 200 in 24.852 s with a 6,981,291-byte response. Its
point-cloud PLY, mesh PLY, archive, and face-diagnostics directory were
verified in the persistent data volume and intentionally left in place. This
was a single Docker measurement, not a paired warm/cold comparison.

The frontend uses a 900 s request timeout and Compose connects it directly to
the backend; the 5 s Compose timeout applies only to the `/health` check. No
reverse proxy is configured in the project Compose files. These checks show
the local and Compose frontend-to-backend request paths completing, but do not
measure browser rendering or concurrent-user contention.

The current 13.067 s warm median is materially higher than the 3.859 s
measurement recorded on 2026-11-27. The runs were not controlled for host
load, storage, or other environmental differences, so the cause of that
discrepancy remains unresolved and no performance regression is claimed.

### Regression tests

On this checkout, `backend/tests/test_room_shell.py` passed (4 tests), the
panorama build and archive-failure cleanup API tests passed (2 tests), and the
full backend suite passed (757 tests in 87.88 s). Pytest reported an existing
cache write permission warning and a Starlette/httpx deprecation warning.
