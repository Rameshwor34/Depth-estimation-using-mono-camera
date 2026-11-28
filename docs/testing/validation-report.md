# Validation Report

## 1. Validation snapshot

- Date: 2026-11-22
- Project: DepthRoom
- Branch: main
- Validation scope: upload-hardening milestone
- Environment: Windows, project virtual environment, Python 3.12.10

This report records the observed local validation results for the
upload-hardening changes. It is a historical snapshot, not a claim
that the entire project is production-ready.

## 2. Automated test results

| Test suite | Result |
|---|---:|
| Backend tests | 23 passed |
| EXIF tests | 36 passed |
| Total | 59 passed |

The combined regression run collected 59 tests and completed
successfully in 9.27 seconds on 2026-11-22.

The successful upload persistence test was also run independently:
1 passed. It verifies that the original upload is saved byte-for-byte
and that the annotated output is created in isolated temporary
directories. At the time of that independent test, the runtime data directory remained free of generated
test files.

A subsequent combined regression run on 2026-11-22 also passed all
59 tests in 8.91 seconds. The four successful upload test cases were
verified independently after introducing a shared temporary storage
helper: 4 passed.

The final runtime storage audit confirmed that all four directories
(uploads, outputs_2d, outputs_3d, and temp) contained only
their tracked .gitkeep files. No generated test artifacts remained
in the repository data directories.

The successful upload persistence test verifies that the original
upload is saved byte-for-byte and that the annotated output is
created in isolated temporary directories.

The final corrected integrity audit on 2026-11-22 also passed
all 59 tests, completing in 9.09 seconds. Python syntax compilation,
dependency consistency, runtime storage cleanliness, and Git diff
checks also passed during that audit.
## 3. Additional checks

| Check | Result |
|---|---|
| Python syntax compilation | Passed |
| `pip check` | No broken requirements |
| `git diff --check` | Passed |

The backend test run emitted one Starlette deprecation warning:
using HTTPX with `starlette.testclient` is deprecated in the installed
Starlette version. The warning did not fail the test suite.

The warning remains a separate compatibility investigation. No
dependency migration was performed as part of upload hardening.

## 4. Upload-hardening scope

The verified changes cover the three image-upload endpoints:

- `POST /api/analyze`
- `POST /api/panorama/project`
- `POST /api/panorama/analyze`

The shared upload reader enforces the configured application-level
read limit. The image decoder checks the actual format, fully loads
the image, and converts it to RGB before processing.

## 5. Git state at the time of validation

The work was performed on the `main` branch, tracking `origin/main`.

The upload-hardening source changes were not committed at the time
this report was prepared.

The documentation and `.gitattributes` additions are also intended
to remain uncommitted until the complete change set has been reviewed.

## 6. Limitations and outstanding validation at original upload-hardening baseline

This section preserves the limitations recorded for the original upload-hardening snapshot. Subsequent validation is documented in the final results section below.

These results do not establish:

- Production readiness or complete security assurance.
- A network-level or reverse-proxy request-body limit; only the
  application-level ASGI middleware has been locally validated.
- Safety under concurrent large uploads.
- Docker Python 3.11 runtime compatibility.
- Successful inference with every production checkpoint.
- Representative real-world reconstruction quality.
- Performance improvements under a controlled benchmark.

These areas require dedicated tests or measurements before they can
be reported as validated.

## 7. Report status

Historical validation snapshot for the upload-hardening milestone.
Subsequent changes must receive their own regression results and
should update the engineering records with dated evidence.

## 8. Follow-up validation — request-body middleware

**Date:** 2026-11-22

A subsequent application-level request-body guard was added for the
three upload POST routes. Its configured request limit is the per-file
`MAX_UPLOAD_BYTES` value plus a 64 KiB multipart-overhead allowance.

The middleware regression suite passed all 11 tests. The complete backend
suite subsequently passed all 179 tests in 9.30 seconds. `git diff --check`
also passed.

The backend run emitted one Starlette deprecation warning concerning
HTTPX integration with `starlette.testclient`. No dependency migration
was performed.

This follow-up verifies local ASGI middleware behavior. It does not
establish network-ingress or reverse-proxy limits, concurrent-upload
safety, Docker Python 3.11 compatibility, or production deployment
readiness. The original sections above remain the historical
upload-hardening validation snapshot.

## Final validation results — 2026-11-22

This section records the final regression results after the point-cloud
parametrization restoration and singleton-dimension normal fallback. Earlier
validation sections, including the original 59-test upload-hardening snapshot,
are retained as historical records.

### Host Python 3.12

| Validation | Result |
|---|---:|
| Point-cloud suite | 145 passed |
| Backend suite | 179 passed |
| Backend plus EXIF suite | 223 passed |

The latest combined backend and EXIF run completed in 18.56 seconds. One
non-blocking Starlette deprecation warning was reported.

### Docker Python 3.11

| Validation | Result |
|---|---:|
| Backend plus EXIF suite | 223 passed |

The run completed in 13.13 seconds using the `depthroom:py311-audit` image
(Python 3.11.18). The repository mount was read-only. EXIF output used a
separate temporary writable mount, which was cleaned after the run.

### Repository and environment checks

- `git diff --check` passed during the repository integrity audit.
- The point-cloud test restoration retained CRLF line endings and its audited
  SHA-256 was
  `e9e9b1f5912e2726f6b0210e4341ae582e50c3107aeb2b3548006344f4c362e7`.
- The Docker container reported `torch.cuda.is_available() == False`;
  GPU passthrough was not validated.
- The Docker image uses `opencv-python-headless`, while Ultralytics package
  metadata declares `opencv-python`. The `cv2` import and regression suite
  passed; the metadata difference remains documented as a compatibility note.

### Scope of the evidence

These results establish passing application-level regression suites in the
specified host and Docker Python environments. They do not establish GPU
execution, reverse-proxy or external network-ingress limits, concurrent-upload
safety, or production deployment readiness.

No staging, commit, push, branch change, or Git history modification was
performed for this documentation update.

## Current repository validation — 2026-11-27

The backend, frontend, and EXIF suites were run together under host Python
3.12.10 after the analysis-error sanitization change.

| Validation | Result |
|---|---:|
| Backend + frontend + EXIF tests | **786 passed, 1 warning** |
| Runtime | 69.92 seconds |
| Warning | Existing Starlette `TestClient` deprecation |
| `git diff --check` and staged equivalent | Passed |

API regression tests verify that fake local model and filesystem paths do not
appear in analysis or projection error responses. The run used a unique
pytest temporary directory. This is a host validation; Docker was unavailable
for this run. The separate model-backed profile used an isolated `DATA_ROOT`
under `backend/data/temp`; its generated artifacts remain in that unique
directory because local command policy rejected the cleanup command.

## Mission checkpoint validation — 2026-11-27

After the diagnostics compression change and profiler update, the complete backend, frontend, and EXIF test suites passed: **792 passed, 1 existing Starlette `TestClient` deprecation warning** in 64.77 seconds on host Python 3.12.10. The isolated pytest base directory was under the system temporary directory.

Additional checks passed: `compileall` for backend app and the two profiling/benchmark scripts; `pip check`; `docker compose config --quiet`; and `git diff --check`. The API regression suite includes the diagnostics archive member and array-preservation coverage. The benchmark additionally verifies each archived member's SHA-256. No Docker containers were restarted or changed.

The run does not establish reconstruction accuracy because the fixed `jado.jpg` fixture has no ground-truth geometry. Paired end-to-end compression measurements were inconclusive due to request timing variability; only the archive-compression component showed a repeatable median improvement in the recorded benchmark. GPU availability inside Docker, multi-user stress behavior, and a retention policy for generated artifacts remain open production-readiness items.

## Reliability checkpoint — bounded model-backed execution

On 2026-11-27, an isolated two-request concurrent CUDA run on `jado.jpg` returned HTTP 200 for both requests. Batch wall time was 14.914 seconds; per-request times were 13.285 and 14.540 seconds. Process RSS rose from 1,717 MiB to a sampled peak of 2,453 MiB (+736 MiB), CUDA peaked at 785 MiB allocated / 900 MiB reserved, and diagnostic NPY arrays were byte-identical across the concurrent outputs. This is a bounded two-request observation, not a capacity limit or production load guarantee.

The isolated CUDA output root contained 420,741,444 bytes across the warm-up and two measured analyses (123 files). The run used six face workers on a 20-logical-CPU host; sampled process CPU peaked at 705.6%. The separate CPU-only output root contained 280,467,206 bytes across warm-up and one measured analysis (82 files); process CPU peaked at 1,030.6%. GPU utilization was not sampled, so this evidence is not sufficient for capacity planning.

A separate CPU-forced run returned HTTP 200 after a 59.087-second warm-up and a 47.287-second request. Sampled RSS rose from 1,998 MiB to 2,832 MiB (+835 MiB); repeat outputs on CPU were byte-identical. CPU and CUDA raw depth differed by at most 0.00602 m and constrained depth by at most 0.00228 m on this fixture. See `docs/testing/reconstruction-quality-report.md` for method and limits.

A fresh model-backed attempt on 2026-11-28 failed during `torchvision` initialization because Windows Application Control blocked its native extension. Docker Desktop's daemon was also unavailable. These are environment execution limits; no policy bypass or Docker restart was attempted. CUDA inference in Docker remains unverified.

## Final resumed regression run — 2026-11-28

The full backend, frontend, and EXIF suite passed after the quality report and bounded-concurrency harness changes: **792 passed, 1 existing Starlette `TestClient` deprecation warning** in 71.31 seconds. Backend application code was unchanged in this checkpoint; the run covers the complete existing regression suite.

`backend/tests/profile_concurrency.py` compiles and now reports worker configuration, request geometry and wall-consistency fields, exact decompressed depth-array hashes, generated output growth, and optional CUDA device 0 utilization samples via `nvidia-smi`. No GPU utilization samples were captured in the existing runs. A fresh end-to-end execution on this date was blocked before model inference because Windows Application Control denied loading the torchvision native extension. Docker Compose configuration parses, but Docker execution and container GPU behavior are unavailable while the daemon is stopped.

## Cancellation-cleanup checkpoint — 2026-11-28

Added `test_panorama_cancellation_removes_all_partial_artifacts`. The test cancels the panorama-analysis task during mesh writing after diagnostics, a point cloud, and a partial mesh have been created; the route's `finally` cleanup removed every artifact from the isolated output root. The focused test passed in 1.84 seconds.

The subsequent full backend, frontend, and EXIF regression run passed: **793 passed, 1 existing Starlette deprecation warning** in 72.23 seconds. The only additional code change in this checkpoint is test coverage; production route behavior was not changed.

## Single-flight initialization checkpoint — 2026-11-28

Added a single-flight LRU wrapper for YOLO and Depth Anything V2 model loading and serialized use of the shared YOLO model around lazy predictor setup/invocation. Deterministic tests cover simultaneous cold cache misses, the actual YOLO loader, and concurrent YOLO callers: **3 passed**. `compileall` also passed.

The last complete suite result (793 passed, 1 existing warning) predates this lock change. A fresh focused invocation that also collected torch-dependent device/inference tests failed during collection because Windows Application Control blocked `c10_cuda.dll` and `torch.dll`. The two non-PyTorch lock tests passed separately. No security policy workaround was attempted.

The user confirmed generated images and artifacts should be retained indefinitely with operator-managed cleanup. The README now documents this behavior; no automatic deletion mechanism was introduced.

The output-profile proposal remains deferred at the user's direction; the existing full-output behavior stays unchanged.

The concurrency profiler treats `psutil` as optional: when it is unavailable, request timing, geometry, depth hashes, GPU memory, and output-growth checks can still run, while host RSS/CPU samples are marked unavailable.

## Final post-lock verification — 2026-11-28

The complete backend, frontend, and EXIF regression suite was rerun after the model initialization and YOLO predictor locking changes: **796 passed, 1 existing Starlette `TestClient` deprecation warning** in 37.47 seconds.

The real-model profiler then passed with CPU-forced inference and CUDA concurrency batches of two and four. Every request returned HTTP 200. Within both CUDA batches, all twelve NPY depth maps were byte-identical across requests. The four-request batch completed in 30.726 seconds, generated 560,988,592 output bytes, sampled 1,278 MiB process RSS growth, CUDA allocation/reservation peaked at 1,064/1,188 MiB, and `nvidia-smi` sampled GPU utilization up to 63%. CPU fallback returned HTTP 200 in 49.076 seconds after a 52.849-second warm-up. Detailed values and limitations are in `docs/testing/reconstruction-quality-report.md`.

Default and merged GPU Docker Compose configuration parse correctly. At this earlier checkpoint the daemon was unavailable; the final Docker integration was subsequently completed and is recorded below.

## Final Docker integration verification — 2026-11-28

Without stopping or restarting existing services, the current project backend was confirmed Docker-healthy; `/health` returned HTTP 200 and `{"status":"ok"}`; the frontend returned HTTP 200. Existing backend and frontend restart counts remained zero. Inspection showed the active default-stack backend had `DeviceRequests=null`, which means that running deployment was CPU-only.

The merged GPU Compose overlay was exercised with a disposable `run --rm --no-deps` backend container. PyTorch detected the NVIDIA GeForce RTX 5060 Laptop GPU and successfully allocated and computed a CUDA tensor. A real `jado.jpg` panorama request then returned HTTP 200 using CUDA FP32. Warm-up was 15.345 s; the measured request took 4.393 s. It generated 138,949,047 bytes under a temporary container-local `/tmp` data root, returned a 6,981,038-byte response, and exposed a diagnostics archive with twelve depth arrays. Sampled process RSS grew 581 MiB (3,187 to 3,768 MiB); sampled CPU peaked at 2,048.4%; GPU utilization peaked at 74% over 18 samples; CUDA allocated/reserved memory peaked at 687/764 MiB. Geometry was 1,620,342 point samples, 1,613,781 vertices, and 3,192,127 triangles; all six constrained maps had 262,144 valid pixels. Detailed setup and limitations are in `docs/testing/reconstruction-quality-report.md`.

The disposable container was removed on exit; existing project containers remained running and were not restarted or stopped. The tested GPU overlay provides GPU passthrough, while the active default Compose deployment remains CPU-only. The full backend/frontend/EXIF suite had passed after the latest application-code change: **796 passed, 1 existing Starlette deprecation warning**.
