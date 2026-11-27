# Test Strategy

## 1. Purpose

This document describes how to run the existing automated tests and
records the validation scope established during the DepthRoom
modernization work.

The test suite is divided into backend API/reconstruction tests and
the independent EXIF extraction tests.

## 2. Environment

- Operating system: Windows
- Shell: PowerShell
- Python: 3.12.10
- Test runner: pytest 9.2.0
- Virtual environment: `.venv`

The Docker image uses Python 3.11. Docker runtime compatibility must be
verified separately.

## 3. Backend tests

Test location: `backend/tests/`

Run from the repository root:

```powershell
$env:PYTHONPATH = "$PWD\backend;$PWD\EXIF pipeline\src"
python -m pytest backend\tests -v
```

The backend suite covers API behavior and reconstruction-related
functionality. Upload validation coverage includes:

- Empty upload rejection.
- Maximum upload-size enforcement.
- Exact-limit upload acceptance.
- Invalid and truncated image rejection.
- MIME type and decoded image-format consistency.
- JPEG and PNG acceptance.
- Consistent validation across all three upload endpoints.
- Prevention of persistence for malformed uploads.
- Sanitized processing-error responses that do not expose local model or
  filesystem paths.
- Request-body limit enforcement for the three upload routes.
- Early rejection of oversized declared Content-Length values.
- Streaming enforcement when Content-Length is missing or understated.
- Exact request-body limit acceptance.
- Pass-through behavior for unrelated paths, methods, and ASGI scopes.
- Protection against attempting a second response after response start.

## 4. EXIF tests

Test location: `EXIF pipeline/tests/`

Run from the repository root:

```powershell
$env:PYTHONPATH = "$PWD\backend;$PWD\EXIF pipeline\src"
python -m pytest "EXIF pipeline\tests" -v
```

The EXIF suite validates the existing metadata-extraction functionality.
It is run separately so its import path and test results remain
independently visible.

## 5. Combined regression run

Run both suites from the repository root:

```powershell
$env:PYTHONPATH = "$PWD\backend;$PWD\EXIF pipeline\src"
python -m pytest backend\tests "EXIF pipeline\tests" -v
```

A combined run is useful after changes that may affect shared
dependencies or repository-wide behavior.

## 6. Additional checks

Python syntax compilation:

```powershell
python -m py_compile backend\app\api\routes.py backend\tests\test_api.py "EXIF pipeline\src\exif_extractor.py"
```

Dependency consistency:

```powershell
python -m pip check
```

Whitespace and patch validation:

```powershell
git diff --check
```

Repository state:

```powershell
git status --short
git diff --stat
```

## 7. Upload-hardening regression baseline

Recorded on 2026-11-22:

| Validation | Result |
|---|---:|
| Backend tests | 23 passed |
| EXIF tests | 36 passed |
| Combined total | 59 passed |
| Latest combined run | 9.09 seconds |
| Runtime upload/output storage audit | Passed; only `.gitkeep` files present |
| Syntax compilation | Passed |
| Dependency consistency | Passed |
| Git whitespace check | Passed |

The backend test run emitted one Starlette deprecation warning about
using HTTPX with starlette.testclient. It did not fail the suite.

## 8. Historical validation boundaries at upload-hardening baseline

The recorded local results do not establish:

- Compatibility with the Docker Python 3.11 runtime.
- Successful inference using every production model checkpoint.
- GPU behavior across different CUDA and driver combinations.
- Network-ingress or reverse-proxy request-body limits.
- Upload-concurrency safety and aggregate resource behavior under load.
- Performance under concurrent API requests.
- Reconstruction quality across a representative real-world panorama benchmark.
- Deployment readiness or complete security assurance.

At the time of this upload-hardening baseline, these items required
separate validation. The later cross-environment results below supersede
the Docker Python 3.11 compatibility item: the tested Docker suite passed.

## 9. Request-body middleware regression results

Validated on 2026-11-22:

| Validation | Result |
|---|---:|
| Middleware regression tests | 11 passed |
| Full backend regression suite | 179 passed |
| `git diff --check` | Passed |

The middleware tests exercise declared-length rejection, streamed-byte
counting, exact-limit acceptance, route/method exclusions, and response
handling after response transmission begins.

These are local application-level tests. They do not establish
network-ingress, reverse-proxy, concurrent-upload, or production
deployment behavior.

## Final cross-environment regression verification — 2026-11-22

### Host environment

- Python: 3.12.10.
- Point-cloud suite: **145 passed**.
- Backend suite: **179 passed**.
- Backend plus EXIF suite: **223 passed**.
- The latest combined host run completed in 18.56 seconds.
- The host run reported one non-blocking Starlette deprecation warning
  concerning the HTTPX integration.

### Docker environment

- Docker image: `depthroom:py311-audit`.
- Python: 3.11.18.
- Backend plus EXIF suite: **223 passed** in 13.13 seconds.
- The repository was mounted read-only.
- EXIF output was redirected to a separate temporary writable mount.
- Pytest was installed into a disposable `/tmp` runtime for the test run;
  the application image and repository were not modified by that installation.
- The temporary EXIF output directory was cleaned after the run.

### Interpretation and limits

The host and Docker results establish that the tested backend and EXIF
regression suites pass in the stated Python environments. They do not establish
GPU passthrough: `torch.cuda.is_available()` was false in the Docker
container. Docker GPU execution therefore remains unverified.

The Docker image uses `opencv-python-headless`; Ultralytics package metadata
declares `opencv-python` as its dependency. The `cv2` import and the complete
test suite succeeded, but this metadata difference remains an environment
compatibility note.

These application-level tests do not establish network-ingress behavior
outside the tested ASGI middleware, reverse-proxy limits, concurrent-upload
safety, GPU execution, or production deployment readiness.
