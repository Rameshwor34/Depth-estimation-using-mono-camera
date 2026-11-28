# Technical Decisions

This document records implementation decisions and their rationale.
Decisions may be revisited when new test results or deployment evidence
justify a change.

---

## TD-001 — Centralize upload reading and image decoding

**Decision:** Use shared `_read_upload` and `_decode_uploaded_image`
helpers for all image-upload endpoints.

**Rationale:** Consistent validation reduces duplicated logic and makes
the upload behavior easier to test and maintain.

**Trade-off:** These helpers enforce per-file validation. They are
complemented by the application-level ASGI request-body guard documented
in TD-009. Neither mechanism replaces network-ingress or reverse-proxy
controls.

## TD-002 — Read one byte beyond the configured upload limit

**Decision:** Read at most `MAX_UPLOAD_BYTES + 1` bytes.

**Rationale:** Reading one extra byte distinguishes a file exactly at
the configured limit from one that exceeds it, without reading the
entire oversized file into the helper's byte buffer.

**Behavior:** Empty files are rejected. Files larger than the configured
limit receive HTTP 413.

## TD-003 — Validate both declared MIME type and decoded format

**Decision:** Accept only the configured JPEG and PNG MIME types, and
verify that Pillow identifies the corresponding actual image format.

**Rationale:** A client-provided MIME type alone does not establish the
format of the uploaded content.

## TD-004 — Fully decode images before downstream processing

**Decision:** Load the image before passing it to inference or panorama
processing, then convert it to RGB.

**Rationale:** This surfaces many malformed or truncated image errors
during validation rather than later in the processing pipeline.

## TD-005 — Treat Pillow decompression-bomb warnings as errors

**Decision:** Elevate `Image.DecompressionBombWarning` to an exception
within the image-decoding operation.

**Rationale:** Images with excessive decoded dimensions should not
silently proceed through the normal processing path.

**Limitation:** This is not a complete image-decoder resource-governance
or request-concurrency strategy.

## TD-006 — Validate before persisting uploaded image bytes

**Decision:** The `/api/analyze` endpoint validates and decodes the
uploaded image before saving its original bytes.

**Rationale:** Invalid image content should not be persisted as an
accepted upload.

## TD-007 — Keep repository line-ending rules local to the repository

**Decision:** Add a repository `.gitattributes` file rather than
changing the user's global Git configuration.

**Rationale:** Repository behavior should be reproducible without
altering unrelated projects on the machine.

**Status:** Initial text and binary-file classification rules added.
Their impact on existing tracked files must be reviewed before staging.

## TD-008 — Separate engineering records from product documentation

**Decision:** Keep implementation history, technical decisions, test
strategy, and validation evidence under `docs/`. Keep the root README
focused on explaining the project, setup, usage, architecture, and
limitations to users and contributors.

**Rationale:** This keeps the product overview readable while preserving
the engineering evidence needed to understand the modernization work.

## TD-009 — Enforce request-body limits before multipart processing

**Decision:** Register `RequestBodyLimitMiddleware` for the three image
upload POST routes.

**Configuration:**

- `MAX_UPLOAD_BYTES` defaults to 100 MiB and remains the per-file limit.
- `MULTIPART_OVERHEAD_BYTES` adds a fixed 64 KiB allowance for multipart
  framing and form data.
- `MAX_REQUEST_BODY_BYTES` is the sum used by the middleware.

**Rationale:** A bounded file read alone does not constrain the complete
HTTP request body consumed by multipart parsing. The middleware counts
streamed request bytes and rejects requests exceeding the body limit.

**Trade-off:** The middleware is application-level protection for the
configured routes. It does not configure a network server or reverse
proxy, and it does not establish upload-concurrency safety. The multipart
allowance must be revisited if request structure becomes more complex.

## TD-010 — Point-cloud normals for singleton image dimensions

**Date:** 2026-11-22
**Status:** Implemented and regression-tested

### Context

`numpy.gradient` cannot estimate a derivative along an axis containing only
one sample. Point-cloud construction must nevertheless handle depth maps
whose height or width is one pixel.

### Decision

Use the regular numerical gradient on each axis with at least two samples.
For an axis of length one, calculate the corresponding tangent from the
camera-ray geometry and the depth values, using the local constant-depth
assumption along that axis.

The existing normal cross-product, normalization, and inward-facing
orientation correction are retained.

### Consequences and limitations

- Singleton-height and singleton-width depth maps no longer fail solely
  because a gradient is requested along an undersized axis.
- The fallback provides a geometric tangent under a locally constant-depth
  assumption; it cannot infer the missing depth derivative.
- Consequently, normals for singleton dimensions remain an approximation
  where depth would otherwise vary along the unobserved dimension.
- Regression coverage includes the singleton-dimension cases across all six
  projected faces.

### Verification

The point-cloud suite collected and passed 145 cases under host Python 3.12.
The latest full backend plus EXIF suite passed 223 cases under host Python 3.12
and 223 cases under Docker Python 3.11. The runs completed in 18.56 seconds
(host) and 13.13 seconds (Docker).

## TD-011 — Keep internal processing errors out of API responses

**Date:** 2026-11-27
**Status:** Implemented and regression-tested

### Context

Model-loading and filesystem exceptions can include local checkpoint paths.
Returning exception text from analysis routes exposed these details to API
clients.

### Decision

Image analysis and panorama reconstruction routes return their existing
generic 500 error details for processing failures. Panorama projection keeps
its existing client-error status for handled projection failures, but returns
a generic detail for operating-system and runtime errors. Full exceptions are
logged server-side.

### Consequences

- HTTP status codes and response shapes are unchanged.
- Clients no longer receive internal checkpoint paths or raw processing
  exception text from these failures.
- Operators can still inspect the server-side exception log.
- Invalid-upload validation details remain client-visible because they are
  user-correctable input errors.

### Verification

API tests inject fake local paths into model and filesystem errors and assert
that responses contain only the generic error detail. Full backend and
frontend/EXIF regression results are recorded in the validation report.

## TD-012 — Use fast Deflate for depth diagnostics archives

**Date:** 2026-11-27
**Status:** Implemented; request-level effect inconclusive

### Context

The diagnostics archive contains twelve NumPy depth arrays and a JSON manifest. The prior default Deflate level 6 spent measurable time compressing these already-generated arrays.

### Decision

Use ZIP Deflate level 1 in the internal archive writer. Keep the archive format, member names, response schema, and depth array bytes unchanged. The writer's compression-level argument is private and does not change the API.

### Evidence and consequences

The reproducible seven-run compression benchmark measured a 1.614 s median for level 1 versus 2.022 s for level 6 (20.2% lower compression-stage median) and a 0.59% median archive-size increase. Every decompressed member matched the source SHA-256. Stored ZIP was faster but 22.5% larger than level 6. Paired full-request timings were too variable to demonstrate a request-level speedup, so this decision is limited to the measured archive-building component. It modestly favors response generation time over archive size.

### Verification

`backend/tests/bench_diagnostics_compression.py` implements the interleaved benchmark and byte checks. Existing API tests verify archive structure and array preservation; current full-suite results are in `docs/testing/validation-report.md`.

## TD-013 — Serialize cold model initialization and shared YOLO prediction

**Date:** 2026-11-28
**Status:** Implemented; focused concurrency tests passed

### Context

`functools.lru_cache` protects its cache data structures but can execute the wrapped loader more than once when simultaneous cold calls miss the cache. Duplicate Depth Anything V2 initialization can allocate duplicate model memory. YOLO also lazily constructs a shared predictor on its first call, so simultaneous first requests could race while installing that predictor.

### Decision

Wrap the expensive YOLO and Depth Anything V2 model caches with a single-flight lock. Calls that arrive during a cold load wait for the first load and then receive the cached model. Serialize calls through the shared YOLO model while its predictor is selected and invoked. The cache retains `cache_info` and `cache_clear` for status reporting and tests.

### Consequences and limitations

- Concurrent cold requests no longer trigger overlapping loads for these cached models.
- YOLO calls through this application-level model instance are serialized. The inference package also serializes its established predictor; the application lock covers the model's lazy predictor setup.
- Warmed depth inference remains concurrent. CPU/GPU outputs and public API behavior are unchanged.
- Focused tests cover the cache and shared YOLO invocation. Subsequent host checks ran CPU-only inference and CUDA concurrency batches of two and four successfully; see the reconstruction-quality report for results. Docker runtime remains unverified because the daemon is unavailable.

### Verification

`backend/tests/test_model_cache.py` and `backend/tests/test_yolo_threading.py` passed: **3 passed**. `compileall` passed. The full backend/frontend/EXIF suite passed after this change: **796 passed, 1 existing warning**. Post-lock CPU and CUDA model-backed runs also succeeded; Docker runtime validation remains unavailable.
