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
