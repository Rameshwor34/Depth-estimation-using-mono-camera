"""Ordered fan-out of independent per-face NumPy work over a bounded thread pool.

NumPy releases the GIL inside large array operations, so the six cube faces can
be processed concurrently. Each face runs exactly the same operations as in a
sequential loop and results come back in input order, so outputs are identical.

DEPTHROOM_FACE_WORKERS: positive integer; 1 disables threading.
Default: min(6, cpu_count).
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_THREAD_PREFIX = "depthroom-face"


def _worker_count() -> int:
    raw = os.getenv("DEPTHROOM_FACE_WORKERS", "").strip()
    if raw:
        try:
            workers = int(raw)
        except ValueError as exc:
            raise ValueError("DEPTHROOM_FACE_WORKERS must be a positive integer") from exc
        if workers < 1:
            raise ValueError("DEPTHROOM_FACE_WORKERS must be a positive integer")
        return workers
    return max(1, min(6, os.cpu_count() or 1))


@lru_cache(maxsize=None)
def _executor(workers: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix=_THREAD_PREFIX)


def map_ordered(fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """Apply ``fn`` to every item and return the results in input order.

    Every task finishes before this returns or raises, so callers can clean up
    shared resources (temporary directories) without racing a straggler. The
    first exception in input order is re-raised. Calls made from inside a pool
    worker run sequentially, so nested use can never deadlock the pool.
    """
    batch = list(items)
    pool_size = _worker_count()
    in_worker = threading.current_thread().name.startswith(_THREAD_PREFIX)
    if pool_size < 2 or len(batch) < 2 or in_worker:
        return [fn(item) for item in batch]

    pool = _executor(pool_size)
    futures = [pool.submit(fn, item) for item in batch]
    results: list[R] = []
    first_error: BaseException | None = None
    for future in futures:
        try:
            results.append(future.result())
        except BaseException as exc:  # noqa: BLE001 - re-raised below, in input order
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error
    return results