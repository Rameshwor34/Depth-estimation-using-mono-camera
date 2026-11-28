"""Thread-safe single-flight wrappers for expensive lazy model loading."""

from __future__ import annotations

from functools import lru_cache, wraps
from threading import RLock
from typing import Callable, ParamSpec, TypeVar, cast

P = ParamSpec("P")
R = TypeVar("R")


def singleflight_lru_cache(
    maxsize: int = 1,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Serialize cold cache misses so concurrent callers share one load.

    `functools.lru_cache` keeps cache state coherent across threads, but it may
    call the wrapped function more than once when identical cold calls overlap.
    The outer reentrant lock makes an expensive model initialization single-
    flight while retaining the usual cache inspection/clear hooks.
    """

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        cached = lru_cache(maxsize=maxsize)(function)
        lock = RLock()

        @wraps(function)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with lock:
                return cached(*args, **kwargs)

        def cache_clear() -> None:
            with lock:
                cached.cache_clear()

        def cache_info():
            with lock:
                return cached.cache_info()

        setattr(wrapper, "cache_clear", cache_clear)
        setattr(wrapper, "cache_info", cache_info)
        return cast(Callable[P, R], wrapper)

    return decorate
