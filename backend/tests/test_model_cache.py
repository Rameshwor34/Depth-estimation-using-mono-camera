"""Single-flight model loading prevents duplicate cold initialization."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
import time

from app.vision.model_cache import singleflight_lru_cache


def test_singleflight_lru_cache_loads_once_for_overlapping_cold_calls():
    callers = 6
    barrier = Barrier(callers)
    counter_lock = Lock()
    load_count = 0

    @singleflight_lru_cache(maxsize=1)
    def load_model():
        nonlocal load_count
        with counter_lock:
            load_count += 1
        time.sleep(0.03)
        return object()

    def caller():
        barrier.wait(timeout=2)
        return load_model()

    with ThreadPoolExecutor(max_workers=callers) as executor:
        results = list(executor.map(lambda _: caller(), range(callers)))

    assert load_count == 1
    assert all(model is results[0] for model in results)
    assert load_model.cache_info().misses == 1
    assert load_model.cache_info().hits == callers - 1

    load_model.cache_clear()
    assert load_model.cache_info().currsize == 0
