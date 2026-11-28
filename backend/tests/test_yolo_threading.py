"""Concurrent callers must not race YOLO's shared lazy predictor."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app.vision import yolo


class FakeBoxes:
    xyxy = np.empty((0, 4), dtype=np.float32)
    conf = np.empty((0,), dtype=np.float32)
    cls = np.empty((0,), dtype=np.float32)


class FakeResult:
    names = {}
    boxes = FakeBoxes()

    @staticmethod
    def plot():
        return np.zeros((4, 4, 3), dtype=np.uint8)


class ConcurrentModel:
    def __init__(self):
        self.lock = Lock()
        self.active = 0
        self.maximum_active = 0

    def __call__(self, image, *, verbose):
        assert verbose is False
        with self.lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        return [FakeResult()]


def test_yolo_get_model_loads_once_for_overlapping_cold_calls(
    monkeypatch, tmp_path
):
    weights = tmp_path / "yolo.pt"
    weights.write_bytes(b"fake weights")
    callers = 6
    barrier = Barrier(callers)
    call_lock = Lock()
    load_calls = 0
    model = object()

    def load_model(path):
        nonlocal load_calls
        assert path == str(weights)
        with call_lock:
            load_calls += 1
        time.sleep(0.03)
        return model

    monkeypatch.setenv("YOLO_MODEL", str(weights))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=load_model))
    yolo.get_model.cache_clear()

    def caller():
        barrier.wait(timeout=2)
        return yolo.get_model()

    try:
        with ThreadPoolExecutor(max_workers=callers) as executor:
            results = list(executor.map(lambda _: caller(), range(callers)))
        assert load_calls == 1
        assert all(result is model for result in results)
    finally:
        yolo.get_model.cache_clear()


def test_detect_image_serializes_calls_to_shared_model(monkeypatch):
    model = ConcurrentModel()
    monkeypatch.setattr(yolo, "get_model", lambda: model)
    images = [Image.new("RGB", (4, 4), color=(index, 20, 30)) for index in range(6)]

    with ThreadPoolExecutor(max_workers=len(images)) as executor:
        results = list(executor.map(yolo.detect_image, images))

    assert model.maximum_active == 1
    assert all(detections == [] for _, detections in results)
    assert all(encoded for encoded, _ in results)
