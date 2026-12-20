from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch
from PIL import Image
from app.vision import zoedepth, depth_anything_v2 as dav2

def test_dav2_nonpositive(monkeypatch):
    monkeypatch.setattr(dav2, "get_model", lambda: (SimpleNamespace(infer_image=lambda a: np.zeros(a.shape[:2])), "cpu"))
    with pytest.raises(RuntimeError, match="nonpositive"):
        dav2.estimate_depth(Image.new("RGB", (3, 2)))

@pytest.mark.parametrize("value", [2.0, -1.0])
def test_zoe_preserves_singleton_height_and_rejects_nonpositive(monkeypatch, value):
    processor = SimpleNamespace(post_process_depth_estimation=lambda *a, **k: [{"predicted_depth": torch.full((1, 1, 3), value)}])
    class Processor:
        post_process_depth_estimation = processor.post_process_depth_estimation
        def __call__(self, **kwargs):
            return {}
    monkeypatch.setattr(zoedepth, "get_model", lambda: (Processor(), lambda **kw: {}, torch.device("cpu")))
    img = Image.new("RGB", (3, 1))
    if value < 0:
        with pytest.raises(RuntimeError, match="nonpositive"):
            zoedepth.estimate_depth(img)
    else:
        assert zoedepth.estimate_depth(img).shape == (1, 3)

from app.hifi import depth_models as dm

def test_moge_no_supported_measurements():
    depth = np.ones((4, 4), np.float32)
    with pytest.raises(RuntimeError, match="no valid"):
        dm._validated_moge_depth(depth, np.zeros_like(depth, dtype=bool))
    with pytest.raises(RuntimeError, match="no valid"):
        dm._validated_moge_depth(depth * np.nan, None)

def test_moge_inpaint_cannot_introduce_nonpositive(monkeypatch):
    import cv2
    monkeypatch.setattr(cv2, "inpaint", lambda depth, *args: np.full_like(depth, -1.0))
    depth = np.full((4, 4), 2.0, np.float32)
    depth[0, 0] = np.nan
    assert np.all(dm._validated_moge_depth(depth, None) == 2.0)

def test_dap_invalid_samples_stay_unknown(monkeypatch):
    pred = torch.ones((1, 1, 512, 1024), dtype=torch.float32)
    pred[..., 0, 0] = float("inf")
    monkeypatch.setattr(dm, "_dap_model", lambda: (lambda x: {"pred_depth": pred}, torch.device("cpu")))
    coverage = SimpleNamespace(lat_top=math.pi / 2, lat_bottom=-math.pi / 2)
    result = dm.dap_range_erp(np.zeros((2, 4, 3), np.uint8), coverage)
    assert np.isnan(result[0, 0])
    assert result[0, 1] == 100
    pred.fill_(float("inf"))
    with pytest.raises(RuntimeError, match="no valid"):
        dm.dap_range_erp(np.zeros((2, 4, 3), np.uint8), coverage)

def test_moge_honors_forced_cpu(monkeypatch):
    import sys
    from app.vision.device import get_device
    device = []
    class FakeModel:
        def to(self, d):
            device.append(d.type)
            return self
        def eval(self):
            return self
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("DEPTHROOM_DEVICE", "cpu")
    monkeypatch.setitem(sys.modules, "moge.model.v2", SimpleNamespace(MoGeModel=SimpleNamespace(from_pretrained=lambda *a: FakeModel())))
    dm._moge2.cache_clear()
    get_device.cache_clear()
    try:
        assert dm._moge2("mock")[1].type == "cpu"
        assert device == ["cpu"]
    finally:
        dm._moge2.cache_clear()
        get_device.cache_clear()

def test_dap_honors_configured_cpu_without_download(monkeypatch, tmp_path):
    import sys
    from types import ModuleType
    from app.vision.device import get_device

    devices = []
    loaded = []
    class FakeModel:
        def state_dict(self):
            return {"weight": torch.ones(1)}
        def load_state_dict(self, state, strict):
            loaded.append(state)
        def to(self, device):
            devices.append(device.type)
            return self
        def eval(self):
            return self

    def unexpected_download(*args, **kwargs):
        raise AssertionError("forced CPU setup must use local mocked inputs")

    root = tmp_path / "fake_dap"
    (root / "config").mkdir(parents=True)
    (root / "config" / "infer.yaml").write_text("model: fake", encoding="utf-8")
    (root / "model.pth").touch()
    (root / "depth_anything_utils.py").touch()
    monkeypatch.setattr(dm, "_dap_dir", lambda: root)
    monkeypatch.setattr(sys, "path", list(sys.path))
    networks = ModuleType("networks")
    networks.__path__ = []
    networks.dap = ModuleType("networks.dap")
    monkeypatch.setitem(sys.modules, "networks", networks)
    monkeypatch.setitem(sys.modules, "networks.dap", networks.dap)
    monkeypatch.setitem(sys.modules, "networks.models", SimpleNamespace(make=lambda _: FakeModel()))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=unexpected_download))
    monkeypatch.setattr(torch, "load", lambda *a, **k: {"weight": torch.ones(1)})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("DEPTHROOM_DEVICE", "cpu")
    dm._dap_model.cache_clear()
    get_device.cache_clear()
    try:
        assert dm._dap_model()[1].type == "cpu"
        assert devices == ["cpu"]
        assert len(loaded) == 1
    finally:
        dm._dap_model.cache_clear()
        get_device.cache_clear()
