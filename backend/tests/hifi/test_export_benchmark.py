"""The full-resolution evaluator must not accept a substituted depth model."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.adaptive_eval import export


@pytest.mark.parametrize("fallback,invoke", [(True, True), (False, False), (False, True)])
def test_export_requires_live_hybrid(monkeypatch, tmp_path, fallback, invoke, capsys):
    monkeypatch.setattr(sys, "argv", ["export", "sample.jpg", str(tmp_path), "hybrid"])
    monkeypatch.setenv("DEPTHROOM_GLOBAL_MODEL", "cube")
    monkeypatch.setattr(export.cv2, "imread", lambda path: np.zeros((4, 8, 3), np.uint8))
    monkeypatch.setattr(export.depth_models, "release", lambda: None)
    monkeypatch.setattr(export.depth_models, "moge2_fn", lambda fov: lambda rgb: rgb[..., 0])
    monkeypatch.setattr(export, "read_glb_json", lambda path: {"nodes": [{"name": "observed"}]})

    def run(rgb, output, name, **kwargs):
        assert export.os.environ["DEPTHROOM_GLOBAL_MODEL"] == "dap"
        if invoke:
            kwargs["depth_fn"](rgb)
        path = output / "sample.glb"
        path.write_bytes(b"test")
        depth = {"mode": name, "global_prior": {"model": "cube" if fallback else "dap"}}
        return SimpleNamespace(glb_path=path, stats={"depth": depth, "mesh": {"kept_triangles": 1}},
                               timings={}, range_erp=np.ones((4, 8)))

    monkeypatch.setattr(export, "run_hifi", run)
    if fallback or not invoke:
        with pytest.raises(RuntimeError, match="fallback" if fallback else "No tangent"):
            export.main()
    else:
        export.main()
        assert export.json.loads(capsys.readouterr().out)["tangent_calls"] == 1
