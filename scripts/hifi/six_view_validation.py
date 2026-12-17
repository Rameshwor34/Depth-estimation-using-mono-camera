"""Six-view geometry validation on analytic scenes (CPU only, no model).

Writes docs/hifi/six_views/validation_synthetic.json: one record per metric,
{metric, value, n, input_manifest, command, git_sha, artifact_path}.

    python scripts/hifi/six_view_validation.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.hifi.six_view_check import (  # noqa: E402
    BoxRoom, CylinderRoom, SphereRoom, erp_round_trip_error, face_depths, handedness, pair_disagreement, summarize,
)
from app.vision.pointcloud import align_depth_maps  # noqa: E402

SCALE = {"front": 1.25, "right": 0.8, "back": 1.1, "left": 0.9, "up": 1.3, "down": 0.75}
FACE = 96


def main() -> int:
    np.random.seed(0)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = ROOT / "docs" / "hifi" / "six_views" / "validation_synthetic.json"
    cmd = "python scripts/hifi/six_view_validation.py"
    records = []

    def rec(metric, value, n, manifest, detail=None):
        records.append({"metric": metric, "value": value, "n": n, "input_manifest": manifest, "command": cmd,
                        "git_sha": sha, "artifact_path": str(out.relative_to(ROOT)).replace("\\", "/"),
                        **({"detail": detail} if detail else {})})

    rec("face_handedness_right_x_up_dot_forward", handedness(), 6, "CUBE_BASES (backend/app/hifi/projection.py)")
    rt = erp_round_trip_error(512, 256)
    rec("erp_cube_erp_round_trip_px_coslat_weighted", rt, 512 * 256, "analytic unit-direction field 512x256")
    for scene in (BoxRoom(), SphereRoom(), CylinderRoom()):
        name = type(scene).__name__
        manifest = f"analytic {scene!r} face={FACE}px seed=1"
        exact = pair_disagreement(face_depths(scene, FACE))
        rec(f"{name}.exact.edge_rel_disagreement", summarize(exact), 12 * 256, manifest, exact)
        bad = face_depths(scene, FACE, scale=SCALE, noise=0.005, seed=1)
        before = pair_disagreement(bad)
        rec(f"{name}.scaled_noisy.before_alignment", summarize(before), 12 * 256, manifest + f" scale={SCALE} noise=0.005", before)
        for label, kw in (("legacy_default", {}), ("legacy_damped100_stride1", {"stride": 1, "gradient_damping": 100.0})):
            try:
                al, _ = align_depth_maps({k: v.astype(np.float32) for k, v in bad.items()}, **kw)
            except ValueError as exc:
                rec(f"{name}.scaled_noisy.after_{label}", {"error": str(exc)}, 0, manifest)
                continue
            after = pair_disagreement({k: np.asarray(v, float) for k, v in al.items()})
            rec(f"{name}.scaled_noisy.after_{label}", summarize(after), 12 * 256, manifest, after)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2), encoding="utf-8")
    for r in records:
        v = r["value"]
        print(r["metric"], json.dumps(v if not isinstance(v, dict) else {k: (round(x, 5) if isinstance(x, float) else x) for k, x in v.items()}))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
