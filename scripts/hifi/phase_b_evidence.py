"""Phase B evidence: coverage detection, gravity estimate and old-vs-new Down/Front faces."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from app.hifi.inputs import prepare  # noqa: E402
from app.hifi.projection import cube_view, render_view  # noqa: E402
from app.vision.panorama_projection import project_equirectangular  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT = ROOT / "docs" / "hifi" / "phaseB"


def main(paths: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for p in paths:
        path = ROOT / p
        rgb = np.asarray(Image.open(path).convert("RGB"))
        pano = prepare(rgb)
        report[path.stem] = {**pano.info, "warnings": pano.warnings}
        if path.stem in ("jado", "church_meeting_room"):
            old = project_equirectangular(Image.fromarray(rgb))
            for face in ("down", "front"):
                new, observed = render_view(rgb, pano.coverage, cube_view(face, 512))
                a = np.asarray(old[face])
                b = new.copy()
                b[~observed] = (235, 235, 240)
                canvas = np.concatenate((a, np.full((512, 12, 3), 255, np.uint8), b), 1)
                cv2.putText(canvas, "before (stretched to 180 deg)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(canvas, f"after ({pano.coverage.v_fov_deg:.1f} deg, unobserved grey)", (534, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                Image.fromarray(canvas).save(OUT / f"{path.stem}_{face}_before_after.jpg", quality=90)
        print(path.stem, json.dumps(report[path.stem]["gravity"]))
    (OUT / "inputs_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
