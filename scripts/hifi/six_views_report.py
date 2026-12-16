"""0B report: per-face size, detections and depth-edge sharpness, standard vs HiFi.

    python scripts/hifi/six_views_report.py panoramas_8k/church_meeting_room.jpg jado.jpg ...
Writes docs/hifi/six_views/<image>/{before,after}_<face>.jpg and report.json.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from app.api.routes import _analyze_views  # noqa: E402
from app.core.config import OUTPUTS_3D_DIR  # noqa: E402
from app.hifi.service import analyse  # noqa: E402
from app.hifi.views import edge_sharpness  # noqa: E402
from app.vision.panorama_projection import project_equirectangular  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def save_b64(b64: str, path: Path, max_side: int = 900) -> None:
    import io
    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    im.thumbnail((max_side, max_side))
    im.save(path, quality=88)


def main() -> None:
    report = {}
    for arg in sys.argv[1:]:
        path = ROOT / arg
        out = ROOT / "docs" / "hifi" / "six_views" / path.stem
        out.mkdir(parents=True, exist_ok=True)
        img = Image.open(path).convert("RGB")
        faces_std, depth_std = _analyze_views(project_equirectangular(img))
        created: list[Path] = []
        hifi = analyse(np.asarray(img), path.name, OUTPUTS_3D_DIR, 2.6, "room", "high", created)
        rep = {}
        for f_std, f_new in zip(faces_std, hifi["faces"]):
            d = f_std.direction
            save_b64(f_std.annotated_image_base64, out / f"before_{d}.jpg")
            save_b64(f_new["annotated_image_base64"], out / f"after_{d}.jpg")
            save_b64(f_std.depth_image_base64, out / f"before_{d}_depth.jpg")
            save_b64(f_new["depth_image_base64"], out / f"after_{d}_depth.jpg")
            rep[d] = {
                "before": {"size": f_std.width, "detections": len(f_std.detections),
                           "labels": sorted(x.label for x in f_std.detections),
                           "depth_range_m": [f_std.min_depth_m, f_std.max_depth_m],
                           "depth_edge_sharpness": edge_sharpness(depth_std[d], None)},
                "after": {"size": f_new["width"], "detections": len(f_new["detections"]),
                          "labels": sorted(x["label"] for x in f_new["detections"]),
                          "depth_range_m": [f_new["min_depth_m"], f_new["max_depth_m"]],
                          "depth_edge_sharpness": edge_sharpness(hifi["_face_depths"][d])},
            }
        report[path.stem] = rep
        (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
        print(path.stem, {d: (r["before"]["detections"], r["after"]["detections"], r["after"]["size"]) for d, r in rep.items()}, flush=True)
    (ROOT / "docs" / "hifi" / "six_views" / "report_all.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
