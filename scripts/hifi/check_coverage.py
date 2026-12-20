"""Check angular mesh coverage on saved full-sphere radial depth maps."""
from pathlib import Path
import argparse
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from app.hifi.mesh import build_sphere_mesh, cut_discontinuities
from app.hifi.objects import background_layer, observed_cover
from app.hifi.sphere import ErpCoverage


def uncovered(path):
    depth = np.load(path, allow_pickle=False)
    if depth.ndim != 2 or depth.shape[1] != 2 * depth.shape[0]:
        raise ValueError(f"{path} must be a 2:1 range map")
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError(f"{path} needs finite positive depths")
    width, height = 512, 256
    cov = ErpCoverage(width, height)
    r = cv2.resize(depth.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
    mesh = build_sphere_mesh(r, cov)
    keep, _ = cut_discontinuities(mesh)
    cover = observed_cover(mesh.uv, mesh.triangles[keep], width * 4, height * 4)
    # RGB influences the fill texture only. This test checks triangle support.
    dummy = np.zeros((height, width, 3), np.uint8)
    bg, _, _ = background_layer(r, dummy, cov, cover=cover, tex_width=width * 4)
    layer = build_sphere_mesh(bg, cov)
    v = layer.uv[layer.triangles, 1]
    faces = layer.triangles[((v > 0) & (v < 1)).all(1)]
    cover |= observed_cover(layer.uv, faces, width * 4, height * 4)
    # Exclude one depth row per pole where UV fans are ambiguous.
    return int(np.count_nonzero(~cover[4:-4]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path, nargs="+")
    for path in parser.parse_args().maps:
        print(path.name, uncovered(path))
