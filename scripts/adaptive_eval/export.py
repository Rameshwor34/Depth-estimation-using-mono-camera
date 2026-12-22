"""Measure one full High panorama export in a fresh process. No API or detector."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from app.hifi.glb import read_glb_json
from app.hifi.pipeline import run_hifi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("adaptive", "boundary", "hybrid", "fused"))
    args = parser.parse_args()
    rgb = cv2.cvtColor(cv2.imread(str(args.image)), cv2.COLOR_BGR2RGB)
    start = perf_counter()
    result = run_hifi(rgb, args.output, args.mode, quality="high",
                      depth_mode=args.mode, write_ply=False)
    elapsed = perf_counter() - start
    doc = read_glb_json(result.glb_path)
    depth = result.stats["depth"]
    if depth["mode"] != args.mode or depth["global_prior"]["model"] != "dap":
        raise RuntimeError(f"Unexpected fallback {depth}")
    print(json.dumps({
        "mode": args.mode, "seconds": elapsed, "timings": result.timings,
        "layers": [n.get("name") for n in doc["nodes"]],
        "triangles": result.stats["mesh"]["kept_triangles"],
        "valid_fraction": float(np.isfinite(result.range_erp).mean()),
        "bytes": result.glb_path.stat().st_size,
    }))


if __name__ == "__main__":
    main()
