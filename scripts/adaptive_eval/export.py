"""Measure one full High panorama export in a fresh process. No API or detector."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from app.hifi import config, depth_models
from app.hifi.glb import read_glb_json
from app.hifi.pipeline import run_hifi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("adaptive", "boundary", "hybrid", "anchored", "detail", "fine", "fused"))
    args = parser.parse_args()
    rgb = cv2.imread(str(args.image))
    if rgb is None:
        parser.error(f"Could not decode {args.image}")
    cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB, dst=rgb)
    # An injected predictor normally selects the cube prior. Pin both adapters
    # and allow no silent substitution if the requested model is unavailable.
    os.environ["DEPTHROOM_GLOBAL_MODEL"] = "dap"
    predictor = None
    calls = 0

    def tangent(image):
        nonlocal predictor, calls
        if predictor is None:
            depth_models._dap_model.cache_clear()
            depth_models.release()
            predictor = depth_models.moge2_fn(config.SETTINGS["high"].tangent_fov_deg)
        calls += 1
        return predictor(image)

    start = perf_counter()
    result = run_hifi(rgb, args.output, args.mode, quality="high",
                      depth_mode=args.mode, depth_fn=tangent, write_ply=False)
    elapsed = perf_counter() - start
    doc = read_glb_json(result.glb_path)
    depth = result.stats["depth"]
    if depth["mode"] != args.mode or depth["global_prior"]["model"] != "dap":
        raise RuntimeError(f"Unexpected fallback {depth}")
    if args.mode != "adaptive" and not calls:
        raise RuntimeError("No tangent predictions were made")
    print(json.dumps({
        "input_wh": list(rgb.shape[1::-1]), "global": depth["global_prior"]["model"],
        "tangent": "moge2" if calls else None, "tangent_calls": calls,
        "erp": depth.get("erp"),
        "mode": args.mode, "seconds": elapsed, "timings": result.timings,
        "layers": [n.get("name") for n in doc["nodes"]],
        "triangles": result.stats["mesh"]["kept_triangles"],
        "valid_fraction": float(np.isfinite(result.range_erp).mean()),
        "bytes": result.glb_path.stat().st_size,
    }))


if __name__ == "__main__":
    main()
