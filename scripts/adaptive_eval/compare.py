"""Small matched GLB benchmark with cached global predictions and live tangent inference."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np

from app.hifi import config, depth_models
from app.hifi.glb import read_glb_json
from app.hifi.pipeline import run_hifi
from .depth_metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--prepare", action="store_true",
                        help="Cache global DAP range on the three real panoramas and exit")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--hybrid-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    # An injected tangent model normally switches the global default to cube.
    # All methods here must instead consume the identical saved DAP field.
    import os
    os.environ["DEPTHROOM_GLOBAL_MODEL"] = "dap"
    cases = []
    for scene in ("billiard_hall", "church_meeting_room", "art_studio"):
        cases.append((scene, args.images / (scene + ".jpg"), args.cache / (scene + ".npy"), None))
    if args.prepare:
        from app.hifi.sphere import ErpCoverage
        args.cache.mkdir(parents=True, exist_ok=True)
        for scene, image, file, _ in cases:
            rgb = cv2.cvtColor(cv2.imread(str(image), cv2.IMREAD_REDUCED_COLOR_8),
                               cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != (512, 1024):
                raise ValueError(f"{scene} requires an 8192 by 4096 source")
            np.save(file, depth_models.dap_range_erp(rgb, ErpCoverage(1024, 512)))
        return
    with (args.results / "dap/per_sample.csv").open(encoding="utf-8-sig") as f:
        for row in list(csv.DictReader(f))[::20]:
            name = row["id"]
            image = args.data / name
            file = name.replace("/", "__").replace(".png", ".npz")
            cases.append((name.split("/")[1], image, args.results / "dap/preds" / file,
                          image.with_name("depth.png")))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["scene", "mode", "seconds", "depth_s", "views", "triangles", "bytes",
                     "finite_fraction", "abs_rel", "edge_f1"])
    mode_order = ["adaptive", "hybrid", "boundary"]
    preset = replace(config.SETTINGS["high"], geometry_width=768, depth_input_px=280,
                     target_triangles=375000, texture_tile_px=1024)
    tangent = depth_models.moge2_fn(preset.tangent_fov_deg)
    tangent(np.full((280, 280, 3), 128, dtype=np.uint8))
    for index, (scene, image, file, gt) in enumerate(cases[:args.stop]):
        if index < args.start:
            continue
        if gt is None:
            rgb = cv2.imread(str(image), cv2.IMREAD_REDUCED_COLOR_8)
            prior = np.load(file)
        else:
            rgb = cv2.imread(str(image))
            with np.load(file) as archive:
                prior = archive["range"]
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        assert rgb.shape[:2] == (512, 1024)
        offset = index % 3
        for mode in mode_order[offset:] + mode_order[:offset]:
            if args.hybrid_only and mode != "hybrid":
                continue
            with patch.dict(config.SETTINGS, high=preset), patch.object(
                    depth_models, "dap_range_erp", return_value=prior):
                start = time.perf_counter()
                result = run_hifi(rgb, args.cache / scene, mode, tangent, "high", mode, write_ply=False)
                elapsed = time.perf_counter() - start
            info = result.stats["depth"]
            assert info["mode"] == mode
            doc = read_glb_json(result.glb_path)
            assert doc["nodes"][0]["name"] == "observed"
            depth = result.range_erp
            m = evaluate(depth, cv2.imread(str(gt), -1).astype(np.float32) * .001) if gt else {}
            writer.writerow([scene, mode, round(elapsed, 4), result.timings["depth"], info["views"],
                             result.stats["mesh"]["kept_triangles"], result.glb_path.stat().st_size,
                             np.isfinite(depth).mean(), m.get("abs_rel", ""), m.get("edge_f1", "")])
            sys.stdout.flush()
            del result


if __name__ == "__main__":
    main()
