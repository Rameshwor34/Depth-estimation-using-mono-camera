"""Run as python -m scripts.adaptive_eval DATA_ROOT RESULTS_DIR > scores.csv."""
import argparse
import csv
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from app.hifi.adaptive import adaptive_range, boundary_fusion
from .depth_metrics import evaluate, DepthEvalConfig, valid_mask
from .erp import resize_range


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--boundary-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["id", "method", "abs_rel", "abs_rel_area", "edge_f1", "unaligned_abs_rel", "valid_px", "refine_s"])
    with (args.results / "dap/per_sample.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = row["id"]
            source = args.data / name
            rgb = cv2.cvtColor(cv2.imread(str(source)), cv2.COLOR_BGR2RGB)
            gt = cv2.imread(str(source.with_name("depth.png")), -1).astype(np.float32) * .001
            key = name.replace("/", "__").replace(".png", ".npz")
            for method in ("dap", "ours", "adaptive", "boundary"):
                seconds = ""
                if args.boundary_only and method == "adaptive":
                    continue
                if method == "boundary":
                    start = time.perf_counter()
                    pred = boundary_fusion(prior, local)
                    seconds = time.perf_counter() - start
                elif method == "adaptive":
                    start = time.perf_counter()
                    pred, _ = adaptive_range(1 / prior, rgb, 1536, 768)
                    seconds = time.perf_counter() - start
                else:
                    with np.load(args.results / method / "preds" / key) as archive:
                        pred = archive["range"]
                    if method == "dap":
                        prior = pred
                    else:
                        local = pred
                if args.boundary_only and method != "boundary":
                    continue
                m = evaluate(pred, gt)
                r = resize_range(pred, *gt.shape)
                mask = valid_mask(gt, r, DepthEvalConfig())
                raw = np.mean(abs(r[mask].astype(float) / gt[mask] - 1))
                writer.writerow([name, method, m["abs_rel"], m["abs_rel_area"], m["edge_f1"],
                                 raw, m["valid_px"], seconds])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
