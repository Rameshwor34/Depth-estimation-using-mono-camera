"""Locate area-weighted depth errors using one median alignment per panorama."""
import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

from app.hifi.adaptive import adaptive_range, boundary_fusion
from .depth_metrics import DepthEvalConfig, align, valid_mask
from .erp import resize_range


def bands(gt, predictions):
    cfg = DepthEvalConfig()
    h, w = gt.shape
    lat = 90 - (np.arange(h) + .5) * (180 / h)
    weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], gt.shape)
    fields = {name: resize_range(field, h, w) for name, field in predictions.items()}
    mask = np.logical_and.reduce([valid_mask(gt, p, cfg) for p in fields.values()])
    total = weights[mask].sum()
    if not total:
        raise ValueError("No common valid pixels")
    for name, field in fields.items():
        aligned, _ = align(field, gt, mask, cfg.alignment)
        aligned = np.clip(aligned, cfg.min_depth, cfg.max_depth)
        for low in range(-90, 90, 30):
            valid = mask & ((lat >= low) & (lat < low + 30))[:, None]
            if not valid.any():
                continue
            wt = weights[valid]
            error = abs(aligned[valid].astype(float) / gt[valid] - 1)
            yield [name, low, int(valid.sum()), wt.sum() / total, np.average(error, weights=wt)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["id", "method", "latitude_min", "pixels", "area_share", "area_abs_rel"])
    with (args.results / "dap/per_sample.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = row["id"]
            path = (args.data / name).with_name("depth.png")
            gt = cv2.imread(str(path), -1)
            if gt is None:
                raise FileNotFoundError(path)
            key = name.replace("/", "__").replace(".png", ".npz")
            fields = {}
            for method in ("dap", "ours"):
                with np.load(args.results / method / "preds" / key) as archive:
                    fields[method] = archive["range"]
            rgb = cv2.cvtColor(cv2.imread(str(args.data / name)), cv2.COLOR_BGR2RGB)
            fields["adaptive"], _ = adaptive_range(1 / fields["dap"], rgb, 1536, 768)
            fields["boundary"] = boundary_fusion(fields["dap"], fields["ours"])
            for values in bands(gt.astype(np.float32) * .001, fields):
                writer.writerow([name, *values])


if __name__ == "__main__":
    main()
