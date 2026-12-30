"""Paired scene bootstrap for the live depth benchmark. No pixel resampling."""
import argparse
import csv
from pathlib import Path

import numpy as np


METRICS = ("edge_f1", "edge_f1_1px", "edge_precision", "edge_recall",
           "abs_rel", "area_abs_rel", "raw_abs_rel")


def summarize(rows, draws=20000, seed=42):
    scenes = {}
    for row in rows:
        method = row["method"]
        if method not in ("hybrid", "detail", "fine"):
            continue
        group = scenes.setdefault(row["scene"], {})
        if method in group:
            raise ValueError("Duplicate scene and method")
        group[method] = row
    if len(scenes) < 2:
        raise ValueError("Need at least two paired scenes")
    for group in scenes.values():
        if set(group) != {"hybrid", "detail", "fine"}:
            raise ValueError("Incomplete scene")
        if len({int(r["valid_px"]) for r in group.values()}) != 1:
            raise ValueError("Different valid pixel counts")
    n = len(scenes)
    indices = np.random.default_rng(seed).integers(n, size=(draws, n))
    for metric in METRICS:
        def values(method):
            a = np.array([float(scenes[s][method][metric]) for s in sorted(scenes)])
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite metric")
            return a

        fine = values("fine")
        for baseline in ("hybrid", "detail"):
            base = values(baseline)
            delta = fine - base
            lo, hi = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
            wins = delta > 0 if metric.startswith("edge") else delta < 0
            yield dict(metric=metric, baseline=baseline, scenes=n, wins=int(wins.sum()),
                       baseline_mean=base.mean(), fine_mean=fine.mean(), difference=delta.mean(),
                       low_95=lo, high_95=hi)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.scores.open(encoding="utf-8-sig") as source:
        rows = list(summarize(csv.DictReader(source)))
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
