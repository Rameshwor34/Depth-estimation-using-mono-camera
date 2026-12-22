"""Summarize paired, same-scene CSVs and bootstrap treatment differences."""
import csv
import sys

import numpy as np


def main(path):
    groups = {}
    with open(path, encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            group = groups.setdefault(row["method"], {})
            if row["id"] in group:
                raise ValueError("Duplicate scene")
            group[row["id"]] = row
    baseline = groups["ours"]
    for method, rows in groups.items():
        if rows.keys() != baseline.keys():
            raise ValueError("Scene mismatch")
        print(method, len(rows))
        for key in ("abs_rel", "abs_rel_area", "edge_f1", "unaligned_abs_rel"):
            values = np.array([float(rows[i][key]) for i in sorted(rows)])
            diff = values - [float(baseline[i][key]) for i in sorted(rows)]
            means = np.random.default_rng(42).choice(diff, (10000, len(diff))).mean(1)
            print(key, round(values.mean(), 7), "delta", round(diff.mean(), 7),
                  "CI", np.percentile(means, [2.5, 97.5]),
                  "wins", int((diff > 0 if key == "edge_f1" else diff < 0).sum()))


if __name__ == "__main__":
    main(sys.argv[1])
