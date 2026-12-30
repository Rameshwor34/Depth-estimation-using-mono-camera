"""Render paired scene changes from the fine-mode evaluation CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .paired_stats import summarize


def plot(rows, output):
    stats = {(r["metric"], r["baseline"]): r for r in summarize(rows)}
    values = {(r["scene"], r["method"]): r for r in rows}
    scenes = sorted({s for s, _ in values})
    y = np.arange(len(scenes))
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.7), sharey=True)
    fig.subplots_adjust(left=.12, right=.98, top=.79, bottom=.17, wspace=.18)
    fig.text(.035, .925, "Edge and depth changes by scene", weight="bold", size=18)
    fig.text(.035, .865, "Structured3D   /   Fine minus baseline    •    Bars show paired 95% bootstrap intervals for the mean.", size=10)
    for ax, (metric, baseline, title) in zip(axes, [
            ("edge_f1", "hybrid", "Edge F1 at 3 px"),
            ("edge_f1_1px", "hybrid", "Edge F1 at 1 px"),
            ("abs_rel", "detail", "Depth error (AbsRel)")]):
        change = np.array([float(values[s, "fine"][metric]) - float(values[s, baseline][metric])
                           for s in scenes])
        favorable = change < 0 if metric == "abs_rel" else change > 0
        colors = np.where(favorable, "#007966", "#b94427")
        ax.set_title(title + " vs " + baseline, fontsize=11, weight="bold", pad=12)
        ax.axvline(0, color="#586777", lw=1)
        ax.hlines(y, 0, change, color=colors, linewidth=1.5)
        ax.scatter(change, y, s=32, c=colors, zorder=3)
        row = stats[metric, baseline]
        ax.hlines(len(y)+.4, row["low_95"], row["high_95"], color="#162c49", linewidth=3)
        ax.scatter(row["difference"], len(y)+.4, marker="D", color="#162c49", zorder=4)
        ax.axhline(len(y)-.25, lw=.8, color="#acb5bf")
        ax.set_yticks([*y, len(y)+.4], [s.split("_")[-1] for s in scenes]+["Mean"])
        ax.tick_params(length=0, labelsize=9, pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e8edf0", zorder=0)
        ax.set_axisbelow(True)
        ax.locator_params(axis="x", nbins=4)
        ax.set_xlabel("Lower is better" if metric == "abs_rel" else "Higher is better", labelpad=10)
    axes[0].invert_yaxis()
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.scores.open(encoding="utf-8-sig") as source:
        plot(list(csv.DictReader(source)), args.output)
