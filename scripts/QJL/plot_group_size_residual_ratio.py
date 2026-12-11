#!/usr/bin/env python3
"""Plot the no-alignment, base-only residual ratio by expert group size."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="PNG path; a PDF is saved alongside it")
    args = parser.parse_args()

    with args.summary.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["method"] == "none" and int(row["rank"]) == 0
                and int(row["group_size"]) > 1]
    if not rows:
        raise ValueError("No non-singleton, no-alignment rank-0 rows found")
    rows.sort(key=lambda row: int(row["group_size"]))
    groups = [int(row["group_size"]) for row in rows]
    ratios = [float(row["residual_norm_ratio"]) for row in rows]
    if len(set(groups)) != len(groups) or any(not 0 <= value <= 1.05 for value in ratios):
        raise ValueError("Unexpected group size or residual norm ratio")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 17, "axes.labelsize": 12})
    fig, ax = plt.subplots(figsize=(10.2, 6.3), facecolor="white")
    fig.subplots_adjust(left=.10, right=.97, top=.80, bottom=.17)
    x = range(len(rows))
    bars = ax.bar(x, ratios, width=.72, color="#4C78A8", edgecolor="none")
    ax.set_xticks(list(x), [str(group) for group in groups])
    ax.set_xlabel("Group size", labelpad=10)
    ax.set_ylabel("Residual norm ratio")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.09)
    ax.set_yticks([0, .25, .5, .75, 1.0])
    ax.grid(axis="y", color="#D9DEE3", linewidth=.9)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, ratio in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, ratio + .018,
                f"{ratio:.1%}", ha="center", va="bottom", fontsize=10,
                color="#283849")
    fig.text(.10, .95, "Residual norm ratio vs. group size",
             fontsize=19, weight="bold", ha="left", va="top")
    fig.text(.10, .89, "OLMoE  ·  No alignment  ·  Base only (residual rank 0)",
             fontsize=11, color="#566473", ha="left")
    fig.text(.10, .845,
             r"$\rho_i = \|W_i - S_{g(i)}\|_F / \|W_i\|_F$"
             "    ·    Lower is better",
             fontsize=11, color="#566473", ha="left")
    fig.text(.10, .065,
             "Mean across expert–projection rows for each group size; singleton groups excluded.",
             fontsize=9, color="#66727D", ha="left")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, facecolor="white")
    fig.savefig(args.output.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"Saved {args.output} and {args.output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
