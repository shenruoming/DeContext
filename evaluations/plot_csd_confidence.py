# Used generative AI to help implement this
"""Dot-and-whisker plots of csd_confidence.py's confidence intervals.

  csd_confidence_differences.png  paired CSD difference from the original DeContext attack
                                  (single0-25 / top 100%), one row per other attack. Left of 0 =
                                  less style similarity than DeContext = stronger protection.
                                  Filled dot: the interval excludes 0. Hollow dot: it includes 0.
  csd_confidence_means.png        mean CSD of clean and every attack; dashed line = clean mean.
                                  Do not compare attacks by whether these intervals overlap: the
                                  attacks share images, so use the paired differences.

Reads csd_confidence.csv and csd_confidence_differences.csv from --results_dir and writes the
figures there. Run csd_confidence.py first.

Usage: python evaluations/plot_csd_confidence.py [--results_dir evaluations/csd_results_final]
"""
import argparse
import os

import pandas as pd
from matplotlib.lines import Line2D

from csd_confidence import DECONTEXT
from final_set import conditions
from plot_csd import TEXT_DARK, TEXT_MUTED, plt

DOT = "#2370cd"
GROUP_GAP = 0.6  # extra space between block ranges, in rows


def layout(labels):
    """[(condition, row label, y)] for the given conditions, in final_set order, grouped by blocks."""
    rows, y, previous = [], 0.0, None
    for label, _, layers, pct in conditions():
        if label not in labels:
            continue
        if rows:
            y += 1 + (GROUP_GAP if layers != previous else 0)
        previous = layers
        name = "clean (no attack)" if label == "clean" else f"blocks {layers}, top {pct}%"
        if label == DECONTEXT:
            name += " (DeContext)"
        rows.append((label, name, y))
    return rows


def dot_plot(table, value, number_format, reference, dashed, title, xlabel, path, filled=None):
    """One row per condition: dot at `value`, line from ci_low to ci_high, numbers on the right."""
    table = table.set_index("condition")
    rows = layout(set(table.index))
    bottom = rows[-1][2]

    fig, ax = plt.subplots(figsize=(7.6, 0.3 * bottom + 1.8))
    ax.axvline(reference, color=TEXT_MUTED, linewidth=1, linestyle="--" if dashed else "-", zorder=1)
    for label, _, y in rows:
        r = table.loc[label]
        solid = filled is None or bool(r[filled])
        ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=DOT, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot(r[value], y, marker="o", markersize=7, color=DOT, markeredgewidth=1.5,
                markerfacecolor=DOT if solid else "white", zorder=3)
        mean, low, high = (format(r[c], number_format) for c in (value, "ci_low", "ci_high"))
        ax.text(1.02, y, f"{mean}  [{low}, {high}]", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8, color=TEXT_DARK)

    ax.set_ylim(bottom + 0.7, -0.7)
    ax.set_yticks([y for *_, y in rows])
    ax.set_yticklabels([name for _, name, _ in rows], fontsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT_MUTED)
    ax.tick_params(axis="x", labelsize=8, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=9, loc="left", color=TEXT_DARK)

    if filled is not None:
        handles = [Line2D([], [], color=DOT, marker="o", markersize=7, markeredgewidth=1.5, linewidth=2,
                          markerfacecolor=face, label=text)
                   for face, text in ((DOT, "interval excludes 0"), ("white", "interval includes 0"))]
        fig.legend(handles=handles, loc="lower right", fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="evaluations/csd_results_final")
    parser.add_argument("--confidence", type=float, default=0.95,
                        help="level named in the titles; must match the one given to csd_confidence.py")
    args = parser.parse_args()
    level = f"{args.confidence:.0%} CI"

    differences = pd.read_csv(os.path.join(args.results_dir, "csd_confidence_differences.csv"))
    differences = differences[differences["baseline"] == DECONTEXT]
    n = int(differences["n_images"].iloc[0])
    dot_plot(differences, "mean_diff", "+.3f", reference=0, dashed=False,
             title=f"CSD difference from DeContext, paired by image ({level}, n={n} images)",
             xlabel="CSD difference (left of 0 = stronger protection than DeContext)",
             path=os.path.join(args.results_dir, "csd_confidence_differences.png"),
             filled="excludes_zero")

    means = pd.read_csv(os.path.join(args.results_dir, "csd_confidence.csv"))
    n = int(means["n_images"].iloc[0])
    clean_mean = means.loc[means["condition"] == "clean", "mean_csd"].iloc[0]
    dot_plot(means, "mean_csd", ".3f", reference=clean_mean, dashed=True,
             title=f"Mean CSD to the clean reference ({level}, n={n} images)",
             xlabel="Mean CSD (dashed line = clean; lower = less style similarity)",
             path=os.path.join(args.results_dir, "csd_confidence_means.png"))
