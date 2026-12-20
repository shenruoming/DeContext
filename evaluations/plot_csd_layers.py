# Used generative AI to help implement this
"""Heatmap of CSD by attack: rows = attacked blocks (single 0-6 / 0-13 / 0-25), columns = top 25/50/75/100% heads.

Reads csd_report.py's csd_scores.csv. Each cell is the mean CSD (to the clean reference) over all
(image, prompt) pairs of that attack (n is in the CSV, not the cells); the clean (no-attack) mean is given in the title and
marked on the color bar. single 0-25 / top 100% is the original DeContext attack.
Missing attacks are blank cells. The numbers are also written as CSV.

Writes (next to --scores unless --out_dir is given):
  csd_heatmap_layers_top.png
  csd_matrix_layers_top.csv   (mean and n per attack)

Usage: python evaluations/plot_csd_layers.py [--scores evaluations/csd_results_final/csd_scores.csv]
"""
import argparse
import os

import numpy as np
import pandas as pd

from plot_csd import CMAP, EMPTY_BG, TEXT_DARK, TEXT_LIGHT, TEXT_MUTED, plt
from final_set import LAYERS, TOP_PCTS

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default="evaluations/csd_results_final/csd_scores.csv")
    parser.add_argument("--out_dir", default=None, help="defaults to the folder of --scores")
    args = parser.parse_args()
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.scores))

    df = pd.read_csv(args.scores, dtype={"layers": str})
    clean = df.loc[df["condition"] == "clean", "csd"]
    attacked = df[df["condition"] != "clean"].astype({"top_pct": int})
    g = attacked.groupby(["layers", "top_pct"])["csd"]
    mean = g.mean().unstack().reindex(index=LAYERS, columns=TOP_PCTS)
    count = g.count().unstack().reindex(index=LAYERS, columns=TOP_PCTS).fillna(0).astype(int)

    table = [{"condition": "clean", "layers": "", "top_pct": "", "mean_csd": clean.mean(), "n": len(clean)}]
    for layers in LAYERS:
        for pct in TOP_PCTS:
            table.append({"condition": f"single{layers}_top{pct}pct", "layers": layers, "top_pct": pct,
                          "mean_csd": mean.loc[layers, pct], "n": count.loc[layers, pct]})
    pd.DataFrame(table).to_csv(os.path.join(out_dir, "csd_matrix_layers_top.csv"), index=False)

    values = mean.to_numpy(dtype=float)
    finite = np.concatenate([values[np.isfinite(values)], [clean.mean()]])
    vmin, vmax = float(finite.min()), float(finite.max())

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.set_facecolor(EMPTY_BG)
    mesh = ax.pcolormesh(np.ma.masked_invalid(values), cmap=CMAP, vmin=vmin, vmax=vmax,
                         edgecolors="white", linewidth=2)
    mid = (vmin + vmax) / 2
    for i, layers in enumerate(LAYERS):
        for j, pct in enumerate(TOP_PCTS):
            v, n = mean.iat[i, j], count.iat[i, j]
            if np.isnan(v):
                continue
            label = f"{v:.3f}"
            if (layers, pct) == ("0-25", 100):
                label += "\n(DeContext baseline)"
            ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=8,
                    color=TEXT_LIGHT if v > mid else TEXT_DARK)

    ax.set_xticks(np.arange(len(TOP_PCTS)) + 0.5)
    ax.set_xticklabels([f"top {p}%" for p in TOP_PCTS], fontsize=8)
    ax.set_yticks(np.arange(len(LAYERS)) + 0.5)
    ax.set_yticklabels([f"single {l}" for l in LAYERS], fontsize=8)
    ax.set_xlabel("Heads attacked (top %)", fontsize=8, color=TEXT_MUTED)
    ax.set_ylabel("Blocks attacked", fontsize=8, color=TEXT_MUTED)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"CSD averaged across 240 inference runs",
                 fontsize=9, loc="left", color=TEXT_DARK)

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_label("Mean CSD", fontsize=8)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=7, length=0)
    cbar.ax.axhline(clean.mean(), color=TEXT_DARK, linewidth=1.5)

    fig.tight_layout()
    path = os.path.join(out_dir, "csd_heatmap_layers_top.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote {path} and csd_matrix_layers_top.csv")
