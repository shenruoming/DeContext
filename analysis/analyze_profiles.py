#!/usr/bin/env python
# coding=utf-8
# Used generative AI to help implement this
"""
Analyze and plot the output of analysis/profile_attention.py.

Reads   <root>/<tag>/<prompt slug>/<group>/<image>.pt
        each holding stats [steps, layers, heads, metrics] for one (image, prompt) run.

For each tag (image set, e.g. clean or art_style), writes to <out_dir>/<tag>/:
    head_heatmap_<metric>.png        layer x head, mean over runs and steps
    layer_step_heatmap_<metric>.png  layer x denoising step, mean over runs and heads
    layer_profile.png                per-layer mean over heads, with the 10-90% spread across heads
    top_heads_by_step.png            the top-K heads (by --rank_by) across denoising steps
    stability_<metric>.png           how consistent the per-head ranking is across images / prompts
    heads.csv                        one row per (layer, head): means, spread across runs,
                                     early/mid/late-step means, ranks, top-K frequency
    aggregates.npz                   mean stats [steps, layers, heads, metrics] + timesteps, layers
    summary.json                     run counts, sanity checks, stability numbers, top heads

Layers DeContext optimizes by default (single blocks 0-25) are shown in bold / shaded.

Example (from DeContext/):
    python analysis/analyze_profiles.py --root ./profiles --tags clean

Provenance: written for this project; no code is copied from DeContext or diffusers. It reads
the .pt files from analysis/profile_attention.py and uses numpy, torch (only to load them) and
matplotlib. decontext_mask() hard-codes DeContext's default attacked layers (single blocks 0-25,
from attack/attack_Flux_Kontext/attack_decontext.py) for shading.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


METRICS = ["ctx_mass", "txt_mass", "tgt_mass"]
PLOT_METRICS = ["ctx_mass"]
METRIC_LABELS = {
    "ctx_mass": "Attention mass on context image",
    "txt_mass": "Attention mass on text",
    "tgt_mass": "Attention mass on target image",
}
PHASES = ["early", "mid", "late"]  # thirds of the denoising steps (early = high noise)

# Colors (reference palette from the dataviz guidelines)
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BLUE = "#257de0"
SHADE = "#f2f2f2"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.facecolor": "#ffffff",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


# ----------------------------------------------------------------------------- loading

def load_runs(root, tag, prompt_slugs=None):
    runs = []
    for pt in sorted((Path(root) / tag).glob("*/*/*.pt")):
        prompt_slug = pt.parent.parent.name
        if prompt_slugs and prompt_slug not in prompt_slugs:
            continue
        d = torch.load(pt, map_location="cpu", weights_only=False)
        stem = pt.stem
        image = stem[len("adversarial_"):] if stem.startswith("adversarial_") else stem
        # Keep only the mass metrics; older .pt files also hold ctx_value_share, which is dropped
        # here so old and new files have the same shape.
        keep = [list(d["metrics"]).index(m) for m in METRICS]
        runs.append({
            "tag": tag,
            "prompt_slug": prompt_slug,
            "prompt": d["prompt"],
            "group": pt.parent.name,
            "image": image,
            "stats": d["stats"].float().numpy()[..., keep],
            "timesteps": np.asarray(d["timesteps"], dtype=float),
            "layers": list(d["layers"]),
            "metrics": list(METRICS),
        })
    if runs:
        shape = runs[0]["stats"].shape
        bad = [r for r in runs if r["stats"].shape != shape]
        if bad:
            print(f"[{tag}] dropping {len(bad)} runs whose stats shape differs from {shape}")
            runs = [r for r in runs if r["stats"].shape == shape]
    return runs


# Source: written for this project; single blocks 0-25 is DeContext's default attack range.
def decontext_mask(layers):
    return np.array([n.startswith("single_") and int(n.split("_")[1]) < 26 for n in layers])


def n_double(layers):
    return sum(n.startswith("double_") for n in layers)


def phase_slices(T):
    return [(name, idx) for name, idx in zip(PHASES, np.array_split(np.arange(T), 3))]


# ----------------------------------------------------------------------------- plot helpers

def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


def style_layer_axis(ax, layers, axis="y"):
    """Line between double and single blocks; bold labels for DeContext's layers."""
    nd = n_double(layers)
    mask = decontext_mask(layers)
    if axis == "y":
        ax.axhline(nd - 0.5, color=INK, lw=1)
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels(layers, fontsize=6)
        labels = ax.get_yticklabels()
    else:
        ax.axvline(nd - 0.5, color=INK, lw=1)
        ax.set_xticks(range(len(layers)))
        ax.set_xticklabels(layers, fontsize=6, rotation=90)
        labels = ax.get_xticklabels()
    for lbl, m in zip(labels, mask):
        if m:
            lbl.set_fontweight("bold")
            lbl.set_color(INK)


def step_ticks(ax, timesteps, every=3):
    idx = list(range(0, len(timesteps), every))
    ax.set_xticks(idx)
    ax.set_xticklabels([f"{i}\n{timesteps[i]:.0f}" for i in idx], fontsize=7)
    ax.set_xlabel("Denoising step (top) / timestep, 1000 = pure noise (bottom)")


def heatmap(mat, title, subtitle, cbar_label, path, cmap=SEQ, norm=None, figsize=(7.5, 12),
            layers=None, timesteps=None, xlabel=None, xticklabels=None, ylabels=None):
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    if layers is not None:
        style_layer_axis(ax, layers, "y")
        ax.set_ylabel("Layer (bold = optimized by DeContext)")
    elif ylabels is not None:
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels(ylabels, fontsize=7)
    if timesteps is not None:
        step_ticks(ax, timesteps)
    elif xticklabels is not None:
        ax.set_xticks(range(len(xticklabels)))
        ax.set_xticklabels(xticklabels, fontsize=7)
    if xlabel:
        ax.set_xlabel(xlabel)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(cbar_label, color=INK_2)
    cb.outline.set_visible(False)
    ax.set_title(f"{title}\n{subtitle}", loc="left")
    save(fig, path)



def shade_decontext(ax, layers):
    idx = np.where(decontext_mask(layers))[0]
    if len(idx):
        ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color=SHADE, zorder=0)
        ax.text((idx[0] + idx[-1]) / 2, 1.0, "layers DeContext optimizes", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.axvline(n_double(layers) - 0.5, color=AXIS, lw=0.8, ls="--")


# ----------------------------------------------------------------------------- per-tag analysis

def stability(S, runs, m_idx, top_k):
    """Spearman correlation of per-head values (mean over steps) between runs."""
    R = S.shape[0]
    V = S[..., m_idx].mean(axis=1).reshape(R, -1)  # [R, L*H]
    ranks = np.argsort(np.argsort(V, axis=1), axis=1).astype(float)
    C = np.corrcoef(ranks) if R > 1 else np.ones((1, 1))

    cats = {"same prompt,\ndifferent image": [], "same image,\ndifferent prompt": [],
            "different image\nand prompt": []}
    keys = list(cats)
    for i in range(R):
        for j in range(i + 1, R):
            sp = runs[i]["prompt_slug"] == runs[j]["prompt_slug"]
            si = runs[i]["image"] == runs[j]["image"]
            if sp and si:
                continue
            cats[keys[0] if sp else keys[1] if si else keys[2]].append(C[i, j])

    global_top = set(np.argsort(V.mean(axis=0))[::-1][:top_k].tolist())
    per_run_top = [set(np.argsort(v)[::-1][:top_k].tolist()) for v in V]
    overlap = [len(t & global_top) / top_k for t in per_run_top]
    freq = np.zeros(V.shape[1])
    for t in per_run_top:
        freq[list(t)] += 1
    freq /= R
    return cats, overlap, freq


def plot_stability(cats, metric, tag, path):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharex=True, sharey=True)
    for ax, (name, vals) in zip(axes, cats.items()):
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        if vals:
            ax.hist(vals, bins=np.linspace(-1, 1, 41), color=BLUE, edgecolor="#ffffff", linewidth=0.5)
            med = float(np.median(vals))
            ax.axvline(med, color=INK, lw=1)
            ax.text(med, 1.0, f" median {med:.2f} (n={len(vals)})", transform=ax.get_xaxis_transform(),
                    va="top", fontsize=7)
        else:
            ax.text(0.5, 0.5, "no such pairs", transform=ax.transAxes, ha="center", color=INK_2)
        ax.set_title(name, fontsize=8, loc="left")
        ax.set_xlabel("Spearman correlation")
    axes[0].set_ylabel("Run pairs")
    fig.suptitle(f"[{tag}] Per-head ranking consistency: {METRIC_LABELS[metric]}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, path)


def analyze_tag(runs, tag, out_dir, top_k, rank_by):
    out = Path(out_dir) / tag
    out.mkdir(parents=True, exist_ok=True)
    layers, metrics = runs[0]["layers"], runs[0]["metrics"]
    timesteps = runs[0]["timesteps"]
    mi = {m: i for i, m in enumerate(metrics)}
    S = np.stack([r["stats"] for r in runs])  # [R, T, L, H, M]
    R, T, L, H, M = S.shape
    print(f"\n[{tag}] {R} runs, {len({r['image'] for r in runs})} images, "
          f"{len({r['prompt_slug'] for r in runs})} prompts, stats {T}x{L}x{H}x{M}")

    mass_sum = S[..., mi["ctx_mass"]] + S[..., mi["txt_mass"]] + S[..., mi["tgt_mass"]]
    mass_err = float(np.abs(mass_sum - 1).max())
    print(f"  sanity: max |ctx+txt+tgt mass - 1| = {mass_err:.2e}")

    mean = S.mean(axis=0)                  # [T, L, H, M]
    head_mean = mean.mean(axis=0)          # [L, H, M]
    run_head = S.mean(axis=1)              # [R, L, H, M] (mean over steps)

    # Heatmaps
    for m in PLOT_METRICS:
        heatmap(head_mean[..., mi[m]], f"[{tag}] {METRIC_LABELS[m]}",
                f"mean over {R} runs and {T} steps", m, out / f"head_heatmap_{m}.png",
                layers=layers, xlabel="Head", xticklabels=list(range(H)))
        heatmap(mean[..., mi[m]].mean(axis=2).T, f"[{tag}] {METRIC_LABELS[m]} by step",
                f"mean over {R} runs and {H} heads", m, out / f"layer_step_heatmap_{m}.png",
                layers=layers, timesteps=timesteps, figsize=(9, 12))

    # Layer profile: mean over heads with spread across heads
    fig, axes = plt.subplots(len(PLOT_METRICS), 1, figsize=(12, 3.2 * len(PLOT_METRICS)), sharex=True)
    x = np.arange(L)
    for ax, m in zip(np.atleast_1d(axes), PLOT_METRICS):
        v = head_mean[..., mi[m]]  # [L, H]
        shade_decontext(ax, layers)
        ax.fill_between(x, np.percentile(v, 10, axis=1), np.percentile(v, 90, axis=1),
                        color=BLUE, alpha=0.18, lw=0, label="10-90% of heads")
        ax.plot(x, v.mean(axis=1), color=BLUE, lw=2, label="mean over heads")
        ax.plot(x, v.max(axis=1), color=BLUE, lw=1, ls=":", label="max head")
        ax.set_ylabel(m)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_title(METRIC_LABELS[m], loc="left", pad=14)
        ax.legend(loc="upper left", fontsize=7, ncol=3)
    style_layer_axis(np.atleast_1d(axes)[-1], layers, "x")
    fig.suptitle(f"[{tag}] Per-layer profile (mean over {R} runs and {T} steps)", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out / "layer_profile.png")

    # Top heads across steps
    flat_rank = head_mean[..., mi[rank_by]].reshape(-1)
    top = np.argsort(flat_rank)[::-1][:top_k]
    top_names = [f"{layers[i // H]}/h{i % H}" for i in top]
    top_steps = np.stack([mean[:, i // H, i % H, mi[rank_by]] for i in top])  # [K, T]
    heatmap(top_steps, f"[{tag}] Top {top_k} heads by {rank_by}, across denoising steps",
            f"mean over {R} runs", rank_by, out / "top_heads_by_step.png",
            figsize=(9, 0.28 * top_k + 2), timesteps=timesteps, ylabels=top_names)

    # Stability
    stab_summary, topk_freq = {}, {}
    for m in PLOT_METRICS:
        cats, overlap, freq = stability(S, runs, mi[m], top_k)
        plot_stability(cats, m, tag, out / f"stability_{m}.png")
        topk_freq[m] = freq
        stab_summary[m] = {
            name.replace("\n", " "): {"n_pairs": len(v),
                                      "median": float(np.median(v)) if v else None,
                                      "mean": float(np.mean(v)) if v else None}
            for name, v in cats.items()
        }
        stab_summary[m][f"mean_top{top_k}_overlap_with_global"] = float(np.mean(overlap))
        print(f"  {m}: mean overlap of each run's top-{top_k} with the global top-{top_k}: "
              f"{np.mean(overlap):.2f}")

    # heads.csv
    dmask = decontext_mask(layers)
    ranks = {m: np.empty(L * H, dtype=int) for m in PLOT_METRICS}
    for m in PLOT_METRICS:
        ranks[m][np.argsort(head_mean[..., mi[m]].reshape(-1))[::-1]] = np.arange(1, L * H + 1)
    phases = phase_slices(T)
    rows = []
    for l in range(L):
        for h in range(H):
            j = l * H + h
            row = {"layer": layers[l], "head": h,
                   "block": "double" if layers[l].startswith("double_") else "single",
                   "decontext_layer": bool(dmask[l])}
            for m in metrics:
                row[f"{m}_mean"] = float(head_mean[l, h, mi[m]])
                row[f"{m}_std_runs"] = float(run_head[:, l, h, mi[m]].std())
            for m in PLOT_METRICS:
                for name, idx in phases:
                    row[f"{m}_{name}"] = float(mean[idx, l, h, mi[m]].mean())
                row[f"rank_{m}"] = int(ranks[m][j])
                row[f"top{top_k}_freq_{m}"] = float(topk_freq[m][j])
            rows.append(row)
    rows.sort(key=lambda r: r[f"rank_{rank_by}"])
    with open(out / "heads.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {out / 'heads.csv'}")

    np.savez(out / "aggregates.npz", mean=mean, timesteps=timesteps, layers=np.array(layers),
             metrics=np.array(metrics))

    summary = {
        "tag": tag,
        "n_runs": R,
        "images": sorted({r["image"] for r in runs}),
        "prompts": sorted({r["prompt"] for r in runs}),
        "max_mass_sum_error": mass_err,
        "phases": {name: [int(idx[0]), int(idx[-1])] for name, idx in phases},
        "stability": stab_summary,
        f"top{top_k}_heads_by_{rank_by}": top_names,
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  top {min(top_k, 10)} heads by {rank_by}: {', '.join(top_names[:10])}")


# ----------------------------------------------------------------------------- main

def parse_args():
    p = argparse.ArgumentParser(description="Analyze and plot profile_attention.py results")
    p.add_argument("--root", type=str, default="./profiles", help="profile_attention.py --out_root")
    p.add_argument("--tags", nargs="*", default=None,
                   help="Image sets to analyze (default: every folder in --root except the output folder)")
    p.add_argument("--prompts", nargs="*", default=None,
                   help="Only use these prompt slugs (folder names), e.g. using_this_style_draw_a_man_riding_a_bike")
    p.add_argument("--out_dir", type=str, default=None, help="Default: <root>/plots")
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--rank_by", type=str, default="ctx_mass", choices=PLOT_METRICS)
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    out_dir = Path(args.out_dir) if args.out_dir else root / "plots"
    tags = args.tags
    if not tags:
        tags = sorted(d.name for d in root.iterdir() if d.is_dir() and d.resolve() != out_dir.resolve())

    for tag in tags:
        runs = load_runs(root, tag, args.prompts)
        if not runs:
            print(f"[{tag}] no runs found under {root / tag}")
            continue
        analyze_tag(runs, tag, out_dir, args.top_k, args.rank_by)


if __name__ == "__main__":
    main()
