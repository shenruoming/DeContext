# Used generative AI to help implement this
"""95% confidence intervals for CLIP-T, with plots: the same method as csd_confidence.py.

Reads clip_t_eval.py --final_set's clip_t_pairs.csv (one row per image, prompt and condition).
Each image's scores are averaged over the prompts, then t-intervals are taken over the images,
for each configuration and for the per-image differences from two baselines: clean, and the
original DeContext attack (single0-25 / top 100%). See csd_confidence.py for details.

Both metrics are reported:
  clip_t          CLIP similarity to the full prompt
  clip_t_content  CLIP similarity to the prompt with its style phrase removed

Higher CLIP-T = the output follows the prompt more closely. mean_diff = condition - baseline, so
negative means the prompt is followed less closely than under the baseline. Intervals are not
corrected for multiple comparisons.

Writes to --out_dir (default: the folder of --pairs):
  clip_t_confidence.csv              metric, condition, layers, top_pct, mean, sd, ci_low, ci_high, n_images
  clip_t_confidence_differences.csv  metric, condition, baseline, mean_diff, sd, ci_low, ci_high,
                                     excludes_zero, n_images
  <metric>_confidence_means.png
  <metric>_confidence_differences_clean.png
  <metric>_confidence_differences_decontext.png

Usage: python evaluations/clip_t_confidence.py [--pairs evaluations/clip_t_results_final/clip_t_pairs.csv]
"""
import argparse
import os

import pandas as pd

from csd_confidence import DECONTEXT, image_means, interval
from final_set import conditions
from plot_csd_confidence import dot_plot

METRICS = {"clip_t": "CLIP-T (full prompt)", "clip_t_content": "CLIP-T (content only)"}
BASELINES = {"clean": "clean", "decontext": DECONTEXT}
BASELINE_NAMES = {"clean": "clean", "decontext": "DeContext"}


def per_image_scores(pairs, metric):
    """Images x conditions table of `metric` averaged over prompts."""
    # image_means expects csd_scores.csv's column names. `prompt` here is the prompt folder, not
    # the prompt text, which clip_t_pairs.csv stores in its own `prompt` column.
    scores = pairs[["group", "name", "prompt_dir", "condition", metric]]
    scores = scores.rename(columns={"name": "image", "prompt_dir": "prompt", metric: "csd"})
    return image_means(scores, [label for label, *_ in conditions()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="evaluations/clip_t_results_final/clip_t_pairs.csv")
    parser.add_argument("--out_dir", default=None, help="defaults to the folder of --pairs")
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args()
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.pairs))
    os.makedirs(out_dir, exist_ok=True)

    pairs = pd.read_csv(args.pairs)
    if "condition" not in pairs.columns:
        raise SystemExit(f"{args.pairs} has no condition column: rerun clip_t_eval.py with --final_set")

    mean_rows, diff_rows = [], []
    for metric in METRICS:
        per_image = per_image_scores(pairs, metric)
        n = len(per_image)
        for label, _, layers, pct in conditions():
            ci, mean = interval(per_image[label], args.confidence)
            mean_rows.append({"metric": metric, "condition": label, "layers": layers, "top_pct": pct,
                              "mean": mean, **ci, "n_images": n})
        for baseline in BASELINES.values():
            for label, *_ in conditions():
                if label in ("clean", baseline):
                    continue
                ci, mean = interval(per_image[label] - per_image[baseline], args.confidence)
                diff_rows.append({"metric": metric, "condition": label, "baseline": baseline,
                                  "mean_diff": mean, **ci,
                                  "excludes_zero": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                                  "n_images": n})
    means, differences = pd.DataFrame(mean_rows), pd.DataFrame(diff_rows)

    with pd.option_context("display.width", 200, "display.max_columns", None, "display.max_rows", None,
                           "display.float_format", "{:.4f}".format):
        print(f"Mean CLIP-T, {args.confidence:.0%} intervals")
        print(means.to_string(index=False))
        print("\nPaired differences (condition - baseline)")
        print(differences.to_string(index=False))

    for name, table in (("clip_t_confidence.csv", means),
                        ("clip_t_confidence_differences.csv", differences)):
        path = os.path.join(out_dir, name)
        table.to_csv(path, index=False)
        print(f"Wrote {path}")

    for metric, metric_name in METRICS.items():
        table = means[means["metric"] == metric]
        n = int(table["n_images"].iloc[0])
        suffix = f"({args.confidence:.0%} CI, n={n} images)"
        clean_mean = table.loc[table["condition"] == "clean", "mean"].iloc[0]
        dot_plot(table, "mean", ".4f", reference=clean_mean, dashed=True,
                 title=f"Mean {metric_name} {suffix}",
                 xlabel="Mean CLIP-T (dashed line = clean; higher = follows prompt more)",
                 path=os.path.join(out_dir, f"{metric}_confidence_means.png"))
        for key, baseline in BASELINES.items():
            table = differences[(differences["metric"] == metric) & (differences["baseline"] == baseline)]
            name = BASELINE_NAMES[key]
            dot_plot(table, "mean_diff", "+.4f", reference=0, dashed=False,
                     title=f"{metric_name}: difference from {name}, paired by image {suffix}",
                     xlabel=f"CLIP-T difference (left of 0 = follows prompt less than {name})",
                     path=os.path.join(out_dir, f"{metric}_confidence_differences_{key}.png"),
                     filled="excludes_zero")
