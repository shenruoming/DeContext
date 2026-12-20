# Used generative AI to help implement this
"""95% confidence intervals for the CSD of each attack configuration, and for paired differences.

Reads csd_report.py's csd_scores.csv (one row per image, prompt and condition). Scores that share
a reference image are not independent, so each image's scores are first averaged over the prompts,
and the reference images are the samples (n = number of images, not image/prompt pairs):

  interval = mean +/- t * SD / sqrt(n),  t from the t distribution with n - 1 degrees of freedom

Differences are paired: they are computed per image, then the same interval is taken over them.
An interval that excludes 0 is equivalent to p < 0.05 in a paired t-test, without any correction
for making several comparisons.

Images missing any (prompt, condition) score are left out of everything, with a warning, so that
every configuration is measured on the same images and prompts.

Writes to --out_dir (default: the folder of --scores):
  csd_confidence.csv              condition, layers, top_pct, mean_csd, sd, ci_low, ci_high, n_images
  csd_confidence_differences.csv  condition, baseline, mean_diff, sd, ci_low, ci_high, excludes_zero,
                                  n_images
      mean_diff = condition - baseline; negative means less style similarity than the baseline.
      Baselines: clean, and the original DeContext attack (single0-25 / top 100%).

Usage: python evaluations/csd_confidence.py [--scores evaluations/csd_results_final/csd_scores.csv]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from final_set import conditions

DECONTEXT = "single0-25_top100pct"


def interval(values, confidence):
    """Mean, sample SD and t-interval of one value per image."""
    n = len(values)
    mean, sd = values.mean(), values.std(ddof=1)
    half = stats.t.ppf((1 + confidence) / 2, df=n - 1) * sd / np.sqrt(n)
    return {"sd": sd, "ci_low": mean - half, "ci_high": mean + half}, mean


def image_means(scores, labels):
    """Images x conditions table of CSD averaged over prompts, complete images only."""
    keys = ["group", "image", "prompt", "condition"]
    if scores.duplicated(keys).any():
        raise SystemExit("Duplicate (group, image, prompt, condition) rows in the scores file")
    missing = [label for label in labels if label not in set(scores["condition"])]
    if missing:
        raise SystemExit(f"No scores for: {', '.join(missing)}")

    scores = scores[scores["condition"].isin(labels)]
    wide = scores.pivot(index=["group", "image"], columns=["condition", "prompt"], values="csd")
    wide = wide.reindex(columns=pd.MultiIndex.from_product(
        [labels, sorted(scores["prompt"].unique())], names=["condition", "prompt"]))
    complete = wide.notna().all(axis=1)
    for group, image in wide.index[~complete]:
        print(f"WARNING: leaving out {group}/{image}: {int(wide.loc[(group, image)].isna().sum())} scores missing")
    wide = wide[complete]
    if len(wide) < 2:
        raise SystemExit("Need at least 2 images with complete scores")
    return pd.DataFrame({label: wide[label].mean(axis=1) for label in labels})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default="evaluations/csd_results_final/csd_scores.csv")
    parser.add_argument("--out_dir", default=None, help="defaults to the folder of --scores")
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args()
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.scores))
    os.makedirs(out_dir, exist_ok=True)

    configs = conditions()
    per_image = image_means(pd.read_csv(args.scores), [label for label, *_ in configs])
    n = len(per_image)

    rows = []
    for label, _, layers, pct in configs:
        ci, mean = interval(per_image[label], args.confidence)
        rows.append({"condition": label, "layers": layers, "top_pct": pct, "mean_csd": mean,
                     **ci, "n_images": n})
    means = pd.DataFrame(rows)

    rows = []
    for baseline in ("clean", DECONTEXT):
        for label, *_ in configs:
            if label in ("clean", baseline):
                continue
            ci, mean = interval(per_image[label] - per_image[baseline], args.confidence)
            rows.append({"condition": label, "baseline": baseline, "mean_diff": mean, **ci,
                         "excludes_zero": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                         "n_images": n})
    differences = pd.DataFrame(rows)

    with pd.option_context("display.width", 200, "display.max_columns", None,
                           "display.float_format", "{:.4f}".format):
        print(f"Mean CSD, {args.confidence:.0%} intervals over {n} images")
        print(means.to_string(index=False))
        print("\nPaired differences (condition - baseline)")
        print(differences.to_string(index=False))

    for name, table in (("csd_confidence.csv", means), ("csd_confidence_differences.csv", differences)):
        path = os.path.join(out_dir, name)
        table.to_csv(path, index=False)
        print(f"Wrote {path}")
