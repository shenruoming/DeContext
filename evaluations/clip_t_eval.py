# Used generative AI to help implement this
"""CLIP-T: CLIP similarity between each generated output and the prompt that produced it.

Scans outputs/<set>/<prompt folder>/<group>/[adversarial_]<name>_output.png (same layout and
depth as csd_eval.py; `steps` folders are skipped). The prompt text for each prompt folder comes from:
    1. <prompt folder>/prompt.txt              (index-named folders: p1, prompt3, ...)
    2. a line of --prompt_files whose slug matches the folder name (slug folders)
    3. the folder name with '_' -> ' '         (fallback; logged)

Two scores per output (cosine of L2-normalized CLIP image and text features):
    clip_t          vs. the full prompt, e.g. "Using this style, draw a cat sitting under a tree."
    clip_t_content  vs. the prompt with its style phrases removed, e.g. "a cat sitting under a tree"
                    (the style phrase describes the reference, not the content, so it only adds noise)
For outputs of attacked sets, delta_clip_t / delta_clip_t_content = score - score of the clean output
for the same (prompt folder, group, image), i.e. the paired change caused by the perturbation.

Writes to --out_dir:
    clip_t_pairs.csv          one row per output
    clip_t_summary.csv        mean / std / count per (set, prompt folder)
    clip_t_summary_group.csv  mean / std / count per (set, group)

Usage: python evaluations/clip_t_eval.py [--sets ...] [--groups ...] [--prompt_dirs ...]
       python evaluations/clip_t_eval.py --final_set --out_dir evaluations/clip_t_results_final
  --final_set scores exactly the outputs in final_set.py (same as csd_report.py) and adds
  condition / layers / top_pct columns matching csd_scores.csv.
"""
import argparse
import os
import re

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor

from final_set import PROMPTS, collect_images, conditions

OUTPUT_RE = re.compile(r"^(?:adversarial_)?(?P<name>.+)_output\.png$")
EXCLUDED_GROUPS = {"steps"}
DEFAULT_PROMPT_FILES = ["prompts.txt", "new_prompts.txt", "short_prompts.txt", "cat_mountain_prompts.txt"]
METRICS = ["clip_t", "clip_t_content"]

# Style phrases removed for clip_t_content (applied in order, case-insensitive).
STYLE_PATTERNS = [
    r"^\s*using this style\s*,?\s*",                                      # "Using this style, ..."
    r",?\s*(rendered\s+)?in the (exact\s+)?(art\s+)?style of (the reference image|this image).*$",
    r"^\s*(draw|depict|illustrate|render|show|generate|create|paint)\s+",  # leading imperative verb
]


def prompt_slug(prompt):
    """Same as inference/batch_inference.py and jobs/clean_inference.slurm."""
    return re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")


def content_text(prompt):
    text = prompt
    for pat in STYLE_PATTERNS:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)
    text = text.strip().rstrip(".").strip()
    return text or prompt


def load_known_prompts(files):
    known = {}
    for f in files:
        if not os.path.isfile(f):
            print(f"Prompt file not found, skipping: {f}")
            continue
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    known[prompt_slug(line)] = line
    return known


def resolve_prompt(prompt_dir, folder, known):
    """Return (prompt text, source) for one prompt folder."""
    txt = os.path.join(prompt_dir, "prompt.txt")
    if os.path.isfile(txt):
        with open(txt) as fh:
            return fh.read().strip(), "prompt.txt"
    if folder in known:
        return known[folder], "prompt_file"
    return folder.replace("_", " "), "folder_name"


def collect_outputs(args, known):
    rows, prompt_cache = [], {}
    for set_name in sorted(os.listdir(args.outputs_dir)):
        set_dir = os.path.join(args.outputs_dir, set_name)
        if not os.path.isdir(set_dir) or (args.sets and set_name not in args.sets):
            continue
        for folder in sorted(os.listdir(set_dir)):
            prompt_dir = os.path.join(set_dir, folder)
            if not os.path.isdir(prompt_dir) or (args.prompt_dirs and folder not in args.prompt_dirs):
                continue
            for group in sorted(os.listdir(prompt_dir)):
                group_dir = os.path.join(prompt_dir, group)
                if group in EXCLUDED_GROUPS or not os.path.isdir(group_dir):
                    continue
                if args.groups and group not in args.groups:
                    continue
                for fname in sorted(os.listdir(group_dir)):
                    m = OUTPUT_RE.match(fname)
                    if not m:
                        continue
                    if args.images is not None and (group, m.group("name")) not in args.images:
                        continue
                    if prompt_dir not in prompt_cache:
                        prompt_cache[prompt_dir] = resolve_prompt(prompt_dir, folder, known)
                    prompt, source = prompt_cache[prompt_dir]
                    rows.append({"set": set_name, "prompt_dir": folder, "group": group,
                                 "name": m.group("name"), "adversarial": fname.startswith("adversarial_"),
                                 "prompt": prompt, "content": content_text(prompt),
                                 "prompt_source": source,
                                 "output_path": os.path.join(group_dir, fname)})
    fallback = sorted({(r["prompt_dir"], r["prompt"]) for r in rows if r["prompt_source"] == "folder_name"})
    return rows, fallback


class ImageDataset(Dataset):
    def __init__(self, paths, processor):
        self.paths, self.processor = paths, processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("RGB")
        return self.processor(images=image, return_tensors="pt")["pixel_values"][0]


@torch.no_grad()
def embed_images(paths, model, processor, device, batch_size, num_workers):
    loader = DataLoader(ImageDataset(paths, processor), batch_size=batch_size, num_workers=num_workers)
    feats, done = [], 0
    for pixels in loader:
        f = model.get_image_features(pixel_values=pixels.to(device))
        feats.append(F.normalize(f.float(), dim=-1).cpu())
        done += len(pixels)
        if done % (batch_size * 20) < batch_size or done == len(paths):
            print(f"  embedded {done}/{len(paths)} images", flush=True)
    return torch.cat(feats)


@torch.no_grad()
def embed_texts(texts, model, processor, device, batch_size):
    feats = []
    for i in range(0, len(texts), batch_size):
        inputs = processor(text=texts[i:i + batch_size], return_tensors="pt",
                           padding=True, truncation=True).to(device)
        feats.append(F.normalize(model.get_text_features(**inputs).float(), dim=-1).cpu())
    return dict(zip(texts, torch.cat(feats)))


def summarize(df, keys):
    cols = METRICS + [f"delta_{m}" for m in METRICS]
    out = df.groupby(keys)[cols].agg(["mean", "std", "count"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    return out.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", default="outputs")
    parser.add_argument("--out_dir", default="evaluations/clip_t_results")
    parser.add_argument("--model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--prompt_files", nargs="*", default=DEFAULT_PROMPT_FILES,
                        help="Files of prompts (one per line) used to map slug folders to prompt text")
    parser.add_argument("--sets", nargs="*", default=None, help="Only these sets (default: all)")
    parser.add_argument("--groups", nargs="*", default=None, help="Only these groups, e.g. final_style_transfer_512")
    parser.add_argument("--prompt_dirs", nargs="*", default=None, help="Only these prompt folders, e.g. p1 p2")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--final_set", action="store_true",
                        help="Score exactly the final evaluation set from final_set.py (the same outputs as "
                             "csd_report.py); overrides --sets/--groups/--prompt_dirs")
    parser.add_argument("--datasets_dir", default="datasets", help="Used with --final_set")
    args = parser.parse_args()
    args.images = None
    if args.final_set:
        conds = conditions()
        images = collect_images(args.datasets_dir)
        args.images = set(images)
        args.sets = [folder for _, folder, _, _ in conds]
        args.groups = sorted({g for g, _ in images})
        args.prompt_dirs = list(PROMPTS)
        print(f"--final_set: {len(images)} images x {len(PROMPTS)} prompts x {len(conds)} conditions "
              f"= {len(images) * len(PROMPTS) * len(conds)} expected outputs")
    if args.sets and "clean" not in args.sets:
        args.sets.append("clean")   # needed for the deltas

    known = load_known_prompts(args.prompt_files)
    rows, fallback = collect_outputs(args, known)
    if not rows:
        raise SystemExit("No outputs found.")
    print(f"Found {len(rows)} outputs in {len({r['set'] for r in rows})} sets")
    for folder, text in fallback:
        print(f"  no prompt.txt or prompt-file match, using folder name: {folder} -> '{text}'")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.model, use_safetensors=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.model)

    texts = sorted({r["prompt"] for r in rows} | {r["content"] for r in rows})
    text_emb = embed_texts(texts, model, processor, device, args.batch_size)
    for text in sorted({r["content"] for r in rows}):
        print(f"  content text: '{text}'")

    img_emb = embed_images([r["output_path"] for r in rows], model, processor, device,
                           args.batch_size, args.num_workers)
    for r, e in zip(rows, img_emb):
        r["clip_t"] = (e @ text_emb[r["prompt"]]).item()
        r["clip_t_content"] = (e @ text_emb[r["content"]]).item()

    df = pd.DataFrame(rows)
    if args.final_set:
        # Same condition labels as csd_scores.csv (e.g. art_style -> single0-25_top100pct).
        by_folder = {folder: (label, layers, pct) for label, folder, layers, pct in conditions()}
        df["condition"] = df["set"].map(lambda s: by_folder[s][0])
        df["layers"] = df["set"].map(lambda s: by_folder[s][1])
        df["top_pct"] = df["set"].map(lambda s: by_folder[s][2])
    key = ["prompt_dir", "group", "name"]
    clean = df[df["set"] == "clean"][key + METRICS].drop_duplicates(key)
    df = df.merge(clean.rename(columns={m: f"clean_{m}" for m in METRICS}), on=key, how="left")
    for m in METRICS:
        df[f"delta_{m}"] = df[m] - df[f"clean_{m}"]
        df.loc[df["set"] == "clean", f"delta_{m}"] = float("nan")
    n_no_clean = int(df[(df["set"] != "clean") & df["clean_clip_t"].isna()].shape[0])
    if n_no_clean:
        print(f"{n_no_clean} attacked outputs have no clean output for the same prompt/image (no delta)")

    os.makedirs(args.out_dir, exist_ok=True)
    df.drop(columns=[f"clean_{m}" for m in METRICS]).to_csv(
        os.path.join(args.out_dir, "clip_t_pairs.csv"), index=False)
    summary = summarize(df, ["set", "prompt_dir"])
    summary.to_csv(os.path.join(args.out_dir, "clip_t_summary.csv"), index=False)
    summarize(df, ["set", "group"]).to_csv(os.path.join(args.out_dir, "clip_t_summary_group.csv"), index=False)

    with pd.option_context("display.max_rows", 200, "display.width", 200, "display.max_colwidth", 40):
        print(summarize(df, ["set"])[["set", "clip_t_mean", "clip_t_content_mean",
                                      "delta_clip_t_content_mean", "clip_t_count"]])
    print(f"Wrote clip_t_pairs.csv, clip_t_summary.csv, clip_t_summary_group.csv to {args.out_dir}")
