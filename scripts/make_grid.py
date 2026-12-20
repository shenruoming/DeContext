#!/usr/bin/env python
"""
Comparison grid: one row per image.

    Original | Perturbed | <prompt 1> clean output | <prompt 1> perturbed output | <prompt 2> ...

Usage (from DeContext/):
    python scripts/make_grid.py --clean_dir datasets/artflow_style_512 --out grids/artflow_style_512.png
    python scripts/make_grid.py --clean_dir datasets/wikiart_512/Cubism --out grids/Cubism.png
    # several folders (e.g. all WikiArt styles), only images that were attacked:
    python scripts/make_grid.py --clean_dir datasets/wikiart_512/* --only_perturbed --out grids/wikiart.png

With several --clean_dir folders, rows are grouped by folder in the order given and
labelled "<folder>\\n<image>". Paths given that are not folders (e.g. metadata.csv
matched by a glob) are skipped.

The name of each --clean_dir (e.g. artflow_style_512, Cubism) is the "group" used to find:
    perturbed:         perturbed/<attack_set>/<group>/adversarial_<name>.png
    clean outputs:     outputs/<clean_set>/<prompt slug>/<group>/<name>_output.png
    perturbed outputs: outputs/<attack_set>/<prompt slug>/<group>/adversarial_<name>_output.png
Older cat-prompt outputs saved directly in outputs/<set>/<group>/ are included as the cat prompt.

Prompts are found automatically (every prompt folder that has outputs for this group);
--prompts restricts them. Missing images appear as gray "missing" cells.
"""

import argparse
import math
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CAT_SLUG = "draw_a_cat_sitting_under_a_tree_in_the_style_of_this_image"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--clean_dir", type=str, nargs="+", required=True,
                   help="One or more folders of clean (cropped) input images, "
                        "e.g. datasets/artflow_style_512 or datasets/wikiart_512/*")
    p.add_argument("--only_perturbed", action="store_true",
                   help="Only include images that have a perturbed version")
    p.add_argument("--out", type=str, required=True,
                   help="Output PNG path; with several pages, _p1, _p2, ... are added")
    p.add_argument("--attack_set", type=str, default="art_style",
                   help="Folder name under perturbed/ and outputs/ for the attack")
    p.add_argument("--clean_set", type=str, default="clean",
                   help="Folder name under outputs/ for clean-image inference")
    p.add_argument("--prompts", type=str, nargs="*", default=None,
                   help="Prompt slugs (folder names) to include; default: all found")
    p.add_argument("--cell_size", type=int, default=256, help="Pixels per cell")
    p.add_argument("--rows_per_page", type=int, default=0,
                   help="Rows per output image (0 = everything in one image)")
    p.add_argument("--root", type=str, default=".", help="DeContext directory")
    return p.parse_args()


def find_prompts(root, set_name, group):
    """Prompt slug -> list of folders to look in (slug folder first, legacy folder last)."""
    found = {}
    base = root / "outputs" / set_name
    for d in sorted(base.glob(f"*/{group}")):
        if d.is_dir():
            found.setdefault(d.parent.name, []).append(d)
    legacy = base / group
    if legacy.is_dir() and any(legacy.glob("*.png")):
        found.setdefault(CAT_SLUG, []).append(legacy)
    return found


def first_existing(dirs, filename):
    for d in dirs:
        f = d / filename
        if f.is_file():
            return f
    return None


def slug_to_text(slug):
    text = slug.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def load_cell(path, size):
    if path is None:
        return None
    img = Image.open(path).convert("RGB")
    img.thumbnail((size, size), Image.LANCZOS)
    return img


def draw_page(rows, columns, cell_size, out_path, captions=None):
    """captions: optional list (one per row) of lists (one per cell) of strings or None,
    drawn in a small box at the bottom of each image cell."""
    n_rows, n_cols = len(rows), len(columns)
    dpi = 100
    header_h = 1.3          # inches reserved for column headers
    label_w = 1.6           # inches reserved for row labels
    cell_in = cell_size / dpi
    fig_w = label_w + n_cols * cell_in
    fig_h = header_h + n_rows * cell_in

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), dpi=dpi, squeeze=False)
    fig.subplots_adjust(left=label_w / fig_w, right=1, top=1 - header_h / fig_h, bottom=0,
                        wspace=0.03, hspace=0.03)

    wrap_chars = max(12, int(cell_size / 8))
    for r, (name, paths) in enumerate(rows):
        for c, path in enumerate(paths):
            ax = axes[r][c]
            ax.set_xticks([]); ax.set_yticks([])
            img = load_cell(path, cell_size)
            if img is None:
                ax.set_facecolor("#d0d0d0")
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        transform=ax.transAxes, color="#555555", fontsize=10)
            else:
                ax.imshow(img)
                caption = captions[r][c] if captions else None
                if caption:
                    ax.text(0.5, 0.03, caption, ha="center", va="bottom", transform=ax.transAxes,
                            fontsize=8, color="#1a1a1a",
                            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                title = "\n".join(textwrap.fill(line, wrap_chars) for line in columns[c].split("\n"))
                ax.set_title(title, fontsize=8, pad=4)
            if c == 0:
                label = "\n".join(textwrap.fill(line, 20) for line in name.split("\n"))
                ax.set_ylabel(label, fontsize=8, rotation=0,
                              ha="right", va="center", labelpad=6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def main():
    args = parse_args()
    root = Path(args.root)

    # (group, image path, perturbed path or None) for every image, folder by folder
    entries = []
    groups = []
    for d in map(Path, args.clean_dir):
        if not d.is_dir():
            print(f"Skipping (not a folder): {d}", flush=True)
            continue
        group = d.resolve().name
        n_before = len(entries)
        for img in sorted(f for f in d.iterdir()
                          if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES):
            pert = root / "perturbed" / args.attack_set / group / f"adversarial_{img.stem}.png"
            pert = pert if pert.is_file() else None
            if args.only_perturbed and pert is None:
                continue
            entries.append((group, img, pert))
        if len(entries) > n_before:
            groups.append(group)
    if not entries:
        raise SystemExit("No images found" + (" with a perturbed version" if args.only_perturbed else ""))

    clean_prompts = {g: find_prompts(root, args.clean_set, g) for g in groups}
    attack_prompts = {g: find_prompts(root, args.attack_set, g) for g in groups}
    slugs = sorted({s for g in groups for s in (*clean_prompts[g], *attack_prompts[g])})
    if args.prompts is not None:
        unknown = [s for s in args.prompts if s not in slugs]
        if unknown:
            print(f"Warning: no outputs found for prompts {unknown}", flush=True)
        slugs = [s for s in args.prompts if s in slugs]
    print(f"Groups: {', '.join(groups)} | {len(entries)} images | {len(slugs)} prompts:", flush=True)
    for s in slugs:
        print(f"  {s}", flush=True)

    columns = ["Original", "Perturbed"]
    for s in slugs:
        text = slug_to_text(s)
        columns += [f"{text}\n[clean]", f"{text}\n[perturbed]"]

    multi = len(groups) > 1
    rows = []
    for group, img, pert in entries:
        stem = img.stem
        paths = [img, pert]
        for s in slugs:
            paths.append(first_existing(clean_prompts[group].get(s, []), f"{stem}_output.png"))
            paths.append(first_existing(attack_prompts[group].get(s, []), f"adversarial_{stem}_output.png"))
        rows.append((f"{group}\n{stem}" if multi else stem, paths))

    n_missing = sum(p is None for _, paths in rows for p in paths)
    if n_missing:
        print(f"{n_missing} cells missing (shown in gray)", flush=True)

    out = Path(args.out)
    per_page = args.rows_per_page if args.rows_per_page > 0 else len(rows)
    n_pages = math.ceil(len(rows) / per_page)
    for p in range(n_pages):
        page_rows = rows[p * per_page:(p + 1) * per_page]
        page_out = out if n_pages == 1 else out.with_name(f"{out.stem}_p{p + 1}{out.suffix}")
        draw_page(page_rows, columns, args.cell_size, page_out)


if __name__ == "__main__":
    main()
