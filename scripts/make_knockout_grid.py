#!/usr/bin/env python
"""
Knockout comparison grid: one grid per prompt, one row per image.

    Reference | <condition 1> | <condition 2> | ...

Conditions are folders under knockout/ (from analysis/knockout.py), shown in the order
given by --conditions. Each column header shows the condition name and the number of
heads knocked out (read from knockout/<condition>/heads.json); "+txt" conditions are
marked as also blocking text -> reference attention. Missing images are gray cells.

Reads   knockout/<condition>/<prompt slug>/<group>/<name>_output.png
Writes  <out_dir>/<prompt slug>[_<name>].png   (with --rows_per_page: _p1, _p2, ...)

Usage (from DeContext/):
    python scripts/make_knockout_grid.py
    python scripts/make_knockout_grid.py --name blocks \
        --conditions none single0-13_top25pct single0-13_top50pct single0-13_top75pct \
                     single0-25_top25pct dc_top50pct single0-25_top75pct dc_all all all+txt
"""

import argparse
import json
import math
from pathlib import Path

from make_grid import draw_page, slug_to_text, IMAGE_SUFFIXES  # scripts/ is on sys.path when run directly

DEFAULT_CONDITIONS = ["none", "top_k5", "top_k10", "top_k20", "top_k50", "top_k100", "all", "all+txt"]


def parse_args():
    p = argparse.ArgumentParser(description="Grid of knockout outputs: rows = images, columns = conditions")
    p.add_argument("--images_dir", type=str, default="datasets/style_transfer_512",
                   help="Folder of reference images; its name is the group folder under each prompt")
    p.add_argument("--images", type=str, nargs="*", default=None,
                   help="Only these image names (without extension); default: all in --images_dir")
    p.add_argument("--conditions", type=str, nargs="+", default=DEFAULT_CONDITIONS,
                   help="Condition folders under --knockout_root, in column order")
    p.add_argument("--prompts", type=str, nargs="*", default=None,
                   help="Prompt slugs; default: every prompt folder found under the first condition")
    p.add_argument("--knockout_root", type=str, default="knockout")
    p.add_argument("--out_dir", type=str, default="grids/knockout")
    p.add_argument("--name", type=str, default="",
                   help="Suffix for the output file names, to keep grids with different columns apart")
    p.add_argument("--cell_size", type=int, default=192, help="Pixels per cell")
    p.add_argument("--rows_per_page", type=int, default=0, help="Rows per output image (0 = all in one)")
    return p.parse_args()


def column_header(root, cond):
    meta_path = root / cond / "heads.json"
    text = cond
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        text += f"\n{meta['num_heads']} heads"
        if meta.get("text_blocked_all_heads_in"):
            text += f"\n+ text→ref, all heads {meta['text_blocked_all_heads_in']}"
        elif meta.get("block_text"):
            text += " + text→ref"
    elif cond == "none":
        text += "\nno knockout"
    return text


def main():
    args = parse_args()
    root = Path(args.knockout_root)
    images_dir = Path(args.images_dir)
    group = images_dir.resolve().name

    images = sorted(f for f in images_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
    if args.images:
        wanted = set(args.images)
        images = [f for f in images if f.stem in wanted]
        missing = wanted - {f.stem for f in images}
        if missing:
            print(f"Warning: images not found in {images_dir}: {sorted(missing)}", flush=True)
    if not images:
        raise SystemExit(f"No images found in {images_dir}")

    missing_conds = [c for c in args.conditions if not (root / c).is_dir()]
    if missing_conds:
        print(f"Warning: no folder for conditions {missing_conds} (shown as gray cells)", flush=True)

    if args.prompts:
        slugs = args.prompts
    else:
        first = next((root / c for c in args.conditions if (root / c).is_dir()), None)
        if first is None:
            raise SystemExit(f"None of the conditions exist under {root}")
        slugs = sorted(d.name for d in first.iterdir() if d.is_dir())
    print(f"{len(images)} images | {len(args.conditions)} conditions | prompts: {', '.join(slugs)}", flush=True)

    headers = {c: column_header(root, c) for c in args.conditions}
    suffix = f"_{args.name}" if args.name else ""
    for slug in slugs:
        columns = [f"Reference\n{slug_to_text(slug)}"] + [headers[c] for c in args.conditions]
        rows = []
        for img in images:
            paths = [img]
            for c in args.conditions:
                f = root / c / slug / group / f"{img.stem}_output.png"
                paths.append(f if f.is_file() else None)
            rows.append((img.stem, paths))

        n_missing = sum(p is None for _, paths in rows for p in paths)
        if n_missing:
            print(f"  {slug}: {n_missing} cells missing (shown in gray)", flush=True)

        out = Path(args.out_dir) / f"{slug}{suffix}.png"
        per_page = args.rows_per_page if args.rows_per_page > 0 else len(rows)
        n_pages = math.ceil(len(rows) / per_page)
        for p in range(n_pages):
            page_rows = rows[p * per_page:(p + 1) * per_page]
            page_out = out if n_pages == 1 else out.with_name(f"{out.stem}_p{p + 1}{out.suffix}")
            draw_page(page_rows, columns, args.cell_size, page_out)


if __name__ == "__main__":
    main()
