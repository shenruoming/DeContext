#!/usr/bin/env python
"""
Center-crop every image in a flat folder to a fixed resolution.

    <src_dir>/<name>.<ext>  ->  <dst_dir>/<name>.png

Uses exactly the resize/crop that AdversarialDataset in attack_decontext.py applies
(RGB convert -> Resize(short side, bilinear) -> CenterCrop), so running the attack on
<dst_dir> makes its own resize a no-op, and the clean baseline can use the very same
pixels. Crops are saved as PNG (lossless). crop_manifest.json records the settings
and the source -> crop filename mapping.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from torchvision import transforms

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}   # same set AdversarialDataset accepts


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src_dir", type=str, required=True)
    p.add_argument("--dst_dir", type=str, required=True)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--overwrite", action="store_true",
                   help="Allow writing into a non-empty dst_dir.")
    return p.parse_args()


def main():
    args = parse_args()
    src, dst = Path(args.src_dir), Path(args.dst_dir)

    files = sorted(f for f in src.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        sys.exit(f"No .jpg/.jpeg/.png images found in {src}")

    stems = [f.stem for f in files]
    dupes = sorted({s for s in stems if stems.count(s) > 1})
    if dupes:
        sys.exit(f"These names would collide as PNGs (same name, different extension): {dupes}")

    if dst.exists() and any(dst.iterdir()) and not args.overwrite:
        sys.exit(f"{dst} is not empty; pass --overwrite to write into it anyway.")
    dst.mkdir(parents=True, exist_ok=True)

    # Same spatial ops as AdversarialDataset (minus ToTensor/Normalize).
    crop = transforms.Compose([
        transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(args.resolution),
    ])

    mapping = []
    for i, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        out_name = f"{f.stem}.png"
        crop(img).save(dst / out_name)
        mapping.append({"source": f.name, "crop": out_name,
                        "orig_width": img.width, "orig_height": img.height})
        print(f"[{i + 1}/{len(files)}] {f.name} -> {out_name}", flush=True)

    with open(dst / "crop_manifest.json", "w") as fh:
        json.dump({
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "script": "scripts/crop_folder.py",
            "args": vars(args),
            "transform": f"RGB -> Resize({args.resolution}, bilinear, short side) "
                         f"-> CenterCrop({args.resolution}) -> PNG",
            "num_images": len(files),
            "images": mapping,
        }, fh, indent=2)

    print(f"Saved {len(files)} crops to {dst}", flush=True)


if __name__ == "__main__":
    main()
