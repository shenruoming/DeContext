#!/usr/bin/env python
# coding=utf-8
# Used generative AI to help implement this
"""
Attention-knockout ablations for Flux Kontext style transfer.

For each knocked-out (layer, head), at every denoising step, the attention from
target-image queries to context (reference) image keys is set to -inf before the
softmax, so those weights become 0 and the head's attention is renormalized over
the text and target keys. Everything else is unchanged: other heads, the knocked-out
head's attention to text/target keys, and text / context queries (text -> context
attention stays open, matching the scope of DeContext's objective).

Conditions (head sets are nested: the K=5 set is contained in the K=10 set, etc.):
    none              no knockout (baseline from the same code path)
    top_k<K>          top-K heads by --rank_by in --heads_csv
    top_nod0_k<K>     top-K heads excluding layer double_0
    random<d>_k<K>    K heads drawn uniformly at random (draw d = 0, 1, ...)
    all               every head in every layer (no access to the context image)
    dc_top50pct       in each of the single blocks DeContext optimizes (single 0-25), the top
                      half of its heads (12 of 24) by --rank_by: 312 heads
    dc_all            every head in single blocks 0-25 (624 heads), i.e. DeContext's full scope
    <type><a>-<b>_top<P>pct, <type><a>-<b>_all
                      built on request when passed to --only, for any block range, e.g.
                      single0-13_top50pct = top 12 of 24 heads in each of single blocks 0-13
                      (inclusive); single0-13_all = every head in those blocks.
                      single0-25_top50pct / single0-25_all are the same as dc_top50pct / dc_all.
    <condition>+txt   any condition above with "+txt" appended (passed to --only), e.g. all+txt
                      or top_k50+txt: the same heads, but text queries -> context keys are
                      also blocked in those heads, closing the context -> text -> target route.
    <condition>+txt=<range>
                      any condition with text -> context blocked in EVERY head of a block range
                      (passed to --only), e.g. single0-13_top50pct+txt=single0-13: target ->
                      context blocked in the top 50% heads of single 0-13, text -> context in all
                      heads of single 0-13. Selected heads outside the range only get target ->
                      context blocked. none+txt=single0-13 blocks text -> context only.

The masks are applied at every denoising step.

Generation settings match inference/kontext_inference.py and profile_attention.py
(512x512, 28 steps, guidance 3.5, seed 42).

Outputs:
    <out_root>/<condition>/heads.json                             heads knocked out in that condition
    <out_root>/<condition>/<prompt slug>/<group>/<stem>_output.png

Example (from DeContext/):
    python analysis/knockout.py --images datasets/style_transfer_512 \
        --heads_csv profiles/plots_2prompts/clean/heads.csv

Provenance (see the "Source:" comments on each block):
    - KnockoutFluxAttnProcessor.__call__ is copied from diffusers 0.35.2
      FluxAttnProcessor.__call__ (src/diffusers/models/transformers/transformer_flux.py,
      Apache-2.0); the added part re-runs the selected heads with an attention mask.
    - The sequence layout [text | target | context] and the target -> context attention it
      blocks are the quantities DeContext's compute_context_proportion measures
      (attack/attack_Flux_Kontext/attack_decontext.py); no DeContext code is copied.
    - Default block range for the dc_* conditions (single blocks 0-25) is DeContext's default.
    - Everything else (masks, conditions, head ranking from heads.csv, loops, I/O, CLI) was
      written for this project; install_processors/slugify/collect_images mirror
      analysis/profile_attention.py.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import FluxKontextPipeline
from diffusers.utils import load_image
import diffusers.models.transformers.transformer_flux as tf


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
DEFAULT_PROMPTS = [
    "Using this style, draw a cat sitting under a tree.",
    "Using this style, draw a man riding a bike.",
]


# Source: written for this project (attention masks built with plain torch).
class KnockoutState:
    """Shared by all processors: which heads to knock out and the sequence layout."""

    def __init__(self):
        self.heads = {}        # layer index -> LongTensor of heads with target -> context blocked
        self.block_text = False  # "+txt": also block text -> context in those same heads
        self.text_rest = {}    # "+txt=<range>": layer index -> LongTensor of the heads NOT in
                               # self.heads, which get text -> context blocked only
        self.text_layers = set()  # layer indices of the "+txt=<range>" blocks
        self.n_txt = 0
        self.n_tgt = 0
        self._masks = {}

    def mask(self, S, device, block_target, block_text):
        """Bool [S, S] mask, True = may attend. Optionally blocks target queries -> context
        keys and/or text queries -> context keys."""
        key = (S, self.n_txt, self.n_tgt, block_target, block_text, device)
        if key not in self._masks:
            m = torch.ones(S, S, dtype=torch.bool, device=device)
            t0, t1 = self.n_txt, self.n_txt + self.n_tgt
            if S - t1 <= 0:
                raise RuntimeError(f"Bad sequence split: S={S}, n_txt={self.n_txt}, n_tgt={self.n_tgt}")
            if block_target:
                m[t0:t1, t1:] = False
            if block_text:
                m[:t0, t1:] = False
            self._masks[key] = m
        return self._masks[key]


# Source: subclass of diffusers' FluxAttnProcessor. __call__ is copied from diffusers 0.35.2
# FluxAttnProcessor.__call__ (src/diffusers/models/transformers/transformer_flux.py, Apache-2.0)
# and uses its helpers (_get_qkv_projections, apply_rotary_emb, dispatch_attention_fn)
class KnockoutFluxAttnProcessor(tf.FluxAttnProcessor):
    """Same computation as diffusers 0.35.2 FluxAttnProcessor, except that the selected
    heads are recomputed with target -> context attention blocked."""

    def __init__(self, state, layer_idx):
        super().__init__()
        self.state = state
        self.layer_idx = layer_idx

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        query, key, value, encoder_query, encoder_key, encoder_value = tf._get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if attn.added_kv_proj_dim is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))

            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)

            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        if image_rotary_emb is not None:
            query = tf.apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = tf.apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        hidden_states = tf.dispatch_attention_fn(
            query, key, value, attn_mask=attention_mask, backend=self._attention_backend
        )  # [B, S, H, D]

        # used GenAI to implement: masking attention heads
        # Recompute only the affected heads, each group with its own mask
        S = query.shape[1]
        in_text_range = self.layer_idx in self.state.text_layers
        groups = []
        heads = self.state.heads.get(self.layer_idx)
        if heads is not None:
            # selected heads: target -> context blocked (+ text -> context with +txt / in a +txt range)
            groups.append((heads, self.state.mask(S, query.device, True, self.state.block_text or in_text_range)))
        rest = self.state.text_rest.get(self.layer_idx)
        if rest is not None:
            # other heads in a +txt=<range> block: text -> context blocked only
            groups.append((rest, self.state.mask(S, query.device, False, True)))
        if groups:
            hidden_states = hidden_states.clone()
        for head_idx, mask in groups:
            idx = head_idx.to(query.device)
            q = query.index_select(2, idx).transpose(1, 2)  # [B, S, h, D] -> [B, h, S, D]
            k = key.index_select(2, idx).transpose(1, 2)
            v = value.index_select(2, idx).transpose(1, 2)
            ko = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # [B, h, S, D]
            hidden_states[:, :, idx] = ko.transpose(1, 2).to(hidden_states.dtype)
        # ---- End of added code; the rest is unchanged diffusers 0.35.2 FluxAttnProcessor code ----

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1
            )
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

            return hidden_states, encoder_hidden_states
        else:
            return hidden_states


def install_processors(transformer, state):
    layers = []
    for i, block in enumerate(transformer.transformer_blocks):
        block.attn.set_processor(KnockoutFluxAttnProcessor(state, len(layers)))
        layers.append(f"double_{i}")
    for i, block in enumerate(transformer.single_transformer_blocks):
        block.attn.set_processor(KnockoutFluxAttnProcessor(state, len(layers)))
        layers.append(f"single_{i}")
    return layers


# ----------------------------------------------------------------------------- conditions
# Source: everything from here to the end of the file was written for this project.
# ranked_heads reads heads.csv from analysis/analyze_profiles.py; slugify and collect_images
# are the same as in analysis/profile_attention.py; generation settings in main() match
# inference/kontext_inference.py (the pipeline call is diffusers' FluxKontextPipeline).

def ranked_heads(heads_csv, rank_by):
    with open(heads_csv) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r[f"rank_{rank_by}"]))
    return [(r["layer"], int(r["head"])) for r in rows]


def build_conditions(ranked, layers, num_heads, ks, kinds, random_draws, random_seed):
    conds = {}
    if "none" in kinds:
        conds["none"] = []
    if "top" in kinds:
        for k in ks:
            conds[f"top_k{k}"] = ranked[:k]
    if "top_nod0" in kinds:
        nod0 = [h for h in ranked if h[0] != "double_0"]
        for k in ks:
            conds[f"top_nod0_k{k}"] = nod0[:k]
    if "random" in kinds:
        all_heads = [(l, h) for l in layers for h in range(num_heads)]
        for d in range(random_draws):
            perm = np.random.default_rng(random_seed + d).permutation(len(all_heads))
            for k in ks:
                conds[f"random{d}_k{k}"] = [all_heads[i] for i in perm[:k]]
    if "all" in kinds:
        conds["all"] = [(l, h) for l in layers for h in range(num_heads)]
    # Restricted to the single blocks DeContext optimizes by default (single 0-25)
    dc_layers = [l for l in layers if l.startswith("single_") and int(l.split("_")[1]) < 26]
    if "dc_top50pct" in kinds:
        # Top half of the heads in each block, by rank (ranked is already sorted)
        per_block = num_heads // 2
        conds["dc_top50pct"] = [h for l in dc_layers for h in [r for r in ranked if r[0] == l][:per_block]]
    if "dc_all" in kinds:
        conds["dc_all"] = [(l, h) for l in dc_layers for h in range(num_heads)]
    return conds


TXT_SUFFIX = "+txt"
TXT_RANGE_SEP = "+txt="
BLOCK_RANGE = re.compile(r"^(single|double)(\d+)-(\d+)$")
BLOCK_COND = re.compile(r"^((?:single|double)\d+-\d+)_(?:top(\d+)pct|all)$")


def range_layers(spec, layers):
    """Layer names in a block range like single0-13 (inclusive), or None if not of that form."""
    m = BLOCK_RANGE.match(spec)
    if not m:
        return None
    kind, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
    return [l for l in layers if l.startswith(kind + "_") and lo <= int(l.split("_")[1]) <= hi]


def block_range_condition(name, ranked, layers, num_heads):
    """Conditions named like single0-13_top50pct or double2-5_all (block range inclusive).
    top<P>pct: the top P% of heads (by rank) in each block of the range; all: every head.
    Returns None if the name does not have this form."""
    m = BLOCK_COND.match(name)
    if not m:
        return None
    block_layers, pct = range_layers(m.group(1), layers), m.group(2)
    if pct is None:
        return [(l, h) for l in block_layers for h in range(num_heads)]
    per_block = max(1, round(num_heads * int(pct) / 100))
    return [r for l in block_layers for r in [x for x in ranked if x[0] == l][:per_block]]


def parse_condition_name(name):
    """Split a condition name into (base head set, block_text, text range or None).
        <base>                 target -> context blocked in the base heads
        <base>+txt             ... and text -> context blocked in the same heads
        <base>+txt=single0-13  ... and text -> context blocked in ALL heads of single 0-13
    """
    if TXT_RANGE_SEP in name:
        base, text_range = name.split(TXT_RANGE_SEP, 1)
        return base, False, text_range
    if name.endswith(TXT_SUFFIX):
        return name[:-len(TXT_SUFFIX)], True, None
    return name, False, None


def set_heads(state, head_list, layers, num_heads, block_text=False, text_range_layers=()):
    lidx = {name: i for i, name in enumerate(layers)}
    per_layer = {}
    for layer, head in head_list:
        per_layer.setdefault(lidx[layer], []).append(head)
    state.heads = {l: torch.tensor(sorted(h), dtype=torch.long) for l, h in per_layer.items()}
    state.block_text = block_text
    state.text_layers = {lidx[l] for l in text_range_layers}
    state.text_rest = {}
    for l in state.text_layers:
        rest = sorted(set(range(num_heads)) - set(per_layer.get(l, [])))
        if rest:
            state.text_rest[l] = torch.tensor(rest, dtype=torch.long)


# ----------------------------------------------------------------------------- main

def slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def collect_images(paths):
    images = []
    for p in paths:
        p = Path(p).resolve()
        if p.is_dir():
            images += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        elif p.is_file():
            images.append(p)
        else:
            print(f"Not found, skipping: {p}", flush=True)
    return images


def parse_args():
    p = argparse.ArgumentParser(description="Attention-knockout ablations for Flux Kontext")
    p.add_argument("--images", nargs="+", required=True, help="Image files and/or directories (non-recursive)")
    p.add_argument("--heads_csv", type=str, default="./profiles/plots_2prompts/clean/heads.csv",
                   help="heads.csv from analyze_profiles.py, used to rank heads")
    p.add_argument("--rank_by", type=str, default="ctx_mass", choices=["ctx_mass"])
    p.add_argument("--ks", nargs="+", type=int, default=[5, 10, 20, 50, 100])
    kinds = ["none", "top", "top_nod0", "random", "all", "dc_top50pct", "dc_all"]
    p.add_argument("--kinds", nargs="+", default=kinds, choices=kinds)
    p.add_argument("--only", nargs="*", default=None,
                   help="Run only these condition names (e.g. top_k5 random0_k50)")
    p.add_argument("--random_draws", type=int, default=2)
    p.add_argument("--random_seed", type=int, default=0)
    p.add_argument("--prompts", nargs="*", default=DEFAULT_PROMPTS)
    p.add_argument("--out_root", type=str, default="./knockout")
    p.add_argument("--model_path", type=str, default="black-forest-labs/FLUX.1-Kontext-dev")
    p.add_argument("--guidance_scale", type=float, default=3.5)
    p.add_argument("--num_inference_steps", type=int, default=28)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--max_sequence_length", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="Redo runs whose output already exists")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda"
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    images = collect_images(args.images)
    print(f"Loading model: {args.model_path}", flush=True)
    t0 = time.time()
    pipe = FluxKontextPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    print(f"Model loaded in {time.time() - t0:.0f}s", flush=True)

    transformer = pipe.transformer
    state = KnockoutState()
    layers = install_processors(transformer, state)
    num_heads = transformer.transformer_blocks[0].attn.heads

    ranked = ranked_heads(args.heads_csv, args.rank_by)
    conds = build_conditions(ranked, layers, num_heads, args.ks, args.kinds, args.random_draws, args.random_seed)
    if args.only:
        for name in args.only:
            if name not in conds:
                # "<condition>+txt" / "<condition>+txt=<range>": same heads as <condition>
                base, _, text_range = parse_condition_name(name)
                if text_range is not None and range_layers(text_range, layers) is None:
                    continue  # bad range -> reported as unknown below
                heads = conds.get(base)
                if heads is None:
                    heads = block_range_condition(base, ranked, layers, num_heads)
                if heads is not None:
                    conds[name] = heads
        missing = set(args.only) - set(conds)
        if missing:
            print(f"Unknown condition names in --only: {sorted(missing)}", flush=True)
        conds = {k: v for k, v in conds.items() if k in args.only}

    # Record each condition's head set in its own folder (one file per condition, so
    # parallel jobs running different conditions never write the same file)
    for name, heads in conds.items():
        cond_dir = out_root / name
        cond_dir.mkdir(parents=True, exist_ok=True)
        _, block_text, text_range = parse_condition_name(name)
        (cond_dir / "heads.json").write_text(json.dumps({
            "condition": name,
            "num_heads": len(heads),
            "block_text": block_text,                  # text -> context also blocked in these heads
            "text_blocked_all_heads_in": text_range,   # text -> context blocked in every head here
            "num_text_blocked_heads": len(range_layers(text_range, layers)) * num_heads if text_range else (
                len(heads) if block_text else 0),
            "heads": [f"{l}/h{h}" for l, h in heads],
            "heads_csv": str(Path(args.heads_csv).resolve()),
            "rank_by": args.rank_by,
            "random_seed": args.random_seed,
        }, indent=1))

    n_runs = len(conds) * len(args.prompts) * len(images)
    print(f"{len(conds)} conditions x {len(args.prompts)} prompts x {len(images)} images = {n_runs} runs", flush=True)
    for name, heads in conds.items():
        print(f"  {name}: {len(heads)} heads", flush=True)

    state.n_txt = args.max_sequence_length
    state.n_tgt = (args.height // 16) * (args.width // 16)

    done = 0
    for name, heads in conds.items():
        _, block_text, text_range = parse_condition_name(name)
        set_heads(state, heads, layers, num_heads, block_text,
                  range_layers(text_range, layers) if text_range else ())
        for prompt in args.prompts:
            for img_path in images:
                done += 1
                out_dir = out_root / name / slugify(prompt) / img_path.parent.name
                out_png = out_dir / f"{img_path.stem}_output.png"
                if out_png.exists() and not args.force:
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                t = time.time()
                generator = torch.Generator(device=device).manual_seed(args.seed)
                image = pipe(
                    image=load_image(str(img_path)),
                    prompt=prompt,
                    guidance_scale=args.guidance_scale,
                    width=args.width,
                    height=args.height,
                    max_area=args.width * args.height,
                    _auto_resize=False,
                    num_inference_steps=args.num_inference_steps,
                    max_sequence_length=args.max_sequence_length,
                    generator=generator,
                ).images[0]
                image.save(out_png)
                print(f"[{done}/{n_runs}] {name} | {img_path.stem} | {slugify(prompt)} | {time.time() - t:.1f}s",
                      flush=True)

    state.heads = {}
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
