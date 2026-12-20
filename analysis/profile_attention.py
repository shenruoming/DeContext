#!/usr/bin/env python
# coding=utf-8
# Used generative AI to help implement this
"""
Profile how much each Flux Kontext attention head reads from the context
(reference) image during a real style-transfer run.

For every denoising step, transformer block (19 double + 38 single = 57 layers)
and attention head (24), we record, averaged over the target-image queries:

    ctx_mass         attention weight on context-image keys (DeContext's
                     "context proportion", but per head and for all blocks)
    txt_mass         attention weight on text keys
    tgt_mass         attention weight on target-image keys
                     (the three masses sum to 1)

How it works: every block's attention processor is replaced by a copy of
diffusers' FluxAttnProcessor (diffusers 0.35.2) that runs the normal attention
unchanged and also computes the statistics above from the real q, k (after
RoPE). Unlike DeContext's hooks on norm_q / norm_k, this includes the text keys
in double blocks, so the softmax is over the full sequence everywhere.

Sequence layout inside every attention call (both block types):
    [ text (max_sequence_length) | target (H/16 * W/16) | context (rest) ]

Generation settings match inference/kontext_inference.py (512x512, 28 steps,
guidance 3.5, seed 42), so the saved output images should match outputs/clean.

Outputs, one per (image, prompt):
    <out_root>/<tag>/<prompt slug>/<group>/<stem>.pt          statistics
    <out_root>/<tag>/<prompt slug>/<group>/<stem>_output.png  generated image
where <group> is the image's parent folder. The .pt file holds a dict:
    stats       float32 tensor [num_steps, 57, 24, 3]
                (.pt files made before ctx_value_share was removed have 4 metrics;
                analyze_profiles.py keeps only the three masses)
    metrics     names of the last dimension
    layers      names of the layer dimension ("double_0" ... "single_37")
    timesteps   transformer timestep at each step (0-1000 scale)
    image, prompt, n_txt, n_tgt, n_ctx, seed, ...

Example:
    python analysis/profile_attention.py --tag clean \
        --images datasets/style_transfer_512

Provenance (see the "Source:" comments on each block):
    - ProfilingFluxAttnProcessor.__call__ is copied from diffusers 0.35.2
      FluxAttnProcessor.__call__ (src/diffusers/models/transformers/transformer_flux.py,
      Apache-2.0); the only addition is the recorder.record(...) call.
    - The ctx_mass definition (softmax of target queries over all keys, summed over the
      context keys) follows DeContext's compute_context_proportion
      (attack/attack_Flux_Kontext/attack_decontext.py); the code here is a separate
      per-head implementation that also adds txt_mass and tgt_mass.
    - pool_prompts imports get_style_prompt_pool from attack_decontext_style.py (this project).
    - Everything else (recorder, step counting, loops, I/O, CLI) was written for this project.
"""

import argparse
import os
import re
import sys
from pathlib import Path

import torch
from diffusers import FluxKontextPipeline
from diffusers.utils import load_image
import diffusers.models.transformers.transformer_flux as tf


METRICS = ["ctx_mass", "txt_mass", "tgt_mass"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

# Held-out evaluation prompts
DEFAULT_PROMPTS = [
    "Using this style, draw a cat sitting under a tree.",
    "Using this style, draw a man riding a bike.",
]


# Source: written for this project.
class AttentionRecorder:
    """Holds the statistics buffer for one pipeline call."""

    def __init__(self, num_layers, num_heads, head_chunk):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_chunk = head_chunk
        self.active = False
        self.reset(0, 0, 0)

    def reset(self, num_steps, n_txt, n_tgt):
        self.n_txt = n_txt
        self.n_tgt = n_tgt
        self.n_ctx = None
        self.step = -1
        self.timesteps = []
        self.stats = torch.zeros(num_steps, self.num_layers, self.num_heads, len(METRICS))

    def transformer_pre_hook(self, module, args, kwargs):
        # Called once per transformer forward = once per denoising step
        if self.active:
            self.step += 1
            t = kwargs.get("timestep")
            self.timesteps.append(float(t.flatten()[0].item()) * 1000.0 if t is not None else float("nan"))

    # The ctx_mass computation below (softmax of the target
    # queries over ALL keys, then the sum over context keys) follows the definition in DeContext's
    # compute_context_proportion, but is a
    # separate implementation: it keeps each head separate instead of averaging over heads, runs
    # on every block, takes q/k after RoPE from inside the attention processor, and adds
    # txt_mass and tgt_mass.
    # used GenAI to implement code to record attention masses. Adapted DeContext code to compute attention masses
    @torch.no_grad()
    def record(self, layer_idx, query, key):
        """query/key: [B, S, H, D], after norm and RoPE."""
        S = query.shape[1]
        n_txt, n_tgt = self.n_txt, self.n_tgt
        n_ctx = S - n_txt - n_tgt
        if n_ctx <= 0:
            raise RuntimeError(f"Bad sequence split: S={S}, n_txt={n_txt}, n_tgt={n_tgt}")
        self.n_ctx = n_ctx
        segments = [(0, n_txt), (n_txt, n_txt + n_tgt), (n_txt + n_tgt, S)]  # txt, tgt, ctx

        scale = query.shape[-1] ** -0.5
        q_tgt = query[:, n_txt:n_txt + n_tgt].transpose(1, 2).float()  # [B, H, Nt, D]
        k = key.transpose(1, 2).float()                                # [B, H, S, D]

        H = query.shape[2]
        for h0 in range(0, H, self.head_chunk):
            hs = slice(h0, min(h0 + self.head_chunk, H))
            attn = torch.softmax(q_tgt[:, hs] @ k[:, hs].transpose(-1, -2) * scale, dim=-1)  # [B, h, Nt, S]

            masses = [attn[..., a:b].sum(dim=-1) for a, b in segments]  # each [B, h, Nt]
            txt_mass, tgt_mass, ctx_mass = [m.mean(dim=(0, 2)) for m in masses]  # [h]
            row = torch.stack([ctx_mass, txt_mass, tgt_mass], dim=-1)  # [h, 3]
            self.stats[self.step, layer_idx, hs] = row.cpu()
            del attn, masses


# Source: subclass of diffusers' FluxAttnProcessor. __call__ is copied from diffusers 0.35.2
# FluxAttnProcessor.__call__ and uses its helpers (_get_qkv_projections, apply_rotary_emb, dispatch_attention_fn)
class ProfilingFluxAttnProcessor(tf.FluxAttnProcessor):
    """Same computation as diffusers 0.35.2 FluxAttnProcessor, plus a call to the recorder."""

    def __init__(self, recorder, layer_idx):
        super().__init__()
        self.recorder = recorder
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

        # Added for this project (not in diffusers): record statistics from the real q/k
        if self.recorder.active:
            self.recorder.record(self.layer_idx, query, key)

        # From here on: unchanged diffusers 0.35.2 FluxAttnProcessor code

        hidden_states = tf.dispatch_attention_fn(
            query, key, value, attn_mask=attention_mask, backend=self._attention_backend
        )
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


# Source: written for this project (uses diffusers' Attention.set_processor).
def install_processors(transformer, recorder):
    """Swap in profiling processors. Returns the layer names in index order."""
    layers = []
    for i, block in enumerate(transformer.transformer_blocks):
        block.attn.set_processor(ProfilingFluxAttnProcessor(recorder, len(layers)))
        layers.append(f"double_{i}")
    for i, block in enumerate(transformer.single_transformer_blocks):
        block.attn.set_processor(ProfilingFluxAttnProcessor(recorder, len(layers)))
        layers.append(f"single_{i}")
    return layers


# Source: written for this project (same slug rule as jobs/clean_inference.slurm).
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
            print(f"Not found, skipping: {p}")
    return images


# Source: written for this project; the prompt pool itself comes from get_style_prompt_pool
# in attack/attack_Flux_Kontext/attack_decontext_style.py (imported, not copied).
def pool_prompts(k):
    """k evenly spaced prompts from the DeContext style prompt pool."""
    attack_dir = Path(__file__).resolve().parent.parent / "attack" / "attack_Flux_Kontext"
    sys.path.insert(0, str(attack_dir))
    from attack_decontext_style import get_style_prompt_pool
    pool = get_style_prompt_pool()
    if k >= len(pool):
        return pool
    step = len(pool) / k
    return [pool[int(i * step)] for i in range(k)]


def print_top_heads(stats, layers, k=10):
    mean = stats.mean(dim=0)  # [L, H, M]
    flat = mean[..., 0].flatten()  # ctx_mass
    top = torch.topk(flat, k)
    H = mean.shape[1]
    desc = ", ".join(f"{layers[i // H]}/h{i % H}={v:.3f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
    print(f"  top ctx_mass (mean over steps): {desc}")
    per_layer = mean[..., 0].mean(dim=1)
    print("  ctx_mass per layer (mean over heads, steps): "
          + " ".join(f"{n}={v:.3f}" for n, v in zip(layers, per_layer.tolist())))


def parse_args():
    parser = argparse.ArgumentParser(description="Per-head context-attention profiling for Flux Kontext")
    parser.add_argument("--images", nargs="+", required=True,
                        help="Image files and/or directories (non-recursive)")
    parser.add_argument("--tag", type=str, required=True,
                        help="Name of this image set, e.g. clean or art_style")
    parser.add_argument("--prompts", nargs="*", default=DEFAULT_PROMPTS,
                        help="Style-transfer prompts (default: the two held-out eval prompts)")
    parser.add_argument("--num_pool_prompts", type=int, default=0,
                        help="Also use this many prompts from the DeContext style prompt pool")
    parser.add_argument("--out_root", type=str, default="./profiles")
    parser.add_argument("--model_path", type=str, default="black-forest-labs/FLUX.1-Kontext-dev")
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--head_chunk", type=int, default=8,
                        help="Heads processed at once when computing statistics (lower = less GPU memory)")
    parser.add_argument("--force", action="store_true", help="Redo runs whose .pt file already exists")
    return parser.parse_args()


# Source: written for this project. Generation settings match inference/kontext_inference.py;
# the pipeline call itself is diffusers' FluxKontextPipeline.
def main():
    args = parse_args()
    device = "cuda"

    images = collect_images(args.images)
    prompts = list(args.prompts)
    if args.num_pool_prompts > 0:
        prompts += [p for p in pool_prompts(args.num_pool_prompts) if p not in prompts]
    print(f"{len(images)} images x {len(prompts)} prompts, tag={args.tag}")
    for p in prompts:
        print(f"  prompt: {p}")

    print(f"Loading model: {args.model_path}")
    pipe = FluxKontextPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    transformer = pipe.transformer

    num_layers = len(transformer.transformer_blocks) + len(transformer.single_transformer_blocks)
    num_heads = transformer.transformer_blocks[0].attn.heads
    recorder = AttentionRecorder(num_layers, num_heads, args.head_chunk)
    layers = install_processors(transformer, recorder)
    transformer.register_forward_pre_hook(recorder.transformer_pre_hook, with_kwargs=True)

    n_tgt = (args.height // 16) * (args.width // 16)

    for img_path in images:
        group = img_path.parent.name
        context_image = load_image(str(img_path))
        for prompt in prompts:
            out_dir = Path(args.out_root) / args.tag / slugify(prompt) / group
            out_pt = out_dir / f"{img_path.stem}.pt"
            if out_pt.exists() and not args.force:
                print(f"Exists, skipping: {out_pt}")
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n{img_path} | {prompt}")

            recorder.reset(args.num_inference_steps, args.max_sequence_length, n_tgt)
            recorder.active = True
            generator = torch.Generator(device=device).manual_seed(args.seed)
            with torch.no_grad():
                image = pipe(
                    image=context_image,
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
            recorder.active = False

            n_steps = recorder.step + 1
            if n_steps != args.num_inference_steps:
                print(f"  warning: recorded {n_steps} transformer calls, expected {args.num_inference_steps}")
            stats = recorder.stats[:n_steps].clone()

            image.save(out_dir / f"{img_path.stem}_output.png")
            torch.save({
                "stats": stats,
                "metrics": METRICS,
                "layers": layers,
                "timesteps": recorder.timesteps,
                "image": str(img_path),
                "prompt": prompt,
                "tag": args.tag,
                "n_txt": recorder.n_txt,
                "n_tgt": recorder.n_tgt,
                "n_ctx": recorder.n_ctx,
                "seed": args.seed,
                "guidance_scale": args.guidance_scale,
                "num_inference_steps": args.num_inference_steps,
            }, out_pt)
            print(f"  saved {out_pt} (n_txt={recorder.n_txt}, n_tgt={recorder.n_tgt}, n_ctx={recorder.n_ctx})")
            print_top_heads(stats, layers)

    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
