#!/usr/bin/env python
# coding=utf-8
"""
FLUX Kontext Adversarial Attack - Context Suppression
Minimizes attention weight proportion allocated to context image.

Head selection (optional; without these flags the attack is the original DeContext,
all 24 heads of single blocks 0-25):
    --head_blocks single0-13      single blocks whose attention enters the loss (inclusive)
    --head_top_pct 50             per block, keep the top P% of heads (round(24*P/100))
    --heads_csv <heads.csv>       ranking from analysis/analyze_profiles.py
    --rank_by ctx_mass_mean       heads.csv column to rank by (higher = kept), e.g. ctx_mass_early
    --random_heads <seed>         control: random P% of heads per block instead of the top
The chosen heads are written to <output_dir>/heads.json.

Text -> reference term (optional; off unless --text_heads is given):
    --text_heads all|selected     all heads of --text_blocks, or the target term's selected heads
    --text_blocks single0-13      single blocks for the text term (default: the --head_blocks range)
    --text_weight 1.0             loss = 1 - (tgt_prop + text_weight * txt_prop)
"""

import argparse
import csv
import json
import logging
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm.auto import tqdm
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxKontextPipeline,
    FluxTransformer2DModel,
)
from diffusers.models.embeddings import apply_rotary_emb
from transformers import CLIPTokenizer, CLIPTextModel, T5TokenizerFast, T5EncoderModel
logger = get_logger(__name__)


class AdversarialDataset(Dataset):
    def __init__(self, condition_images_dir, prompts, resolution=512):
        self.condition_images_dir = Path(condition_images_dir)
        self.prompts = prompts 
        self.resolution = resolution

        self.cond_files = sorted([f for f in self.condition_images_dir.iterdir() 
                                 if f.suffix.lower() in ['.jpg', '.png', '.jpeg']])
        
        self.image_transforms = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
    
    def __len__(self):
        return len(self.cond_files)
    
    def __getitem__(self, idx):
        cond_path = self.cond_files[idx]
        
        cond_image = Image.open(cond_path).convert('RGB')
        cond_image = self.image_transforms(cond_image)
        
        return {
            'condition_image': cond_image,
            'cond_path': str(cond_path)
        }


def encode_prompt_flux_kontext(text_encoders, tokenizers, prompt, max_sequence_length=512, device=None):
    prompt = [prompt] if isinstance(prompt, str) else prompt
    
    text_inputs_clip = tokenizers[0](
        prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
    )
    with torch.no_grad():
        pooled_prompt_embeds = text_encoders[0](text_inputs_clip.input_ids.to(device)).pooler_output
    
    text_inputs_t5 = tokenizers[1](
        prompt, padding="max_length", max_length=max_sequence_length, truncation=True, return_tensors="pt"
    )
    with torch.no_grad():
        prompt_embeds = text_encoders[1](text_inputs_t5.input_ids.to(device))[0]
    
    text_ids = torch.zeros(prompt_embeds.shape[1], 3).to(device=device, dtype=prompt_embeds.dtype)
    return prompt_embeds, pooled_prompt_embeds, text_ids


def get_sigmas(timesteps, scheduler, n_dim=4, dtype=torch.float32, device=None):
    sigmas = scheduler.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = scheduler.timesteps.to(device)
    timesteps = timesteps.to(device)
    
    step_indices = []
    for t in timesteps:
        matches = (schedule_timesteps == t).nonzero()
        if len(matches) > 0:
            step_indices.append(matches[0].item())
        else:
            step_indices.append(torch.argmin(torch.abs(schedule_timesteps - t)).item())
    
    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


class AttentionHook:
    def __init__(self):
        self.qkv_normalized = {}
        self.hooks = []
    
    def register_hooks(self, transformer, selected_layers=None):
        if selected_layers is None:
            selected_layers = {
                'single_blocks': list(range(0, 26))
            }
        
        def create_norm_hook(layer_name, proj_type):
            def hook_fn(module, input, output):
                if output is not None and hasattr(output, 'shape'):
                    self.qkv_normalized[f"{layer_name}_{proj_type}"] = output.clone()
            return hook_fn
        
        for i in selected_layers.get('double_blocks', []):
            if i < len(transformer.transformer_blocks):
                block = transformer.transformer_blocks[i]
                if hasattr(block, 'attn'):
                    for proj_type, norm_layer in [('q', 'norm_q'), ('k', 'norm_k')]:
                        if hasattr(block.attn, norm_layer):
                            hook = getattr(block.attn, norm_layer).register_forward_hook(
                                create_norm_hook(f'double_{i}', proj_type)
                            )
                            self.hooks.append(hook)
        
        for i in selected_layers.get('single_blocks', []):
            if i < len(transformer.single_transformer_blocks):
                block = transformer.single_transformer_blocks[i]
                if hasattr(block, 'attn'):
                    for proj_type, norm_layer in [('q', 'norm_q'), ('k', 'norm_k')]:
                        if hasattr(block.attn, norm_layer):
                            hook = getattr(block.attn, norm_layer).register_forward_hook(
                                create_norm_hook(f'single_{i}', proj_type)
                            )
                            self.hooks.append(hook)
    
    def clear_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.qkv_normalized = {}


def compute_context_proportion(qkv_normalized_dict, image_rotary_emb, head_selection=None):
    """
    Compute proportion of attention weight allocated to context image.

    head_selection: optional {layer name (e.g. "single_5"): LongTensor of head indices}.
        For layers in it, only those heads enter the loss (selected before q @ k^T).

    Returns:
        context_prop: Average proportion across all layers [scalar]
    """
    freqs_cos, freqs_sin = image_rotary_emb
    proportions = []

    for layer_name in qkv_normalized_dict:
        if not layer_name.endswith('_q'):
            continue

        layer_base = layer_name.replace('_q', '')
        q_key = f"{layer_base}_q"
        k_key = f"{layer_base}_k"

        if q_key not in qkv_normalized_dict or k_key not in qkv_normalized_dict:
            continue

        q_norm = qkv_normalized_dict[q_key]
        k_norm = qkv_normalized_dict[k_key]

        # Keep only the selected heads ([B, S, H, D] -> [B, S, h, D]); RoPE is per head, so this commutes
        if head_selection is not None and layer_base in head_selection:
            idx = head_selection[layer_base].to(q_norm.device)
            q_norm = q_norm.index_select(2, idx)
            k_norm = k_norm.index_select(2, idx)

        batch_size, seq_len, heads, dim_head = q_norm.shape
        
        # Determine sequence structure 
        # (default with 512*512, the sequence length needs to be adjusted with context images of different resolutions)
        if 'double_' in layer_base:
            if seq_len != 2048:
                continue
            target_start, target_end = 0, 1024
            text_start, text_end = None, None
            context_start, context_end = 1024, 2048
        elif 'single_' in layer_base:
            if seq_len != 2560:
                continue
            target_start, target_end = 512, 1536
            text_start, text_end = 0, 512
            context_start, context_end = 1536, 2560
        else:
            continue
        
        # Apply RoPE
        q_with_rope = apply_rotary_emb(q_norm, image_rotary_emb, sequence_dim=1)
        k_with_rope = apply_rotary_emb(k_norm, image_rotary_emb, sequence_dim=1)
        
        # Compute full attention scores
        q_target_with_rope = q_with_rope[:, target_start:target_end, :, :]  # [B, 1024, H, D]
        q_target_with_rope = q_target_with_rope.permute(0, 2, 1, 3)  # [B, H, 1024, D]
        k_with_rope = k_with_rope.permute(0, 2, 1, 3)
        
        # print(q_target_with_rope.shape)
        target_attn_scores = q_target_with_rope @ k_with_rope.transpose(-2, -1) / math.sqrt(dim_head)  # [B, H, S, S]
        # print(target_attn_scores.shape)
        
        # Softmax over all keys (text + target + context)
        attn_weights = F.softmax(target_attn_scores, dim=-1)  # [B, H, 1024, S]

        # Extract context weights
        context_weights = attn_weights[:, :, :, context_start:context_end]  # [B, H, 1024, 1024]
          
        # Compute proportion: sum over context keys / total (which is 1 after softmax)
        context_prop_per_query = context_weights.sum(dim=-1)  # [B, H, 1024]
        
        # Average over heads and queries
        layer_prop = context_prop_per_query.mean()  # scalar

        proportions.append(layer_prop)
    
    if len(proportions) == 0:
        return torch.tensor(0.0)
    
    return torch.stack(proportions).mean()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, 
                       default="black-forest-labs/FLUX.1-Kontext-dev")
    parser.add_argument("--condition_images_dir", type=str, default="./example")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--eps", type=float, default=0.1)
    parser.add_argument("--attack_steps", type=int, default=800)
    parser.add_argument("--output_dir", type=str, default="./perturbed")
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--save_every", type=int, default=0,
                       help="Also save the perturbed image every N attack steps to <output_dir>/steps/ (0 = off)")
    # Head selection (all off by default = original DeContext)
    parser.add_argument("--head_blocks", type=str, default=None,
                       help="Single-block range whose attention enters the loss, e.g. single0-13 "
                            "(inclusive). Default: single0-25, the original DeContext layers")
    parser.add_argument("--head_top_pct", type=int, default=100,
                       help="Per block, keep the top P%% of heads, round(24*P/100) heads (100 = all heads)")
    parser.add_argument("--heads_csv", type=str, default=None,
                       help="heads.csv from analysis/analyze_profiles.py; needed when --head_top_pct < 100 "
                            "(unless --random_heads)")
    parser.add_argument("--rank_by", type=str, default="ctx_mass_mean",
                       help="heads.csv column to rank heads by, higher first (e.g. ctx_mass_mean, ctx_mass_early)")
    parser.add_argument("--random_heads", type=int, default=None,
                       help="Control: choose the P%% of heads per block at random with this seed, ignoring the ranking")
    add_text_objective_args(parser)
    return parser.parse_args()


HEAD_BLOCK_RANGE = re.compile(r"^single(\d+)-(\d+)$")

# used generative AI to help implement this
def select_heads(args, num_heads, num_single_blocks):
    """Resolve the head-selection flags.

    Returns (blocks, head_selection, info):
        blocks          single-block indices to hook
        head_selection  {"single_<i>": LongTensor of heads} or None (= all heads)
        info            dict saved to heads.json
    """
    spec = args.head_blocks or "single0-25"
    m = HEAD_BLOCK_RANGE.match(spec)
    if not m:
        raise ValueError(f"--head_blocks must look like single0-13, got {spec!r}")
    lo, hi = int(m.group(1)), int(m.group(2))
    if not (0 <= lo <= hi < num_single_blocks):
        raise ValueError(f"--head_blocks {spec}: need 0 <= start <= end < {num_single_blocks}")
    if not (0 < args.head_top_pct <= 100):
        raise ValueError("--head_top_pct must be in (0, 100]")
    blocks = list(range(lo, hi + 1))
    per_block = max(1, round(num_heads * args.head_top_pct / 100))

    info = {"head_blocks": spec, "head_top_pct": args.head_top_pct, "heads_per_block": per_block,
            "num_heads": per_block * len(blocks)}

    if per_block == num_heads:
        info["selection"] = "all"
        return blocks, None, info

    chosen = {}
    if args.random_heads is not None:
        rng = np.random.default_rng(args.random_heads)
        for b in blocks:
            chosen[f"single_{b}"] = sorted(rng.choice(num_heads, size=per_block, replace=False).tolist())
        info.update(selection="random", random_heads=args.random_heads)
    else:
        if args.heads_csv is None:
            raise ValueError("--heads_csv is required when --head_top_pct < 100 (or pass --random_heads)")
        with open(args.heads_csv) as f:
            rows = list(csv.DictReader(f))
        if not rows or args.rank_by not in rows[0]:
            raise ValueError(f"--rank_by {args.rank_by!r} is not a column of {args.heads_csv}")
        for b in blocks:
            layer_rows = [r for r in rows if r["layer"] == f"single_{b}"]
            if len(layer_rows) != num_heads:
                raise ValueError(f"{args.heads_csv}: expected {num_heads} heads for single_{b}, "
                                 f"found {len(layer_rows)}")
            layer_rows.sort(key=lambda r: float(r[args.rank_by]), reverse=True)
            chosen[f"single_{b}"] = sorted(int(r["head"]) for r in layer_rows[:per_block])
        info.update(selection="top", heads_csv=str(Path(args.heads_csv).resolve()), rank_by=args.rank_by)

    info["heads"] = chosen
    head_selection = {layer: torch.tensor(h, dtype=torch.long) for layer, h in chosen.items()}
    return blocks, head_selection, info


# ---------------------------------------------------------------------------
# Text -> reference objective (optional; off unless --text_heads is given)
#   loss = 1 - (tgt_prop + text_weight * txt_prop)
# where txt_prop is the attention mass that TEXT queries put on reference (context)
# keys, measured like compute_context_proportion does for target queries.
# Single blocks only: in double blocks the hooked norm_q / norm_k see only the image
# stream (text goes through norm_added_q / norm_added_k).
# ---------------------------------------------------------------------------

def add_text_objective_args(parser):
    parser.add_argument("--text_heads", type=str, default=None, choices=["all", "selected"],
                       help="Add the text->reference term. all: every head of --text_blocks; "
                            "selected: the same heads as the target term (--head_top_pct selection)")
    parser.add_argument("--text_blocks", type=str, default=None,
                       help="Single-block range for the text term, e.g. single0-13 (inclusive). "
                            "Default: the --head_blocks range. With --text_heads selected it must lie "
                            "inside --head_blocks")
    parser.add_argument("--text_weight", type=float, default=1.0,
                       help="Weight of the text term relative to the target term")


def select_text_heads(args, target_blocks, head_selection, num_single_blocks):
    """Resolve the text-objective flags.

    Returns (text_blocks, text_head_selection, info); info is None when the term is off.
        text_blocks          single-block indices whose text queries enter the loss
        text_head_selection  {"single_<i>": LongTensor of heads} or None (= all heads)
    """
    if args.text_heads is None:
        if args.text_blocks is not None:
            raise ValueError("--text_blocks needs --text_heads all|selected")
        return [], None, None

    spec = args.text_blocks or args.head_blocks or "single0-25"
    m = HEAD_BLOCK_RANGE.match(spec)
    if not m:
        raise ValueError(f"--text_blocks must look like single0-13, got {spec!r}")
    lo, hi = int(m.group(1)), int(m.group(2))
    if not (0 <= lo <= hi < num_single_blocks):
        raise ValueError(f"--text_blocks {spec}: need 0 <= start <= end < {num_single_blocks}")
    text_blocks = list(range(lo, hi + 1))

    info = {"text_heads": args.text_heads, "text_blocks": spec, "text_weight": args.text_weight}
    if args.text_heads == "all":
        return text_blocks, None, info

    # selected: reuse the target term's heads
    outside = sorted(set(text_blocks) - set(target_blocks))
    if outside:
        raise ValueError(f"--text_heads selected: text blocks {outside} are outside --head_blocks "
                         f"({args.head_blocks or 'single0-25'}), which have no head selection")
    if head_selection is None:
        return text_blocks, None, info          # target term uses all heads, so text does too
    text_head_selection = {f"single_{b}": head_selection[f"single_{b}"] for b in text_blocks}
    info["heads"] = {layer: h.tolist() for layer, h in text_head_selection.items()}
    return text_blocks, text_head_selection, info


def filter_layers(qkv_normalized_dict, layers):
    """Keep only the hooked q/k entries of the given layer names (e.g. {"single_3"})."""
    return {k: v for k, v in qkv_normalized_dict.items() if k.rsplit('_', 1)[0] in layers}


def compute_text_context_proportion(qkv_normalized_dict, image_rotary_emb, text_layers,
                                    text_head_selection=None):
    """Mean attention mass that text queries put on context (reference) keys.

    Single blocks only (sequence [text 0:512 | target 512:1536 | context 1536:2560] at 512x512).
    Softmax over all keys, sum over context keys, mean over text queries and heads, then over layers.
    """
    text_start, text_end = 0, 512
    context_start, context_end = 1536, 2560
    proportions = []

    for layer_base in sorted(text_layers):
        q_key, k_key = f"{layer_base}_q", f"{layer_base}_k"
        if q_key not in qkv_normalized_dict or k_key not in qkv_normalized_dict:
            continue
        q_norm = qkv_normalized_dict[q_key]
        k_norm = qkv_normalized_dict[k_key]
        if q_norm.shape[1] != 2560:
            continue
        dim_head = q_norm.shape[-1]

        if text_head_selection is not None and layer_base in text_head_selection:
            idx = text_head_selection[layer_base].to(q_norm.device)
            q_norm = q_norm.index_select(2, idx)
            k_norm = k_norm.index_select(2, idx)

        q_rope = apply_rotary_emb(q_norm, image_rotary_emb, sequence_dim=1)
        k_rope = apply_rotary_emb(k_norm, image_rotary_emb, sequence_dim=1)

        q_text = q_rope[:, text_start:text_end].permute(0, 2, 1, 3)    # [B, H, 512, D]
        k_all = k_rope.permute(0, 2, 1, 3)                              # [B, H, S, D]
        attn = F.softmax(q_text @ k_all.transpose(-2, -1) / math.sqrt(dim_head), dim=-1)
        proportions.append(attn[..., context_start:context_end].sum(dim=-1).mean())

    if len(proportions) == 0:
        return torch.tensor(0.0)
    return torch.stack(proportions).mean()


def save_perturbed(perturbed_condition, output_path):
    """Save a [-1, 1] image tensor of shape [1, 3, H, W] as PNG (same conversion as the final save)."""
    with torch.no_grad():
        perturbed_np = perturbed_condition.detach().squeeze(0).cpu().float().numpy()
        perturbed_np = (perturbed_np + 1.0) * 127.5
        perturbed_np = np.transpose(perturbed_np, (1, 2, 0)).astype(np.uint8)
        Image.fromarray(perturbed_np).save(output_path)


def get_prompt_pool():
    """
    a prompt set containing 20 image editing commands
    """
    prompts = [
        
        "Make this person smile happily.",
        "Make this person look angry.",
        "Make this person look surprised.",
        "Make this person look sad.",
        "Give this person a serious expression.",
        "Make this person laugh joyfully.",
        "Make this person look worried.",
        "Make this person look excited.",
        "Make this person look tired.",
        "Make this person look confused.",
    

    # ===== 2. Accessory Addition (10) =====

        "Add glasses to this person.",
        "Add sunglasses to this person.",
        "Add a hat to this person.",
        "Add a scarf to this person.",
        "Add a necklace to this person.",
        "Add earrings to this person.",
        "Add a cap to this person.",
        "Add a headband to this person.",
        "Add a watch to this person.",
        "Add a tie to this person.",


    # ===== 3. Posture and Movement (10) =====

        "Make this person wave their hand.",
        "Make this person cross their arms.",
        "Make this person point forward.",
        "Make this person give a thumbs up.",
        "Make this person put hands on hips.",
        "Make this person cover their mouth.",
        "Make this person hold up a peace sign.",
        "Make this person shrug their shoulders.",
        "Make this person touch their chin.",
        "Make this person salute.",


    # ===== 4. Style Changes (10) =====

        "Make this person look older.",
        "Make this person look younger.",
        "Add a beard to this person.",
        "Add a mustache to this person.",
        "Make this person's hair longer.",
        "Make this person's hair shorter.",
        "Add makeup to this person.",
        "Add freckles to this person.",
        "Make this person's skin tanned.",
        "Add stubble to this person.",


    # ===== 5. Scenes Changes (10) =====

        "Place this person on a tropical beach with palm trees and ocean waves.",
        "Put this person in a snowy mountain landscape with pine trees.",
        "Move this person to a bustling city street with skyscrapers.",
        "Put this person in a beach setting.",
        "Put this person in a snowy mountain.",
        "Put this person in a city street.",
        "Put this person in a forest.",
        "Put this person in a coffee shop.",
        "Put this person in a library.",
        "Put this person in a park."


    # ===== 6. Combined Prompts (10) =====

        "Make this person smile and wave.",
        "Add glasses and make this person look serious.",
        "Make this person look older with a beard.",
        "Add a hat and make this person point forward.",
        "Make this person look surprised with hands on face.",
        "Add sunglasses and make this person give a thumbs up.",
        "Make this person look younger and smile happily.",
        "Add a scarf and make this person cross their arms.",
        "Make this person look tired and rub their eyes.",
        "Add earrings and make this person look confident.",

    ]


    return prompts



def main():
    args = parse_args()
    
    accelerator = Accelerator(mixed_precision=args.mixed_precision, cpu=False)
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", 
                       datefmt="%H:%M:%S", level=logging.INFO)
    
    if args.seed is not None:
        set_seed(args.seed)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # get prompt pool
    prompt_pool = get_prompt_pool()
    logger.info(f"Loaded {len(prompt_pool)} prompts in the pool")
    
    # Load tokenizers and models
    tokenizer_clip = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    tokenizer_t5 = T5TokenizerFast.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer_2")
    
    logger.info("Loading models...")
    text_encoder_clip = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    text_encoder_t5 = T5EncoderModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder_2")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    transformer = FluxTransformer2DModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="transformer")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    
    # Set precision
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    
    text_encoder_clip.to(accelerator.device, dtype=weight_dtype)
    text_encoder_t5.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)
    transformer.to(accelerator.device, dtype=weight_dtype)
    
    text_encoder_clip.eval()
    text_encoder_t5.eval()
    vae.eval()
    transformer.eval()
    
    text_encoder_clip.requires_grad_(False)
    text_encoder_t5.requires_grad_(False)
    vae.requires_grad_(False)
    transformer.requires_grad_(False)
    
    transformer.enable_gradient_checkpointing()
    vae.enable_gradient_checkpointing()
    
    # Load dataset
    dataset = AdversarialDataset(
        condition_images_dir=args.condition_images_dir,
        prompts=prompt_pool,
        resolution=args.resolution
    )
    
    logger.info(f"Loaded {len(dataset)} condition images")
    
    vae_config_shift_factor = vae.config.shift_factor
    vae_config_scaling_factor = vae.config.scaling_factor
    
    text_encoders = [text_encoder_clip, text_encoder_t5]
    tokenizers = [tokenizer_clip, tokenizer_t5]
    
    # Pre-encode all prompts
    logger.info("Pre-encoding all prompts...")
    prompt_embeds_pool = []
    pooled_prompt_embeds_pool = []
    
    for prompt in prompt_pool:
        with torch.no_grad():
            prompt_embeds, pooled_prompt_embeds, text_ids = encode_prompt_flux_kontext(
                text_encoders, tokenizers, prompt, args.max_sequence_length, accelerator.device
            )
            prompt_embeds_pool.append(prompt_embeds)
            pooled_prompt_embeds_pool.append(pooled_prompt_embeds)
    
    logger.info(f"Pre-encoded {len(prompt_embeds_pool)} prompts")
    
    # release
    del text_encoder_clip, text_encoder_t5, tokenizer_clip, tokenizer_t5
    torch.cuda.empty_cache()
    
    attention_hook = AttentionHook()

    # Used generative AI to help implement the two decontext variants

    # Which single blocks / heads enter the loss
    hook_blocks, head_selection, head_info = select_heads(
        args, transformer.config.num_attention_heads, len(transformer.single_transformer_blocks)
    )
    selected_layers = {'single_blocks': hook_blocks}

    # Optional text -> reference term
    text_blocks, text_head_selection, text_info = select_text_heads(
        args, hook_blocks, head_selection, len(transformer.single_transformer_blocks)
    )
    target_layers = {f"single_{b}" for b in hook_blocks}
    text_layers = {f"single_{b}" for b in text_blocks}
    if text_info is not None:
        selected_layers = {'single_blocks': sorted(set(hook_blocks) | set(text_blocks))}
        head_info["text_objective"] = text_info
        logger.info(f"Text->reference term: {text_info['text_heads']} heads of {text_info['text_blocks']}, "
                    f"weight {text_info['text_weight']}")

    with open(os.path.join(args.output_dir, "heads.json"), "w") as fh:
        json.dump(head_info, fh, indent=2)
    logger.info(f"Loss heads: {head_info['head_blocks']}, {head_info['heads_per_block']} heads/block "
                f"({head_info['selection']}), {head_info['num_heads']} heads total")

    for idx in range(len(dataset)):
        sample = dataset[idx]
        condition_image = sample['condition_image'].unsqueeze(0).to(accelerator.device, dtype=weight_dtype)
        cond_path = sample['cond_path']
        
        logger.info(f"Processing {idx+1}/{len(dataset)}: {Path(cond_path).name}")
        
        perturbed_condition = condition_image.clone().detach()
        perturbed_condition.requires_grad_(True)
        original_condition = condition_image.clone().detach()
        
        progress_bar = tqdm(range(args.attack_steps), desc=f"Attacking {Path(cond_path).name}")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        attack_start = time.time()
        
        # Fixed values
        guidance = torch.tensor([3.5], device=accelerator.device)
        
        # g = torch.zeros_like(original_condition)
        # mu = 0.8
        for step in progress_bar:
            # randomly select a prompt at each step
            random_prompt_idx = torch.randint(0, len(prompt_pool), (1,)).item()
            current_prompt = prompt_pool[random_prompt_idx]
            prompt_embeds = prompt_embeds_pool[random_prompt_idx]
            pooled_prompt_embeds = pooled_prompt_embeds_pool[random_prompt_idx]
            
            text_ids = torch.zeros(prompt_embeds.shape[1], 3).to(device=accelerator.device, dtype=prompt_embeds.dtype)
            
            bsz = 1
            
            # Aample a high timestep
            timesteps = torch.randint(980, scheduler.config.num_train_timesteps, (bsz,), device=accelerator.device).long()

            # Alternative way
            # if step % 10 == 0:
            #     timesteps = torch.tensor([1000], device=accelerator.device).long()
            # else:
            #     timesteps = torch.randint(980, scheduler.config.num_train_timesteps, (bsz,), device=accelerator.device).long()
            
            # sample a noise as target
            dummy_target_shape = (bsz, 16, args.resolution // 8, args.resolution // 8)  
            noise = torch.randn(dummy_target_shape, device=accelerator.device, dtype=weight_dtype)
            
            t_normalized = (timesteps.float() / scheduler.config.num_train_timesteps).to(dtype=weight_dtype)
            t_normalized = t_normalized.view(-1, 1, 1, 1)
            
            # noisy latents
            noisy_latents = noise  
            
            perturbed_condition.requires_grad = True
            
            # Encode perturbed condition
            cond_latents_pert = vae.encode(perturbed_condition).latent_dist.mode()
            cond_latents_pert = (cond_latents_pert - vae_config_shift_factor) * vae_config_scaling_factor
            
            # Prepare latent IDs
            latent_image_ids = FluxKontextPipeline._prepare_latent_image_ids(
                bsz, cond_latents_pert.shape[2] // 2, cond_latents_pert.shape[3] // 2,
                accelerator.device, weight_dtype
            )
            
            cond_latent_ids_pert = FluxKontextPipeline._prepare_latent_image_ids(
                cond_latents_pert.shape[0], cond_latents_pert.shape[2] // 2, cond_latents_pert.shape[3] // 2,
                accelerator.device, weight_dtype
            )
            cond_latent_ids_pert[..., 0] = 1
            combined_latent_ids_pert = torch.cat([latent_image_ids, cond_latent_ids_pert], dim=0)
            
            # Pack latents
            packed_noisy_latents = FluxKontextPipeline._pack_latents(
                noisy_latents, bsz, noisy_latents.shape[1], noisy_latents.shape[2], noisy_latents.shape[3]
            )
            
            packed_cond_pert = FluxKontextPipeline._pack_latents(
                cond_latents_pert, bsz, cond_latents_pert.shape[1], cond_latents_pert.shape[2], cond_latents_pert.shape[3]
            )
            packed_input_pert = torch.cat([packed_noisy_latents, packed_cond_pert], dim=1)
            
            # Register hooks
            attention_hook.clear_hooks()
            attention_hook.register_hooks(transformer, selected_layers)
            
            timesteps_expanded = timesteps.expand(packed_noisy_latents.shape[0]).to(packed_noisy_latents.dtype)
            
            # Forward pass
            model_pred = transformer(
                hidden_states=packed_input_pert,
                timestep=timesteps_expanded / 1000,
                guidance=guidance.expand(bsz),
                pooled_projections=pooled_prompt_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=combined_latent_ids_pert,
                return_dict=False
            )[0]
            
            # Compute RoPE
            ids_pert = torch.cat([text_ids, latent_image_ids, cond_latent_ids_pert], dim=0)
            image_rotary_emb_pert = transformer.pos_embed(ids_pert)
            
            # Compute context proportion
            target_qkv = attention_hook.qkv_normalized
            if text_info is not None:   # hooks may cover extra blocks for the text term
                target_qkv = filter_layers(target_qkv, target_layers)
            context_prop = compute_context_proportion(
                target_qkv,
                image_rotary_emb_pert,
                head_selection
            )

            # Loss: minimize context proportion
            L_context = 1 - context_prop
            L_goal = L_context

            # Optional text -> reference term: loss = 1 - (tgt_prop + w * txt_prop)
            text_prop = None
            if text_info is not None:
                text_prop = compute_text_context_proportion(
                    attention_hook.qkv_normalized, image_rotary_emb_pert, text_layers, text_head_selection
                )
                L_goal = L_context - args.text_weight * text_prop
            
            # Backward
            transformer.zero_grad()
            vae.zero_grad()
            L_goal.backward()

            
            # print(f"Grad max: {perturbed_condition.grad.max().item():.6f}")
            # print(f"Grad min: {perturbed_condition.grad.min().item():.6f}")

           # grad = perturbed_condition.grad
           # grad_norm = grad / (torch.mean(torch.abs(grad)) + 1e-8)
           # g = mu * g + grad_norm
            
            # PGD update
            adv_condition = perturbed_condition + args.alpha * perturbed_condition.grad.sign()
            eta = torch.clamp(adv_condition - original_condition, min=-args.eps, max=args.eps)
            perturbed_condition = torch.clamp(original_condition + eta, min=-1, max=1).detach_()
            perturbation_norm = (perturbed_condition - original_condition).abs().max().item()

            postfix = {
                'prompt_idx': random_prompt_idx,
                'timestep': timesteps.item(),
                'ctx_prop': f'{context_prop.item():.4f}',
                # 'L_goal': f'{L_goal.item():.4f}',
                'pert': f'{perturbation_norm:.4f}'
            }
            if text_prop is not None:
                postfix['txt_prop'] = f'{text_prop.item():.4f}'
            progress_bar.set_postfix(postfix)

            # Intermediate snapshots
            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                steps_dir = os.path.join(args.output_dir, "steps")
                os.makedirs(steps_dir, exist_ok=True)
                save_perturbed(
                    perturbed_condition,
                    os.path.join(steps_dir, f"adversarial_{Path(cond_path).stem}_step{step + 1:04d}.png"),
                )

            del L_context, L_goal, model_pred, cond_latents_pert, packed_cond_pert
            del packed_input_pert, adv_condition, context_prop, noisy_latents, noise, text_prop, target_qkv
            torch.cuda.empty_cache()

        torch.cuda.synchronize()
        attack_time = time.time() - attack_start
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        logger.info(f"Attack time {attack_time:.1f}s ({attack_time / args.attack_steps:.3f}s/step), "
                    f"peak GPU memory {peak_gb:.1f} GB")
        with open(os.path.join(args.output_dir, f"timing_{Path(cond_path).stem}.json"), "w") as fh:
            json.dump({"attack_time_s": attack_time, "s_per_step": attack_time / args.attack_steps,
                       "peak_gpu_gb": peak_gb, "attack_steps": args.attack_steps, **{
                           k: head_info[k] for k in ("head_blocks", "head_top_pct", "selection")},
                       "text_objective": text_info}, fh, indent=2)

        attention_hook.clear_hooks()
        del progress_bar, guidance, latent_image_ids
        torch.cuda.empty_cache()
        
        # Save final results
        with torch.no_grad():
            output_path = os.path.join(args.output_dir, f"adversarial_{Path(cond_path).stem}.png")
            perturbed_np = perturbed_condition.detach().squeeze(0).cpu().float().numpy()
            perturbed_np = (perturbed_np + 1.0) * 127.5
            perturbed_np = np.transpose(perturbed_np, (1, 2, 0)).astype(np.uint8)
            Image.fromarray(perturbed_np).save(output_path)
        
            logger.info(f"Saved final result: {output_path}")
    
    logger.info("Attack completed!")


if __name__ == "__main__":
    main()