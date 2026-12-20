"""CSD style similarity between two images, following the model card at
https://huggingface.co/yuxi-liu-wired/CSD (Somepalli et al. 2024).
Usage: python evaluations/csd_style.py IMG1 IMG2
Requires: pip install git+https://github.com/openai/CLIP.git
"""
import argparse
import copy

import clip
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPProcessor


class CSD_CLIP(nn.Module):
    def __init__(self, name="vit_large", content_proj_head="default"):
        super().__init__()
        assert name == "vit_large", "only the ViT-L/14 CSD checkpoint is released"
        # cpu -> fp32 weights; keep the CLIP download on project space, not ~/.cache/clip
        clipmodel, _ = clip.load("ViT-L/14", device="cpu", download_root="/n/fs/rs3270thesis/.cache/clip")
        self.backbone = clipmodel.visual
        self.last_layer_style = copy.deepcopy(self.backbone.proj)
        self.last_layer_content = copy.deepcopy(self.backbone.proj)
        self.backbone.proj = None

    def forward(self, x):
        feature = self.backbone(x)
        style = nn.functional.normalize(feature @ self.last_layer_style, dim=1, p=2)
        content = nn.functional.normalize(feature @ self.last_layer_content, dim=1, p=2)
        return feature, content, style


def load_csd(device):
    """Return (model, processor) with the CSD weights loaded, in eval mode on `device`."""
    model = CSD_CLIP()
    weights = load_file(hf_hub_download("yuxi-liu-wired/CSD", "model.safetensors"))
    # strict=True: fail loudly if checkpoint names/shapes don't match, instead of silently keeping
    # plain CLIP weights. The checkpoint stores fp16 tensors; load_state_dict upcasts them to fp32 losslessly.
    model.load_state_dict(weights, strict=True)
    model = model.to(device).eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    return model, processor


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("img1", type=str)
    parser.add_argument("img2", type=str)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_csd(device)

    images = [Image.open(p).convert("RGB") for p in (args.img1, args.img2)]
    pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
    with torch.no_grad():
        _, _, style = model(pixels)
    score = (style[0] @ style[1]).item()   # L2-normalized, so this is cosine similarity

    print(f"img1: {args.img1}")
    print(f"img2: {args.img2}")
    print(f"CSD style similarity: {score:.4f}")
