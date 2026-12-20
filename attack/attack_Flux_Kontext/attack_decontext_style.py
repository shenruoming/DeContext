#!/usr/bin/env python
# coding=utf-8
# Used generative AI to create sample prompts
"""
DeContext with a style-mimicry prompt pool.

Identical to attack_decontext.py (same loss, PGD, timesteps, layers, CLI args);
only the prompt pool sampled during the attack is replaced with style-transfer
instructions. The original module is imported and its get_prompt_pool is
swapped out, so any change to the original attack is picked up automatically.

Held out from the pool (used for evaluation in scripts/attack_art_array.slurm):
    "Draw a cat sitting under a tree in the style of this image"
"""

import attack_decontext as ad


def get_style_prompt_pool():
    subjects = [
        "a cat sitting on a windowsill",
        "a lighthouse on a rocky coast",
        "a plate of food on a table",
        "a city street at night",
        "a portrait of an old man",
        "a mountain landscape with a lake",
        "a vase of sunflowers",
        "a dog running in a field",
        "a sailboat on the ocean",
        "a busy marketplace",
        "a woman reading a book",
        "a forest in autumn",
        "a bicycle leaning against a wall",
        "a cityscape with skyscrapers",
        "a horse in a meadow",
    ]
    templates = [
        "Paint {} in the style of this image.",
        "Create an image of {} using the artistic style of this painting.",
    ]
    prompts = [t.format(s) for s in subjects for t in templates]

    prompts += [
        "Transfer the artistic style of this image to a new scene of a garden.",
        "Use the same brushstrokes, colors and technique as this image to depict a bridge over a river.",
        "Generate a new artwork with the same style as this image.",
        "Make a new painting by the same artist showing a crowded beach.",
        "Keep the art style of this image but change the subject to a bird on a branch.",
        "Redraw this as a different scene, a quiet village, while preserving the artistic style.",
        "Apply this image's color palette and painting technique to a still life of flowers.",
        "In the style of this artwork, show a train arriving at a station.",
        "Replace the content with a self-portrait, keeping the exact art style.",
        "Using this image as a style reference, illustrate a castle on a hill.",
    ]
    return prompts


ad.get_prompt_pool = get_style_prompt_pool

if __name__ == "__main__":
    ad.main()
