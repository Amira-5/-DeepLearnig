"""Plots for Task 2.2: training curves and image / generated / reference caption grids."""

from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def plot_caption_curves(history_path, out_path="outputs/figures/caption_curves.png", title="Captioning"):
    h = json.loads(Path(history_path).read_text(encoding="utf-8"))
    ep = range(1, len(h["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(ep, h["train_loss"], label="train (label-smoothed)")
    axes[0].plot(ep, h["val_loss"], label="validation")
    axes[0].set(title=f"{title}: loss / token", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].plot(ep, h["val_ppl"], color="tab:green")
    axes[1].set(title=f"{title}: validation perplexity", xlabel="Epoch", ylabel="Perplexity")
    axes[2].plot(ep, h["val_bleu4"], label="BLEU-4")
    axes[2].plot(ep, h["val_rouge_l"], label="ROUGE-L")
    axes[2].set(title=f"{title}: validation generation quality (greedy)", xlabel="Epoch", ylabel="Score")
    for ax in (axes[0], axes[2]):
        ax.legend()
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print("Saved:", out_path)


def plot_caption_samples(results, out_path, n=8, seed=0, n_refs=2):
    """Grid: image | generated caption | reference captions."""
    rng = random.Random(seed)
    picks = rng.sample(results, min(n, len(results)))
    cols = 4
    rows = (len(picks) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 5.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), picks):
        with Image.open(ROOT / r["image_path"]) as im:
            ax.imshow(im.convert("RGB"))
        gen = textwrap.fill("GEN: " + " ".join(r["hypothesis"]), 48)
        refs = "\n".join(textwrap.fill(f"REF{i+1}: " + " ".join(ref), 48) for i, ref in enumerate(r["references"][:n_refs]))
        ax.set_title(f"{gen}\n{refs}", fontsize=8, loc="left")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print("Saved:", out_path)
