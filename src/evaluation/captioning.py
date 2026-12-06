"""Generation, evaluation and single-image inference for Task 2.2."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

from src.data.caption_loaders import get_caption_loaders
from src.data.transforms import get_eval_transform
from src.evaluation.caption_metrics import compute_caption_metrics
from src.models.caption import load_captioner
from src.training.trainer import get_device


@torch.no_grad()
def generate_for_loader(model, loader, vocab, device, beam_size=1, max_len=30,
                        length_penalty=0.7, max_images=None) -> list[dict]:
    """Caption every image of a loader. Returns dicts with tokenised hypothesis + references."""
    model.eval()
    results = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        if beam_size <= 1:
            seqs = model.generate_greedy(images, max_len=max_len).cpu().tolist()
        else:
            seqs = [model.generate_beam(images[i:i + 1], beam_size, max_len, length_penalty)
                    for i in range(images.size(0))]
        for i, seq in enumerate(seqs):
            results.append({
                "file_name": batch["file_name"][i],
                "image_path": batch["image_path"][i],
                "hypothesis": vocab.decode_tokens(seq),
                "references": batch["references"][i],
            })
            if max_images and len(results) >= max_images:
                return results
    return results


def evaluate_captioning(cfg: dict, split: str = "test", beam_size: int | None = None, num_vis: int = 8) -> dict:
    from src.visualization.caption_vis import plot_caption_samples  # local import: keeps module cycle-free

    device = get_device()
    o, inf, d, tx = cfg["output"], cfg.get("inference", {}), cfg["data"], cfg["text"]
    beam = beam_size if beam_size is not None else inf.get("beam_size", 1)

    model, vocab = load_captioner(o["checkpoint"], device)
    train, val, test = get_caption_loaders(vocab, d["batch_size"], d["num_workers"], d["image_size"], tx["max_len"])
    loader = {"train": train, "val": val, "test": test}[split]

    results = generate_for_loader(model, loader, vocab, device, beam, inf.get("max_len", tx["max_len"]),
                                  inf.get("length_penalty", 0.7))
    metrics = compute_caption_metrics([r["hypothesis"] for r in results], [r["references"] for r in results])
    metrics["beam_size"] = beam
    metrics["num_images"] = len(results)

    name = Path(o["checkpoint"]).stem
    Path("outputs/logs").mkdir(parents=True, exist_ok=True)
    Path(f"outputs/logs/{name}_{split}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    Path(f"outputs/logs/{name}_{split}_predictions.json").write_text(
        json.dumps([{**r, "hypothesis": " ".join(r["hypothesis"]),
                     "references": [" ".join(x) for x in r["references"]]} for r in results], indent=1), encoding="utf-8")
    plot_caption_samples(results, f"outputs/figures/{name}_{split}_samples.png", n=num_vis)

    print(f"Evaluated on {split}: {len(results)} images (beam={beam})")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    return metrics


@torch.no_grad()
def predict_caption(cfg: dict, image_path: str, out_path: str = "outputs/figures/caption_predict.png",
                    beam_size: int | None = None) -> str:
    import matplotlib.pyplot as plt

    device = get_device()
    inf, d, tx = cfg.get("inference", {}), cfg["data"], cfg["text"]
    beam = beam_size if beam_size is not None else inf.get("beam_size", 3)
    model, vocab = load_captioner(cfg["output"]["checkpoint"], device)

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
    x = get_eval_transform(d["image_size"])(rgb).unsqueeze(0).to(device)
    if beam <= 1:
        ids = model.generate_greedy(x, inf.get("max_len", tx["max_len"]))[0].tolist()
    else:
        ids = model.generate_beam(x, beam, inf.get("max_len", tx["max_len"]), inf.get("length_penalty", 0.7))
    caption = vocab.decode(ids)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(rgb)
    ax.axis("off")
    ax.set_title(caption, fontsize=10, wrap=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Caption: {caption}\nSaved to {out_path}")
    return caption
