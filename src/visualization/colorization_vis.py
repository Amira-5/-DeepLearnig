import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.data.loaders import get_colorization_loaders
from src.data.transforms import lab_to_rgb
from src.evaluation.metrics import compute_colorization_metrics
from src.training.colorization import build_colorizer
from src.training.trainer import get_device


@torch.no_grad()
def evaluate_and_visualize_colorization(
    cfg: dict,
    split: str = "test",
    num_samples: int = 5,
    sample_stride: int = 35,
    fig_out: str = "outputs/figures/colorization_samples.png",
    metrics_out: str | None = None,
) -> dict[str, float]:
    device = get_device()
    d, o = cfg["data"], cfg["output"]

    train_loader, val_loader, test_loader = get_colorization_loaders(
        batch_size=d["batch_size"],
        num_workers=d["num_workers"],
        image_size=d["image_size"],
    )
    loader = {"train": train_loader, "val": val_loader, "test": test_loader}[split]

    model = build_colorizer(cfg).to(device)
    ckpt_path = Path(o["checkpoint"])
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    total_mae = 0.0
    total_psnr = 0.0
    n_batches = 0
    vis_items = []

    for batch_idx, batch in enumerate(loader):
        input_l = batch["input_l"].to(device, non_blocking=True)
        target_rgb = batch["target_rgb"].to(device, non_blocking=True)

        pred_ab = model(input_l)
        pred_rgb = lab_to_rgb(input_l[:, 0:1], pred_ab)

        m = compute_colorization_metrics(pred_rgb, target_rgb)
        total_mae += m["mae"]
        total_psnr += m["psnr"]
        n_batches += 1

        # Sample evenly across batches to capture diverse bird species
        if len(vis_items) < num_samples and batch_idx % sample_stride == 0:
            gray_vis = ((input_l[:, 0:1] + 1.0) / 2.0).clamp(0.0, 1.0).cpu()
            pred_vis = pred_rgb.cpu()
            gt_vis = target_rgb.cpu()
            vis_items.append((gray_vis[0, 0], pred_vis[0], gt_vis[0]))

    denom = max(n_batches, 1)
    results = {
        "split": split,
        "mae": round(total_mae / denom, 6),
        "psnr": round(total_psnr / denom, 4),
    }

    if metrics_out is None:
        metrics_out = f"outputs/logs/color_resnet18_unet_{split}_metrics.json"
    Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot 3-column comparison grid: Grayscale | Predicted | Ground Truth
    rows = len(vis_items)
    fig, axes = plt.subplots(rows, 3, figsize=(10, 3.2 * rows))
    if rows == 1:
        axes = [axes]

    col_titles = ["Grayscale Input (L)", "Predicted Colorization", "Ground Truth (RGB)"]
    for r, (gray_img, pred_img, gt_img) in enumerate(vis_items):
        axes[r][0].imshow(gray_img.numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        axes[r][1].imshow(pred_img.permute(1, 2, 0).numpy())
        axes[r][2].imshow(gt_img.permute(1, 2, 0).numpy())

        for c in range(3):
            if r == 0:
                axes[r][c].set_title(col_titles[c], fontsize=11, fontweight="bold")
            axes[r][c].axis("off")

    plt.tight_layout()
    out_path = Path(fig_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Colorization [{split}] -> MAE: {results['mae']:.4f} | PSNR: {results['psnr']:.2f} dB")
    print(f"Saved visual grid to {out_path}")
    return results


def plot_colorization_curves(
    history_path: str = "outputs/logs/color_resnet18_unet_history.json",
    out_path: str = "outputs/figures/colorization_curves.png",
) -> None:
    with open(history_path, "r", encoding="utf-8") as f:
        h = json.load(f)

    epochs = range(1, len(h["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, h["train_loss"], label="Train L1 Loss", marker="o")
    ax1.plot(epochs, h["val_loss"], label="Val L1 Loss", marker="s")
    ax1.set_title("Colorization L1 Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("L1 Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, h["train_psnr"], label="Train PSNR (dB)", marker="o")
    ax2.plot(epochs, h["val_psnr"], label="Val PSNR (dB)", marker="s")
    ax2.set_title("Colorization PSNR (dB)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("PSNR (dB)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {out_path}")