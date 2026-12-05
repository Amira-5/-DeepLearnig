import json
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from src.data.loaders import get_colorization_loaders
from src.data.transforms import lab_to_rgb
from src.evaluation.metrics import compute_colorization_metrics
from src.models.colorization import ResNet18UNetColorizer
from src.training.trainer import get_device


def build_colorizer(cfg: dict) -> ResNet18UNetColorizer:
    m = cfg["model"]
    return ResNet18UNetColorizer(
        pretrained_imagenet=m.get("pretrained", True),
        encoder_checkpoint=m.get("encoder_checkpoint", "outputs/checkpoints/cls_resnet18.pt"),
        freeze_encoder=m.get("freeze_encoder_epochs", 3) > 0,
    )


def run_color_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_mae = 0.0
    total_psnr = 0.0
    n_batches = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for step, batch in enumerate(tqdm(loader, leave=False)):
            if max_batches is not None and step >= max_batches:
                break

            input_l = batch["input_l"].to(device, non_blocking=True)       # [B, 3, H, W]
            target_ab = batch["target_ab"].to(device, non_blocking=True)   # [B, 2, H, W]
            target_rgb = batch["target_rgb"].to(device, non_blocking=True) # [B, 3, H, W]

            pred_ab = model(input_l)
            loss = criterion(pred_ab, target_ab)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Reconstruct RGB using L channel (channel 0) + predicted ab channels
            pred_rgb = lab_to_rgb(input_l[:, 0:1], pred_ab.detach())
            metrics = compute_colorization_metrics(pred_rgb, target_rgb)

            total_loss += loss.item()
            total_mae += metrics["mae"]
            total_psnr += metrics["psnr"]
            n_batches += 1

    denom = max(n_batches, 1)
    return {
        "loss": round(total_loss / denom, 6),
        "mae": round(total_mae / denom, 6),
        "psnr": round(total_psnr / denom, 4),
    }


def train_colorization(cfg: dict) -> dict:
    d, m, t, o = cfg["data"], cfg["model"], cfg["train"], cfg["output"]
    device = get_device()
    print(f"Training colorization on: {device}")

    train_loader, val_loader, _ = get_colorization_loaders(
        batch_size=d["batch_size"],
        num_workers=d["num_workers"],
        image_size=d["image_size"],
    )

    model = build_colorizer(cfg).to(device)
    criterion = nn.L1Loss()

    freeze_epochs = m.get("freeze_encoder_epochs", 3)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=t["lr"],
        weight_decay=t.get("weight_decay", 1e-4),
    )

    best_val_psnr = -float("inf")
    ckpt_path = Path(o["checkpoint"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_mae": [],
        "val_mae": [],
        "train_psnr": [],
        "val_psnr": [],
    }

    for epoch in range(1, t["epochs"] + 1):
        # Unfreeze encoder after warm-up epochs for end-to-end fine-tuning
        if epoch == freeze_epochs + 1 and freeze_epochs > 0:
            print(f"Epoch {epoch}: Unfreezing ResNet-18 encoder for end-to-end fine-tuning...")
            model.set_encoder_trainable(True)
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=t["lr"] * 0.5,
                weight_decay=t.get("weight_decay", 1e-4),
            )

        tr = run_color_epoch(model, train_loader, criterion, optimizer, device, t.get("max_batches"))
        va = run_color_epoch(model, val_loader, criterion, None, device, t.get("max_batches"))

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(va["loss"])
        history["train_mae"].append(tr["mae"])
        history["val_mae"].append(va["mae"])
        history["train_psnr"].append(tr["psnr"])
        history["val_psnr"].append(va["psnr"])

        print(
            f"Epoch {epoch:02d}/{t['epochs']:02d} | "
            f"Train L1: {tr['loss']:.4f}, PSNR: {tr['psnr']:.2f} dB | "
            f"Val L1: {va['loss']:.4f}, MAE: {va['mae']:.4f}, PSNR: {va['psnr']:.2f} dB"
        )

        if va["psnr"] > best_val_psnr:
            best_val_psnr = va["psnr"]
            torch.save(model.state_dict(), ckpt_path)

    hist_path = Path(o["history"])
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Best Val PSNR: {best_val_psnr:.2f} dB | Saved checkpoint to {ckpt_path}")
    return history