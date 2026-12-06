"""Training loop for Task 2.2 (captioning): teacher forcing + cross-entropy."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.data.caption_loaders import META, build_vocab_from_csv, get_caption_loaders
from src.evaluation.caption_metrics import compute_caption_metrics
from src.evaluation.captioning import generate_for_loader
from src.models.caption import arch_from_cfg, build_captioner, save_captioner
from src.training.trainer import get_device
from src.training.tracking import Tracker


def run_caption_epoch(model, loader, criterion, device, optimizer=None, scheduler=None,
                      grad_clip=None, max_batches=None) -> float:
    """One epoch. Returns the mean loss PER TOKEN (pads ignored)."""
    training = optimizer is not None
    model.train(training)
    total, tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for b, batch in enumerate(loader):
            if max_batches is not None and b >= max_batches:
                break
            images = batch["image"].to(device, non_blocking=True)
            ids = batch["ids"].to(device, non_blocking=True)
            inp, tgt = ids[:, :-1], ids[:, 1:]  # predict word t+1 from words <= t

            logits = model(images, inp)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))  # sum over tokens

            n = (tgt != model.pad_idx).sum().item()
            if training:
                optimizer.zero_grad()
                (loss / max(n, 1)).backward()
                if grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total += loss.item()
            tokens += n
    return total / max(tokens, 1)


def _warmup_cosine(total_steps: int, warmup_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return f


def train_captioning(cfg: dict) -> dict:
    d, t, tx, o = cfg["data"], cfg["train"], cfg["text"], cfg["output"]
    device = get_device()
    print("Training captioning on:", device)
    torch.manual_seed(t.get("seed", 42))

    # 1) vocabulary from the TRAIN split only
    vocab = build_vocab_from_csv(META / "train.csv", min_freq=tx["min_freq"], max_len=tx["max_len"])
    vocab.save(tx["vocab_path"])
    print(f"Vocabulary: {len(vocab)} words (min_freq={tx['min_freq']}) -> {tx['vocab_path']}")

    # 2) data
    train_loader, val_loader, _ = get_caption_loaders(
        vocab, batch_size=d["batch_size"], num_workers=d["num_workers"],
        image_size=d["image_size"], max_len=tx["max_len"])

    # 3) model: frozen Task-1 encoder + Transformer decoder
    arch = arch_from_cfg(cfg)
    model = build_captioner(arch, vocab, encoder_checkpoint=cfg["encoder"]["checkpoint"]).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_train/1e6:.2f}M trainable / {n_all/1e6:.2f}M total")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=t["lr"], weight_decay=t["weight_decay"])
    max_batches = t.get("max_batches")
    steps_per_epoch = min(len(train_loader), max_batches) if max_batches else len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _warmup_cosine(t["epochs"] * steps_per_epoch, int(t.get("warmup_epochs", 1) * steps_per_epoch)))

    train_criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx, label_smoothing=t.get("label_smoothing", 0.1), reduction="sum")
    eval_criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx, reduction="sum")

    tracker = Tracker(cfg.get("tracking"), cfg)
    history = {k: [] for k in ("train_loss", "val_loss", "val_ppl", "val_bleu4", "val_rouge_l", "lr")}
    best, bad_epochs, patience = -1.0, 0, t.get("patience", 8)
    inf = cfg.get("inference", {})

    for epoch in range(1, t["epochs"] + 1):
        start = time.time()
        tr = run_caption_epoch(model, train_loader, train_criterion, device, optimizer, scheduler,
                               t.get("grad_clip"), max_batches)
        va = run_caption_epoch(model, val_loader, eval_criterion, device, max_batches=max_batches)

        # quick generation-quality check on a fixed validation subset (greedy)
        res = generate_for_loader(model, val_loader, vocab, device, beam_size=1,
                                  max_len=inf.get("max_len", tx["max_len"]),
                                  max_images=t.get("val_bleu_images", 500))
        m = compute_caption_metrics([r["hypothesis"] for r in res], [r["references"] for r in res])

        lr_now = optimizer.param_groups[0]["lr"]
        for k, v in zip(history, (tr, va, math.exp(min(va, 20)), m["bleu4"], m["rouge_l"], lr_now)):
            history[k].append(v)
        tracker.log_metrics({"train_loss": tr, "val_loss": va, "val_ppl": history["val_ppl"][-1],
                             "val_bleu4": m["bleu4"], "val_rouge_l": m["rouge_l"], "lr": lr_now}, step=epoch)

        improved = m["bleu4"] > best
        if improved:
            best, bad_epochs = m["bleu4"], 0
            save_captioner(o["checkpoint"], model, vocab, arch, extra={"epoch": epoch, "val_bleu4": best})
        else:
            bad_epochs += 1
        print(f"Epoch {epoch}/{t['epochs']} | train loss {tr:.3f} | val loss {va:.3f} (ppl {history['val_ppl'][-1]:.1f}) | "
              f"val BLEU-4 {m['bleu4']:.3f} ROUGE-L {m['rouge_l']:.3f} | {time.time()-start:.0f}s{' *' if improved else ''}")
        if bad_epochs >= patience:
            print(f"Early stopping: no BLEU-4 improvement for {patience} epochs.")
            break

    Path(o["history"]).parent.mkdir(parents=True, exist_ok=True)
    Path(o["history"]).write_text(json.dumps(history, indent=2), encoding="utf-8")
    tracker.log_artifact(o["history"])
    tracker.end()
    print(f"Best val BLEU-4 {best:.4f} | checkpoint: {o['checkpoint']}")
    return history
