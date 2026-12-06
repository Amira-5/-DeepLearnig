"""Task 2.2 model: frozen visual encoder (Task 1) + Transformer text decoder.

Pipeline
    image -> encoder (frozen) -> [B, C, 7, 7] feature map
          -> flatten to 49 "visual tokens" -> Linear/LayerNorm -> + learned 2-D position
          -> used as `memory` for the cross-attention of a causal Transformer decoder
    <sos> w1 w2 ... -> decoder -> next-word logits (teacher forcing in training,
    greedy / beam search at inference).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.captions import Vocabulary
from src.models.classifier import ImageClassifier
from src.models.encoder import SimpleCNNEncoder, TransferLearningEncoder


def build_visual_encoder(name: str, num_classes: int = 200, checkpoint: str | Path | None = None,
                         pretrained: bool = False) -> nn.Module:
    """Create the Task 1 encoder and (optionally) load the trained classifier weights."""
    name = name.lower()
    encoder = SimpleCNNEncoder() if name == "simple_cnn" else TransferLearningEncoder(name=name, pretrained=pretrained)
    if checkpoint is not None:
        if not Path(checkpoint).exists():
            raise FileNotFoundError(
                f"Encoder checkpoint not found: {checkpoint}. Train Task 1 first "
                f"(python -m src.cli train --task classification --config configs/cls_resnet18.yaml)."
            )
        classifier = ImageClassifier(encoder, num_classes=num_classes)  # shares `encoder` weights
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        classifier.load_state_dict(state)
    return encoder


class TransformerCaptioner(nn.Module):
    def __init__(self, encoder: nn.Module, vocab_size: int, pad_idx: int, sos_idx: int, eos_idx: int,
                 unk_idx: int, d_model: int = 512, nhead: int = 8, num_layers: int = 3,
                 dim_feedforward: int = 1024, dropout: float = 0.3, text_max_len: int = 30,
                 num_visual_tokens: int = 49, freeze_encoder: bool = True):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.d_model = d_model
        self.pad_idx, self.sos_idx, self.eos_idx, self.unk_idx = pad_idx, sos_idx, eos_idx, unk_idx
        self.max_positions = text_max_len + 2  # <sos> + words + <eos>

        # visual side
        self.visual_proj = nn.Sequential(nn.Linear(encoder.out_channels, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.visual_pos = nn.Parameter(torch.randn(1, num_visual_tokens, d_model) * 0.02)

        # text side
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.tok_emb.weight[pad_idx].zero_()
        self.pos_emb = nn.Embedding(self.max_positions, d_model)
        self.drop = nn.Dropout(dropout)

        layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers, norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.tok_emb.weight  # weight tying: fewer params, less overfitting on small data

    # keep the frozen encoder (BatchNorm!) in eval mode even during model.train()
    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                feats = self.encoder(images)
        else:
            feats = self.encoder(images)
        feats = feats.flatten(2).transpose(1, 2)  # [B, H*W, C]
        if feats.size(1) != self.visual_pos.size(1):
            raise ValueError(f"Encoder gave {feats.size(1)} visual tokens but the model expects "
                             f"{self.visual_pos.size(1)} (check data.image_size).")
        return self.visual_proj(feats) + self.visual_pos

    def decode(self, memory: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        t = tokens.size(1)
        pos = torch.arange(t, device=tokens.device)
        x = self.drop(self.tok_emb(tokens) * math.sqrt(self.d_model) + self.pos_emb(pos))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tokens.device), diagonal=1)
        return self.out(self.decoder(x, memory, tgt_mask=causal))  # [B, T, V]

    def forward(self, images: torch.Tensor, tokens_in: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode_image(images), tokens_in)

    # ------------------------------------------------------------------ inference
    def _suppressed(self):
        return [self.pad_idx, self.sos_idx, self.unk_idx]

    @torch.no_grad()
    def generate_greedy(self, images: torch.Tensor, max_len: int = 30) -> torch.Tensor:
        """Batched greedy decoding. Returns token ids [B, <=max_len+1] (may contain <eos>/<pad>)."""
        self.eval()
        max_len = min(max_len, self.max_positions - 2)
        memory = self.encode_image(images)
        b = images.size(0)
        tokens = torch.full((b, 1), self.sos_idx, dtype=torch.long, device=images.device)
        done = torch.zeros(b, dtype=torch.bool, device=images.device)
        for _ in range(max_len + 1):
            logits = self.decode(memory, tokens)[:, -1]
            logits[:, self._suppressed()] = float("-inf")
            nxt = logits.argmax(-1).masked_fill(done, self.pad_idx)
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], dim=1)
            done |= nxt == self.eos_idx
            if done.all():
                break
        return tokens[:, 1:]

    @torch.no_grad()
    def generate_beam(self, image: torch.Tensor, beam_size: int = 3, max_len: int = 30,
                      length_penalty: float = 0.7) -> list[int]:
        """Beam search for ONE image ([1,3,H,W]). Returns word ids (no <sos>/<eos>)."""
        self.eval()
        max_len = min(max_len, self.max_positions - 2)
        memory = self.encode_image(image)
        beams = [(0.0, [self.sos_idx])]
        finished = []
        for _ in range(max_len + 1):
            seqs = torch.tensor([s for _, s in beams], dtype=torch.long, device=image.device)
            logp = F.log_softmax(self.decode(memory.expand(len(beams), -1, -1), seqs)[:, -1], dim=-1)
            logp[:, self._suppressed()] = float("-inf")
            top_v, top_i = logp.topk(beam_size, dim=-1)
            cands = []
            for bi, (score, seq) in enumerate(beams):
                for v, i in zip(top_v[bi].tolist(), top_i[bi].tolist()):
                    cands.append((score + v, seq + [i]))
            cands.sort(key=lambda c: c[0], reverse=True)
            beams = []
            for score, seq in cands:
                if seq[-1] == self.eos_idx:
                    finished.append((score / ((len(seq) - 1) ** length_penalty), seq))
                else:
                    beams.append((score, seq))
                if len(beams) == beam_size:
                    break
            if not beams or len(finished) >= beam_size:
                break
        if not finished:  # hit max_len without <eos>
            finished = [(s / (len(q) ** length_penalty), q) for s, q in beams]
        best = max(finished, key=lambda c: c[0])[1]
        return [i for i in best[1:] if i != self.eos_idx]


# ---------------------------------------------------------------------- build / save / load
def arch_from_cfg(cfg: dict) -> dict:
    """Everything needed to rebuild the model; it is stored inside the checkpoint."""
    e, dcfg, t = cfg["encoder"], cfg["decoder"], cfg["text"]
    side = cfg["data"]["image_size"] // 32
    return {
        "encoder_name": e["name"], "num_classes": e.get("num_classes", 200),
        "freeze_encoder": e.get("freeze", True),
        "d_model": dcfg["d_model"], "nhead": dcfg["nhead"], "num_layers": dcfg["num_layers"],
        "dim_feedforward": dcfg["dim_feedforward"], "dropout": dcfg["dropout"],
        "text_max_len": t["max_len"], "num_visual_tokens": side * side,
    }


def build_captioner(arch: dict, vocab: Vocabulary, encoder_checkpoint: str | None = None) -> TransformerCaptioner:
    encoder = build_visual_encoder(arch["encoder_name"], arch["num_classes"], checkpoint=encoder_checkpoint)
    kwargs = {k: v for k, v in arch.items() if k not in {"encoder_name", "num_classes"}}
    return TransformerCaptioner(encoder, len(vocab), vocab.pad_idx, vocab.sos_idx, vocab.eos_idx, vocab.unk_idx, **kwargs)


def save_captioner(path, model: TransformerCaptioner, vocab: Vocabulary, arch: dict, extra: dict | None = None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "itos": vocab.itos, "arch": arch, **(extra or {})}, path)


def load_captioner(path, device) -> tuple[TransformerCaptioner, Vocabulary]:
    """Self-contained load: vocab + architecture + encoder weights all come from the checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    vocab = Vocabulary(ckpt["itos"])
    model = build_captioner(ckpt["arch"], vocab, encoder_checkpoint=None)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), vocab
