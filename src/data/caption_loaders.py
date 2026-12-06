"""Datasets/DataLoaders for Task 2.2 (image captioning)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.captions import Vocabulary, tokenize
from src.data.dataset import CUBProcessedDataset
from src.data.transforms import get_eval_transform, get_train_transform

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data" / "processed" / "metadata"


def build_vocab_from_csv(csv_path: str | Path, min_freq: int = 3, max_len: int | None = None) -> Vocabulary:
    """Build the vocabulary from the TRAIN split only (no val/test leakage)."""
    rows = pd.read_csv(csv_path).fillna("")
    token_lists = []
    for raw in rows["captions_json"]:
        for caption in (json.loads(raw) if raw else []):
            token_lists.append(tokenize(caption, max_len))
    return Vocabulary.build(token_lists, min_freq=min_freq)


class CaptionDataset(Dataset):
    """Wraps CUBProcessedDataset(task='captioning').

    train=True : each access returns one RANDOM caption of the image (the ten
                 captions act as free text augmentation).
    train=False: returns the first caption as 'ids' (only used for val loss) and
                 all ten tokenised captions as 'references' for BLEU/ROUGE.
    """

    def __init__(self, csv_name, vocab: Vocabulary, image_transform, max_len=30, train=True):
        self.base = CUBProcessedDataset(
            META / csv_name, project_root=ROOT, task="captioning", image_transform=image_transform
        )
        self.vocab, self.max_len, self.train = vocab, max_len, train

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        refs = [tokenize(c) for c in item["captions"]]  # untruncated, for metrics
        refs = [r for r in refs if r] or [["bird"]]  # guard: punctuation-only captions
        pick = random.randrange(len(refs)) if self.train else 0
        ids = self.vocab.encode(refs[pick][: self.max_len])
        return {
            "image": item["image"],
            "ids": torch.tensor(ids, dtype=torch.long),
            "references": refs,
            "label": item["label"],
            "file_name": item["file_name"],
            "image_path": str(self.base.rows.iloc[index]["image_path"]),
        }


class CaptionCollator:
    """Picklable collate function (works with Windows multiprocessing)."""

    def __init__(self, pad_idx: int):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        max_t = max(len(b["ids"]) for b in batch)
        ids = torch.full((len(batch), max_t), self.pad_idx, dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, : len(b["ids"])] = b["ids"]
        return {
            "image": torch.stack([b["image"] for b in batch]),
            "ids": ids,
            "label": torch.stack([b["label"] for b in batch]),
            "references": [b["references"] for b in batch],
            "file_name": [b["file_name"] for b in batch],
            "image_path": [b["image_path"] for b in batch],
        }


def _make(csv_name, vocab, transform, batch_size, shuffle, num_workers, max_len, train):
    ds = CaptionDataset(csv_name, vocab, transform, max_len=max_len, train=train)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        collate_fn=CaptionCollator(vocab.pad_idx),
    )


def get_caption_loaders(vocab: Vocabulary, batch_size=64, num_workers=2, image_size=224, max_len=30):
    """Train / validation / test loaders for captioning (same splits as Task 1)."""
    train = _make("train.csv", vocab, get_train_transform(image_size), batch_size, True, num_workers, max_len, True)
    val = _make("validation.csv", vocab, get_eval_transform(image_size), batch_size, False, num_workers, max_len, False)
    test = _make("test.csv", vocab, get_eval_transform(image_size), batch_size, False, num_workers, max_len, False)
    return train, val, test
