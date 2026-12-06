"""Caption text utilities: tokenisation and the word-level vocabulary.

This module is intentionally free of torch so that it can be unit-tested and
reused (e.g. by the EDA code) without a GPU stack.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD, SOS, EOS, UNK]  # indices 0..3 (PAD must stay 0)

# Letters/digits, keeping simple contractions such as "bird's" together.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str, max_len: int | None = None) -> list[str]:
    """Lower-case a caption, drop punctuation and split it into word tokens.

    No spelling correction is attempted (the EDA step decided not to guess
    corrections); rare/misspelled words simply become <unk> via min_freq.
    """
    tokens = _TOKEN_RE.findall(str(text).lower())
    return tokens[:max_len] if max_len else tokens


class Vocabulary:
    """Word <-> index mapping with <pad>=0, <sos>=1, <eos>=2, <unk>=3."""

    def __init__(self, itos: list[str]):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_idx = self.stoi[PAD]
        self.sos_idx = self.stoi[SOS]
        self.eos_idx = self.stoi[EOS]
        self.unk_idx = self.stoi[UNK]

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, token_lists: Iterable[list[str]], min_freq: int = 3) -> "Vocabulary":
        counter: Counter[str] = Counter()
        for tokens in token_lists:
            counter.update(tokens)
        words = sorted(w for w, c in counter.items() if c >= min_freq and w not in SPECIALS)
        # Most frequent first (stable, deterministic ordering).
        words.sort(key=lambda w: (-counter[w], w))
        return cls(SPECIALS + words)

    def encode(self, tokens: list[str], add_special: bool = True) -> list[int]:
        ids = [self.stoi.get(t, self.unk_idx) for t in tokens]
        return [self.sos_idx] + ids + [self.eos_idx] if add_special else ids

    def decode_tokens(self, ids: Iterable[int]) -> list[str]:
        """Ids -> tokens; stops at <eos> and skips <pad>/<sos>."""
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos_idx:
                break
            if i in (self.pad_idx, self.sos_idx):
                continue
            out.append(self.itos[i])
        return out

    def decode(self, ids: Iterable[int]) -> str:
        return " ".join(self.decode_tokens(ids))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.itos, indent=0), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
