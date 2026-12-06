"""Pure-python captioning metrics (BLEU-1..4, ROUGE-L) + diversity stats.

Written without nltk/pycocoevalcap so the project has no extra dependency.
All functions take TOKENISED text: hypotheses are list[list[str]] and
references are list[list[list[str]]] (several references per image).
"""

from __future__ import annotations

import math
from collections import Counter


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(hypotheses, references, max_n: int = 4) -> dict[str, float]:
    """Corpus-level BLEU with clipped n-gram precision and brevity penalty.

    Returns BLEU-1..BLEU-max_n (BLEU-k uses uniform weights over 1..k grams).
    A tiny epsilon replaces zero precisions (NLTK 'method1'-style smoothing).
    """
    clipped = [0] * max_n
    total = [0] * max_n
    hyp_len = ref_len = 0
    for hyp, refs in zip(hypotheses, references):
        hyp_len += len(hyp)
        # closest reference length (ties -> shorter), as in the original BLEU paper
        ref_len += min((len(r) for r in refs), key=lambda l: (abs(l - len(hyp)), l))
        for n in range(1, max_n + 1):
            hyp_counts = _ngrams(hyp, n)
            max_ref = Counter()
            for r in refs:
                for g, c in _ngrams(r, n).items():
                    if c > max_ref[g]:
                        max_ref[g] = c
            clipped[n - 1] += sum(min(c, max_ref[g]) for g, c in hyp_counts.items())
            total[n - 1] += sum(hyp_counts.values())

    if hyp_len == 0:
        return {f"bleu{n}": 0.0 for n in range(1, max_n + 1)}
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    eps = 1e-9
    precisions = [(c if c > 0 else eps) / t if t > 0 else eps for c, t in zip(clipped, total)]
    out = {}
    for n in range(1, max_n + 1):
        out[f"bleu{n}"] = bp * math.exp(sum(math.log(p) for p in precisions[:n]) / n)
    return out


def _lcs_len(a, b) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l(hyp, refs, beta: float = 1.2) -> float:
    """ROUGE-L F-score (LCS based); best score over the available references."""
    best = 0.0
    for ref in refs:
        lcs = _lcs_len(hyp, ref)
        if lcs == 0:
            continue
        p, r = lcs / len(hyp), lcs / len(ref)
        best = max(best, (1 + beta**2) * p * r / (r + beta**2 * p))
    return best


def compute_caption_metrics(hypotheses, references) -> dict[str, float]:
    """BLEU-1..4, mean ROUGE-L, plus length/diversity diagnostics."""
    metrics = corpus_bleu(hypotheses, references)
    n = max(len(hypotheses), 1)
    metrics["rouge_l"] = sum(rouge_l(h, r) for h, r in zip(hypotheses, references)) / n
    metrics["avg_hyp_len"] = sum(len(h) for h in hypotheses) / n
    metrics["avg_ref_len"] = sum(len(r) for refs in references for r in refs) / max(
        sum(len(refs) for refs in references), 1
    )
    # Diversity: low values reveal a "generic caption" collapse.
    metrics["unique_caption_ratio"] = len({tuple(h) for h in hypotheses}) / n
    metrics["vocab_used"] = len({w for h in hypotheses for w in h})
    return metrics
