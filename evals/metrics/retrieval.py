"""Retrieval metrics over provision references (no LLM needed).

`ranked` is the retrieved chunks in rank order, each given as the set of provisions it covers
(e.g. [{'bns/section-103'}, {'bns/section-104', 'bns/section-105'}, ...]). A chunk is *relevant* if it covers
any gold provision. Because metrics are computed on provisions, not chunk ids, every chunking strategy is
scored on the same footing.
"""
from __future__ import annotations

import math
from collections.abc import Sequence


def _rel(chunk_refs: set[str], gold: set[str]) -> bool:
    return bool(chunk_refs & gold)


def hit_at_k(ranked: Sequence[set[str]], gold: set[str], k: int) -> float:
    """1 if any of the top-k chunks covers a gold provision."""
    return float(any(_rel(r, gold) for r in ranked[:k]))


def recall_at_k(ranked: Sequence[set[str]], gold: set[str], k: int) -> float:
    """Share of gold provisions covered by the top-k chunks (matters for multi-provision questions)."""
    if not gold:
        return 0.0
    covered = set().union(*ranked[:k]) if ranked[:k] else set()
    return len(covered & gold) / len(gold)


def mrr(ranked: Sequence[set[str]], gold: set[str]) -> float:
    """1 / rank of the first relevant chunk (0 if none)."""
    for i, refs in enumerate(ranked, 1):
        if _rel(refs, gold):
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[set[str]], gold: set[str], k: int) -> float:
    """Binary-relevance nDCG@k: rewards relevant chunks near the top. A provision only counts the first time it
    appears, so k near-duplicate chunks of one provision can't inflate the score."""
    seen: set[str] = set()
    dcg = 0.0
    for i, refs in enumerate(ranked[:k], 1):
        new = (refs & gold) - seen
        if new:
            dcg += 1.0 / math.log2(i + 1)
            seen |= new
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
    return dcg / ideal if ideal else 0.0


def precision_at_k(ranked: Sequence[set[str]], gold: set[str], k: int) -> float:
    """Share of the top-k chunks that are relevant (context precision, deterministic version)."""
    top = ranked[:k]
    return sum(_rel(r, gold) for r in top) / len(top) if top else 0.0


def retrieval_metrics(ranked: Sequence[set[str]], gold: set[str], ks: Sequence[int] = (1, 3, 5)) -> dict[str, float]:
    out: dict[str, float] = {"mrr": mrr(ranked, gold)}
    for k in ks:
        out[f"hit@{k}"] = hit_at_k(ranked, gold, k)
        out[f"recall@{k}"] = recall_at_k(ranked, gold, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, gold, k)
    out["precision@5"] = precision_at_k(ranked, gold, 5)
    return out
