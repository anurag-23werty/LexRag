"""Reciprocal Rank Fusion: score(d) = Σ_lists weight / (rrf_k + rank(d)).

RRF only uses ranks, so it fuses cosine similarities and ts_rank scores without calibrating them.
rrf_k = 60 is the value from the original paper (Cormack et al., 2009); larger k flattens the
advantage of being ranked first.
"""
from __future__ import annotations

from lexrag.retrieval.types import RetrievedChunk


def rrf_fuse(result_lists: dict[str, list[RetrievedChunk]], rrf_k: int = 60,
             weights: dict[str, float] | None = None, k: int | None = None) -> list[RetrievedChunk]:
    weights = weights or {}
    fused: dict[int, RetrievedChunk] = {}
    scores: dict[int, float] = {}
    for name, results in result_lists.items():
        w = weights.get(name, 1.0)
        for rank, chunk in enumerate(results, 1):
            if chunk.id not in fused:
                fused[chunk.id] = chunk
            else:  # keep per-stage ranks/scores from every list
                fused[chunk.id].ranks.update(chunk.ranks)
                fused[chunk.id].scores.update(chunk.scores)
            scores[chunk.id] = scores.get(chunk.id, 0.0) + w / (rrf_k + rank)
    ordered = sorted(fused.values(), key=lambda c: scores[c.id], reverse=True)
    for rank, chunk in enumerate(ordered, 1):
        chunk.score = scores[chunk.id]
        chunk.ranks["rrf"], chunk.scores["rrf"] = rank, chunk.score
    return ordered[:k] if k else ordered
