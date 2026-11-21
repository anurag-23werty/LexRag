"""Post-retrieval steps: MMR diversification, parent expansion, long-context reordering."""
from __future__ import annotations

import math

from sqlalchemy import text

from lexrag.db.session import get_engine
from lexrag.ingestion.embed import _from_pg
from lexrag.retrieval.types import CHUNK_COLUMNS, RetrievedChunk, row_to_chunk


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def mmr(query_vec: list[float], chunks: list[RetrievedChunk], k: int, lambda_mult: float = 0.5) -> list[RetrievedChunk]:
    """Maximal Marginal Relevance: greedily pick the chunk maximising
    λ·sim(query, d) − (1−λ)·max sim(d, already picked). λ=1 → pure relevance, λ=0 → pure diversity."""
    if len(chunks) <= k:
        return chunks
    with get_engine().connect() as conn:
        rows = conn.execute(text("SELECT id, embedding::text FROM chunks WHERE id = ANY(:ids)"),
                            {"ids": [c.id for c in chunks]}).all()
    vecs = {i: _from_pg(v) for i, v in rows if v}
    pool = [c for c in chunks if c.id in vecs]
    rel = {c.id: _cos(query_vec, vecs[c.id]) for c in pool}
    picked: list[RetrievedChunk] = []
    while pool and len(picked) < k:
        best = max(pool, key=lambda c: lambda_mult * rel[c.id]
                   - (1 - lambda_mult) * max((_cos(vecs[c.id], vecs[p.id]) for p in picked), default=0.0))
        picked.append(best)
        pool.remove(best)
    for rank, c in enumerate(picked, 1):
        c.ranks["mmr"] = rank
    return picked


def expand_parents(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Replace child chunks with their parent (the whole provision), keeping the best-ranked position and
    merging children that share a parent. Chunks without a parent pass through unchanged."""
    parent_ids = list({c.parent_id for c in chunks if c.parent_id})
    if not parent_ids:
        return chunks
    with get_engine().connect() as conn:
        rows = conn.execute(text(f"SELECT {CHUNK_COLUMNS} FROM chunks c WHERE c.id = ANY(:ids)"),
                            {"ids": parent_ids}).all()
    parents = {r.id: row_to_chunk(r) for r in rows}
    out: list[RetrievedChunk] = []
    seen: dict[int, RetrievedChunk] = {}
    for c in chunks:
        if not c.parent_id or c.parent_id not in parents:
            out.append(c)
            continue
        if c.parent_id in seen:
            seen[c.parent_id].expanded_from.append(c.id)
            continue
        p = parents[c.parent_id]
        p.score, p.ranks, p.scores, p.expanded_from = c.score, dict(c.ranks), dict(c.scores), [c.id]
        seen[c.parent_id] = p
        out.append(p)
    return out


def dedupe(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen, out = set(), []
    for c in chunks:
        if c.id not in seen:
            seen.add(c.id)
            out.append(c)
    return out


def long_context_reorder(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """'Lost in the middle' (Liu et al., 2023): LLMs use the start and end of the context best.
    Ranked [1,2,3,4,5] → [1,3,5,4,2]: best at the edges, weakest in the middle."""
    front, back = chunks[0::2], chunks[1::2]
    return front + back[::-1]
