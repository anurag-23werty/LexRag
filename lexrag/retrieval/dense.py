"""Dense retrieval with pgvector (cosine distance, HNSW).

pgvector's HNSW scan gathers `ef_search` nearest neighbours across the whole table and *then* applies
WHERE filters, so filtering by index_version can silently return fewer than k rows. pgvector ≥ 0.8's
iterative scan keeps searching until k rows pass the filter. `relaxed_order` may emit rows slightly out of
order, so results are re-sorted by exact distance.
"""
from __future__ import annotations

from sqlalchemy import text

from lexrag.db.session import get_engine
from lexrag.ingestion.embed import _to_pg
from lexrag.retrieval.types import CHUNK_COLUMNS, Filters, RetrievedChunk, filter_sql, row_to_chunk


def dense_search(query_vec: list[float], index_version: str, k: int = 30,
                 filters: Filters | None = None, ef_search: int = 100) -> list[RetrievedChunk]:
    extra, params = filter_sql(filters)
    sql = text(f"""
        SELECT {CHUNK_COLUMNS}, c.embedding <=> CAST(:q AS vector) AS distance
        FROM chunks c
        WHERE c.index_version = :ver AND NOT c.is_parent AND c.embedding IS NOT NULL {extra}
        ORDER BY c.embedding <=> CAST(:q AS vector)
        LIMIT :k""")
    with get_engine().begin() as conn:
        conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        conn.execute(text(f"SET LOCAL hnsw.ef_search = {int(max(ef_search, k))}"))
        rows = conn.execute(sql, {"q": _to_pg(query_vec), "ver": index_version, "k": k, **params}).all()
    rows = sorted(rows, key=lambda r: r.distance)
    out = []
    for rank, row in enumerate(rows, 1):
        c = row_to_chunk(row)
        c.score = 1 - float(row.distance)            # cosine similarity
        c.ranks["dense"], c.scores["dense"] = rank, c.score
        out.append(c)
    return out
