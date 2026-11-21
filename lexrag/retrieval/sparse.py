"""Keyword retrieval with Postgres full-text search.

Ranking, in order:
1. coordination — how many distinct query terms the chunk contains. `websearch_to_tsquery` would AND every
   term, so natural questions ("what is the punishment for murder of a public servant") match almost
   nothing; instead we OR the terms and rank chunks matching *more* of them first (as Lucene's coord did).
2. ts_rank_cd over a field-weighted tsvector (heading A > context prefix B > body D, migration 002), with
   normalisation 1 (÷ 1 + log length) so long chunks don't win by size alone.
"""
from __future__ import annotations

from sqlalchemy import text

from lexrag.db.session import get_engine
from lexrag.retrieval.types import CHUNK_COLUMNS, Filters, RetrievedChunk, filter_sql, row_to_chunk


def sparse_search(query: str, index_version: str, k: int = 30,
                  filters: Filters | None = None) -> list[RetrievedChunk]:
    extra, params = filter_sql(filters)
    sql = text(f"""
        WITH q AS (
            SELECT NULLIF(replace(plainto_tsquery('english', :query)::text, '&', '|'), '')::tsquery AS or_q,
                   ARRAY(SELECT DISTINCT lexeme FROM unnest(to_tsvector('english', :query))) AS terms
        )
        SELECT {CHUNK_COLUMNS},
               (SELECT count(*) FROM unnest(q.terms) t WHERE c.tsv @@ quote_literal(t)::tsquery) AS matched,
               ts_rank_cd(c.tsv, q.or_q, 1) AS rank_score
        FROM chunks c, q
        WHERE q.or_q IS NOT NULL AND c.index_version = :ver AND NOT c.is_parent AND c.tsv @@ q.or_q {extra}
        ORDER BY matched DESC, rank_score DESC, c.id
        LIMIT :k""")
    with get_engine().connect() as conn:
        rows = conn.execute(sql, {"query": query, "ver": index_version, "k": k, **params}).all()
    out = []
    for rank, row in enumerate(rows, 1):
        c = row_to_chunk(row)
        c.score = float(row.matched) + float(row.rank_score)   # for display; ranking uses the ORDER BY
        c.ranks["sparse"], c.scores["sparse"] = rank, c.score
        out.append(c)
    return out
