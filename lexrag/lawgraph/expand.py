"""Add the provisions that the best results refer to, or that refer to them.

"What can Parliament do once the President takes over a State?" finds Article 357. The answer also needs Article 356,
which 357 names but which shares few words with the question. Links are followed one step from the top results only, and
the linked provisions closest in meaning to the question are kept. Nothing that search found is dropped.
"""
from __future__ import annotations

from sqlalchemy import text

from lexrag.db.session import get_engine
from lexrag.lawgraph.store import neighbours
from lexrag.retrieval.lookup import is_table
from lexrag.retrieval.types import CHUNK_COLUMNS, RetrievedChunk, row_to_chunk

SEEDS = 2                    # results whose links are followed
ADDED = 2
AFTER = 4                    # the first results keep their places


def add_linked(ranked: list[RetrievedChunk], question_vec: list[float] | None, index_version: str) -> list[RetrievedChunk]:
    sections = [c for c in ranked if not is_table(c)]
    if question_vec is None or not sections:
        return ranked
    seeds = list(dict.fromkeys(c.refs[0] for c in sections if c.refs))[:SEEDS]
    have = {r for c in sections for r in c.refs}
    links = {}
    for n in neighbours(seeds):
        # a long range ("sections 1 to 50") says little about any one of them; Schedule entries are looked up elsewhere
        if not n.broad and n.ref not in have and not n.ref.startswith("bnss/schedule-first-"):
            links.setdefault(n.ref, n)
    linked = _closest(list(links), question_vec, index_version)
    for c in linked:
        n = links[next(r for r in c.refs if r in links)]
        c.linked_from = n.seed
    out = sections[:AFTER] + linked + sections[AFTER:] + [c for c in ranked if is_table(c)]
    return list({c.id: c for c in out}.values())


def _closest(refs: list[str], vec: list[float], index_version: str) -> list[RetrievedChunk]:
    """For each provision its best-matching passage; of those, the few closest to the question."""
    if not refs:
        return []
    with get_engine().connect() as conn:
        rows = conn.execute(text(f"""
            WITH best AS (
                SELECT DISTINCT ON (r) COALESCE(c.parent_id, c.id) AS id, c.embedding <=> CAST(:vec AS vector) AS distance
                FROM chunks c CROSS JOIN LATERAL unnest(c.refs) AS r
                WHERE c.index_version = :v AND c.refs && CAST(:refs AS text[]) AND r = ANY(:refs)
                  AND c.embedding IS NOT NULL AND c.document_id IN (SELECT id FROM documents WHERE session_id IS NULL)
                ORDER BY r, distance)
            SELECT {CHUNK_COLUMNS} FROM (SELECT id, min(distance) AS distance FROM best GROUP BY id) b
            JOIN chunks c ON c.id = b.id ORDER BY b.distance LIMIT :n"""),
            {"vec": str(vec), "v": index_version, "refs": refs, "n": ADDED}).all()
    return [row_to_chunk(r) for r in rows]
