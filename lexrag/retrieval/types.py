"""Shared retrieval types."""
from __future__ import annotations

from dataclasses import dataclass, field

from lexrag.db.repo import NOT_EXPIRED


@dataclass
class Filters:
    acts: list[str] | None = None          # e.g. ['bns'] when the question says "under BNS"
    session_id: str | None = None          # uploads scope (Phase 6)
    tables: bool = False                   # search the First Schedule table instead of the text of the acts


@dataclass
class RetrievedChunk:
    id: int
    content: str
    refs: list[str]
    structure_path: str | None
    act: str | None
    page: int | None
    parent_id: int | None = None
    context_prefix: str | None = None
    score: float = 0.0                     # score of the stage that last ranked it
    ranks: dict[str, int] = field(default_factory=dict)      # stage → 1-based rank (dense, sparse, rerank…)
    scores: dict[str, float] = field(default_factory=dict)   # stage → raw score
    expanded_from: list[int] = field(default_factory=list)   # child ids merged into this parent
    linked_from: str | None = None         # added by the law graph: the result it is linked to

    @property
    def text_for_rerank(self) -> str:
        return f"{self.context_prefix}\n{self.content}" if self.context_prefix else self.content


CHUNK_COLUMNS = "c.id, c.content, c.refs, c.structure_path, c.act, c.page, c.parent_id, c.context_prefix"


def row_to_chunk(row) -> RetrievedChunk:
    return RetrievedChunk(id=row.id, content=row.content, refs=list(row.refs or []),
                          structure_path=row.structure_path, act=row.act, page=row.page,
                          parent_id=row.parent_id, context_prefix=row.context_prefix)


def filter_sql(filters: Filters | None) -> tuple[str, dict]:
    """Extra WHERE clauses for metadata filters. Uploads share the index with the law texts, so every search is
    scoped: one session's uploads, or (without a session_id) the public corpus only."""
    filters = filters or Filters()
    clauses, params = [], {}
    if not filters.session_id:
        clauses.append(f"c.chunk_type {'=' if filters.tables else '<>'} 'table'")
    if filters.acts:
        clauses.append("c.act = ANY(:acts)")
        params["acts"] = filters.acts
    if filters.session_id:
        clauses.append(f"c.document_id IN (SELECT d.id FROM documents d WHERE d.session_id = :session_id AND {NOT_EXPIRED})")
        params["session_id"] = filters.session_id
    else:
        clauses.append("c.document_id IN (SELECT id FROM documents WHERE session_id IS NULL)")
    return "".join(f" AND {c}" for c in clauses), params
