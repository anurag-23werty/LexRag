"""Corrective RAG (Yan et al., 2024), simplified for a free tier: one LLM call grades all retrieved passages
(not one call per passage); if none is relevant the query is rewritten in statutory terms and retrieval runs
again (max `max_retries` times); if still nothing is relevant the system refuses without generating.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from lexrag.generation.citation_check import label_for_ref
from lexrag.query.llm_call import CallStats, structured, text
from lexrag.retrieval.types import RetrievedChunk


class CragCfg(BaseModel):
    enabled: bool = False
    max_retries: int = 2
    filter: bool = True                 # pass only relevant passages to the generator
    passage_chars: int = 1500           # each passage is truncated for grading (headings come first)


class Grades(BaseModel):
    relevant_ids: list[int] = Field(description="ids of passages that help answer the question")


def grade(llm, question: str, chunks: list[RetrievedChunk], cfg: CragCfg,
          stats: CallStats | None = None) -> list[int] | None:
    """Indices (0-based) of relevant chunks; None if the grader failed (callers then keep everything)."""
    if not chunks:
        return []
    passages = "\n\n".join(
        f'<passage id="{i}" ref="{label_for_ref(c.refs[0] if c.refs else None)}">\n'
        f"{c.content[: cfg.passage_chars]}\n</passage>" for i, c in enumerate(chunks, 1))
    out = structured(llm, "crag_grade", Grades, {"question": question, "passages": passages}, stats)
    if out is None:
        return None
    return sorted({i - 1 for i in out.relevant_ids if 1 <= i <= len(chunks)})


def rewrite(llm, question: str, tried: list[str], stats: CallStats | None = None) -> str | None:
    q = text(llm, "crag_rewrite", {"question": question, "tried": "; ".join(tried)}, stats)
    return q if q and q not in tried else None
