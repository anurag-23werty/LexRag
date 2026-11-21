"""Multi-query expansion: n reformulations, each retrieved separately and fused with RRF (ARCHITECTURE.md §6.3)."""
from __future__ import annotations

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from lexrag.query.llm_call import CallStats, structured


class Queries(BaseModel):
    queries: list[str] = Field(description="Alternative search queries")


def expand_queries(llm, question: str, n: int = 3, stats: CallStats | None = None) -> list[str]:
    """[question, *variants] with near-duplicates of the question (or each other) removed."""
    out = structured(llm, "multi_query", Queries, {"question": question, "n": n}, stats)
    queries = [question]
    for q in (out.queries if out else [])[:n]:
        q = q.strip()
        if q and all(fuzz.ratio(q.lower(), x.lower()) < 90 for x in queries):
            queries.append(q)
    return queries
