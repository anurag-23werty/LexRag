"""HyDE (Gao et al., 2022): embed a hypothetical statute passage for dense search; keyword search keeps the
real question (a hallucinated passage would add wrong keywords)."""
from __future__ import annotations

from lexrag.query.llm_call import CallStats, text


def hypothetical_passage(llm, question: str, stats: CallStats | None = None) -> str | None:
    return text(llm, "hyde", {"question": question}, stats)
