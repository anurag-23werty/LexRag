"""Query planner: route + act filter + multi-hop decomposition in one structured call (ARCHITECTURE.md §6.1).

    plan = plan_query(llm, "Under the BNSS, how long can police hold an arrested person, and what if they exceed it?")
    plan.route == "law"; plan.acts == ["bnss"]; len(plan.sub_questions) == 2
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from lexrag.query.llm_call import CallStats, structured

ACTS = ("constitution", "bns", "bnss", "bsa")
Route = Literal["law", "uploads", "chitchat"]


class QueryPlan(BaseModel):
    route: Route = "law"
    acts: list[Literal["constitution", "bns", "bnss", "bsa"]] = Field(default_factory=list)
    sub_questions: list[str] = Field(default_factory=list, description="2-3 self-contained search questions, or []")

    @field_validator("sub_questions")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        v = [q.strip() for q in v if q and q.strip()]
        return v[:3] if len(v) >= 2 else []        # one "sub-question" is no decomposition


# Guard for the act filter: a wrong filter silently loses the answer, so the planner's acts are applied only
# when the question itself names an act (repealed acts map to their replacements: IPC → bns, CrPC → bnss).
_ACT_PATTERNS = {
    "constitution": r"\bconstitution\b",
    "bns": r"\b(bns|bharatiya nyaya sanhita|ipc|indian penal code)\b",
    "bnss": r"\b(bnss|bharatiya nagarik suraksha sanhita|crpc|cr\.p\.c|code of criminal procedure)\b",
    "bsa": r"\b(bsa|bharatiya sakshya adhiniyam|evidence act)\b",
}


def explicit_acts(question: str) -> list[str]:
    q = question.lower()
    return [a for a, pat in _ACT_PATTERNS.items() if re.search(pat, q)]


def plan_query(llm, question: str, stats: CallStats | None = None) -> QueryPlan:
    plan = structured(llm, "query_plan", QueryPlan, {"question": question}, stats)
    if plan is None:                               # planner failed → safest default: search everything
        return QueryPlan(route="law", acts=[], sub_questions=[])
    return plan
