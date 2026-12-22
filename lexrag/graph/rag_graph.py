"""LangGraph state machine for one question (ARCHITECTURE.md §6.1).

 contextualize ─► plan ─┬─ chitchat ─────────────────────────────────────────────► chitchat ─► END
                        └─ law ─► retrieve ─► grade ─┬─ relevant ─────────────────► generate ─► END
                                     ▲               ├─ none, retries left ─► rewrite ─┘(→ retrieve)
                                     └───────────────┘
                                                     └─ none, no retries ─────────► refuse ──► END

Disabled techniques are pass-through: without `crag.enabled` the graph is contextualize → plan → retrieve →
generate, which reproduces the Phase 3 behaviour exactly.
"""
from __future__ import annotations

import time
from typing import Any, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, START, StateGraph

from lexrag.generation.answer import GenerationStats, fit_budget, generate_grounded, generate_legacy
from lexrag.generation.nli import live as nli_live
from lexrag.graph import crag
from lexrag.memory import as_context
from lexrag.model.models import NOT_COVERED, GroundedAnswer
from lexrag.prompts.prompt_library import PROMPT_REGISTRY
from lexrag.query.engine import QueryBundle
from lexrag.query.rewrite import rewrite_personal, rewrite_question
from lexrag.retrieval.types import Filters, RetrievedChunk


class RAGState(TypedDict, total=False):
    question: str
    chat_history: list
    filters: Filters | None
    facts: list[str]                      # saved details about the person asking (lexrag/memory.py)
    standalone: str
    bundle: QueryBundle
    ranked: list[RetrievedChunk]          # latest retrieval, rank order
    context: list[RetrievedChunk]         # what the generator sees (after CRAG filter, budget, reorder)
    attempts: int
    tried: list[str]
    answer: GroundedAnswer
    stats: GenerationStats
    timings: dict[str, float]
    trace: dict[str, Any]


def build_graph(svc):
    """svc: RAGService (llm, query engine, retriever, generation and CRAG configs)."""
    engine, cfg = svc.engine, svc.crag_cfg

    def _time(state: RAGState, key: str, t0: float) -> dict[str, float]:
        timings = dict(state.get("timings") or {})
        timings[key] = timings.get(key, 0.0) + time.perf_counter() - t0
        return timings

    def contextualize(state: RAGState) -> dict:
        t = time.perf_counter()
        q, facts = state["question"], state.get("facts") or []
        if facts:
            q, facts = rewrite_personal(svc.llm, q, state.get("chat_history"), facts, engine.stats)
        else:
            q = rewrite_question(svc.llm, q, state.get("chat_history"))
        return {"standalone": q, "facts": facts, "attempts": 0, "tried": [],
                "trace": {"memory": len(facts)} if facts else {}, "timings": _time(state, "rewrite", t)}

    def plan(state: RAGState) -> dict:
        t = time.perf_counter()
        bundle = engine.plan(state["standalone"], state.get("filters"))
        trace = {**state["trace"], **bundle.trace()}
        return {"bundle": bundle, "trace": trace, "timings": _time(state, "plan", t)}

    def retrieve(state: RAGState) -> dict:
        ranked = engine.retrieve(state["bundle"])
        timings = dict(state["timings"])
        for k, v in engine.last_timings.items():
            if k != "plan":
                timings[f"retrieval.{k}"] = timings.get(f"retrieval.{k}", 0.0) + v
        tried = [*state["tried"], state["bundle"].queries[0]]
        return {"ranked": ranked, "attempts": state["attempts"] + 1, "tried": tried, "timings": timings}

    def grade(state: RAGState) -> dict:
        t = time.perf_counter()
        ranked = state["ranked"]
        keep = crag.grade(engine.llm, state["standalone"], ranked, cfg, engine.stats)
        engine.check()                                     # strict (evals): a failed grade must not pass silently
        grades = state["trace"].get("grades", []) + [
            {"attempt": state["attempts"], "relevant": None if keep is None else [ranked[i].id for i in keep],
             "of": [c.id for c in ranked]}]
        if keep is None:                                   # grader failed → don't block the answer
            ctx = ranked
        else:
            ctx = [ranked[i] for i in keep] if cfg.filter else (ranked if keep else [])
        return {"context": ctx, "trace": {**state["trace"], "grades": grades}, "timings": _time(state, "grade", t)}

    def after_grade(state: RAGState) -> str:
        if state["context"]:
            return "generate"
        return "rewrite" if state["attempts"] <= cfg.max_retries else "refuse"

    def rewrite(state: RAGState) -> dict:
        t = time.perf_counter()
        q = crag.rewrite(engine.llm, state["standalone"], state["tried"], engine.stats)
        engine.check()
        old = state["bundle"]
        # retry: rewritten query, no act filter (a wrong filter is a common cause of empty results), no
        # decomposition — a plain, broader search
        new = QueryBundle(question=old.question, route=old.route,
                          filters=Filters(session_id=old.filters.session_id)
                          if old.filters and old.filters.session_id else None,
                          queries=[q or old.question])
        rewrites = state["trace"].get("rewrites", []) + [q]
        return {"bundle": new, "trace": {**state["trace"], "rewrites": rewrites},
                "timings": _time(state, "crag_rewrite", t)}

    def after_rewrite(state: RAGState) -> str:
        return "retrieve" if state["trace"]["rewrites"][-1] else "refuse"     # no new query to try → refuse

    def refuse(state: RAGState) -> dict:
        return {"answer": GroundedAnswer(answerable=False, answer=NOT_COVERED, attempts=0), "context": [],
                "stats": GenerationStats(), "trace": {**state["trace"], "refused_by": "crag"}}

    def generate(state: RAGState) -> dict:
        t = time.perf_counter()
        pool = state["context"] if cfg.enabled else state["ranked"]
        ctx = svc.retriever.context_order(fit_budget(list(pool), svc.gen_cfg.max_context_chars))
        facts = state.get("facts") or []
        if svc.gen_cfg.mode == "legacy":
            answer, stats = generate_legacy(svc.llm, state["question"], ctx, state.get("chat_history"))
        else:
            answer, stats = generate_grounded(svc.llm, state["question"] + as_context(facts), ctx, state.get("chat_history"),
                                              svc.gen_cfg.structured_method, nli=svc.serving and nli_live(),
                                              rules=svc.serving)
        update = {}
        if facts and not answer.answerable:                # saved details must never cost someone an answer
            answer, again = generate_grounded(svc.llm, state["question"], ctx, state.get("chat_history"),
                                              svc.gen_cfg.structured_method, nli=svc.serving and nli_live(),
                                              rules=svc.serving)
            stats.add(again)
            update = {"trace": {k: v for k, v in state["trace"].items() if k != "memory"} | {"personal": True}}
        return {"answer": answer, "stats": stats, "context": ctx, "timings": _time(state, "generate", t), **update}

    def chitchat(state: RAGState) -> dict:
        t = time.perf_counter()
        raw = (PROMPT_REGISTRY["chitchat"] | svc.llm).invoke(
            {"input": state["question"], "chat_history": state.get("chat_history") or []})
        stats = GenerationStats(llm_calls=1)
        stats.add_usage(raw)
        answer = GroundedAnswer(answerable=True, answer=StrOutputParser().invoke(raw).strip(), confidence="high")
        return {"answer": answer, "stats": stats, "ranked": [], "context": [], "timings": _time(state, "generate", t)}

    g = StateGraph(RAGState)
    for name, fn in [("contextualize", contextualize), ("plan", plan), ("retrieve", retrieve),
                     ("generate", generate), ("chitchat", chitchat)]:
        g.add_node(name, fn)
    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "plan")
    g.add_conditional_edges("plan", lambda s: "chitchat" if s["bundle"].route == "chitchat" else "retrieve",
                            ["chitchat", "retrieve"])
    if cfg.enabled:
        g.add_node("grade", grade)
        g.add_node("rewrite", rewrite)
        g.add_node("refuse", refuse)
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "refuse"])
        g.add_conditional_edges("rewrite", after_rewrite, ["retrieve", "refuse"])
        g.add_edge("refuse", END)
    else:
        g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    g.add_edge("chitchat", END)
    return g.compile()
