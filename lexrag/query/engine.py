"""Query-side techniques around a RetrievalPipeline (ARCHITECTURE.md §6.1, §6.3).

    engine = QueryEngine(load_pipeline("step8_decompose"))
    bundle = engine.plan("Compare bail for bailable and non-bailable offences")
    chunks = engine.retrieve(bundle)

plan()      planner (route + act filter + sub-questions) → multi-query variants → HyDE passage
retrieve()  main question (with variants / HyDE) fused by RRF and reranked; each sub-question retrieved on its
            own; the lists interleaved so every hop of a multi-hop question gets a slot near the top.

Every technique is switched by the pipeline config, so the ablation can add them one at a time:

    query:  {multi_query: 3, hyde: false, decompose: true}
    router: {enabled: true}
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from lexrag.query.hyde import hypothetical_passage
from lexrag.query.llm_call import CallStats, is_infra_error
from lexrag.query.multi_query import expand_queries
from lexrag.query.planner import QueryPlan, explicit_acts, plan_query
from lexrag.retrieval.lookup import MAX_ENTRIES, is_table
from lexrag.retrieval.pipeline import RetrievalPipeline
from lexrag.retrieval.post import dedupe
from lexrag.retrieval.types import Filters, RetrievedChunk


class QueryCfg(BaseModel):
    multi_query: int = 0          # number of extra reformulations (0 = off)
    hyde: bool = False
    decompose: bool = False
    model: str | None = None      # transform model; default: config.yaml query_llm.model_name


class RouterCfg(BaseModel):
    enabled: bool = False         # route (law / uploads / chitchat) + act filter
    act_filter: Literal["soft", "hard", "off"] = "soft"
    # soft: filtered and unfiltered results interleaved (a filter can promote, never lose, a provision);
    # hard: filtered only. Hard lost "complaint for a BNS s.85 offence" (answer is in BNSS s.220).
    chitchat_max_words: int = 8   # longer messages are never routed away from retrieval


@dataclass
class QueryBundle:
    question: str                                   # standalone question (after history rewrite)
    route: str = "law"
    filters: Filters | None = None
    queries: list[str] = field(default_factory=list)
    hyde_text: str | None = None
    sub_questions: list[str] = field(default_factory=list)
    plan: QueryPlan | None = None

    def trace(self) -> dict:
        return {"route": self.route, "acts": (self.filters.acts if self.filters else None),
                "queries": self.queries, "sub_questions": self.sub_questions, "hyde": bool(self.hyde_text)}


def interleave(lists: list[list[RetrievedChunk]], k: int) -> list[RetrievedChunk]:
    """Round-robin merge: a1, b1, c1, a2, b2, … (duplicates dropped), first k. First Schedule entries come on top of k."""
    merged: list[RetrievedChunk] = []
    for i in range(max((len(x) for x in lists), default=0)):
        merged.extend(lst[i] for lst in lists if i < len(lst))
    merged = dedupe(merged)
    return [c for c in merged if not is_table(c)][:k] + [c for c in merged if is_table(c)][:MAX_ENTRIES]


class TransformError(RuntimeError):
    """A query transform or CRAG grade failed while strict (evals): degrading silently would corrupt metrics."""


class QueryEngine:
    def __init__(self, retriever: RetrievalPipeline, llm=None, strict: bool = False):
        self.retriever = retriever
        extra = retriever.config.model_extra or {}
        self.cfg = QueryCfg(**(extra.get("query") or {}))
        self.router = RouterCfg(**(extra.get("router") or {}))
        self._llm = llm
        self.strict = strict      # serve: fall back to the plain question; evals: raise TransformError
        self.stats = CallStats()
        self.last_timings: dict[str, float] = {}

    @property
    def uses_llm(self) -> bool:
        c = self.cfg
        return bool(c.multi_query or c.hyde or c.decompose or self.router.enabled)

    @property
    def llm(self):
        if self._llm is None:
            self._llm = load_query_llm(self.cfg.model)
        return self._llm

    # --- plan --------------------------------------------------------------------------------------------
    def check(self) -> None:
        """Strict mode raises on *infrastructure* errors only (rate limits, network). A model that returns
        unparseable output is real system behaviour: the fallback (plain question) is what gets measured."""
        if self.strict and any(is_infra_error(e) for e in self.stats.errors):
            raise TransformError("; ".join(self.stats.errors[-2:]))

    def plan(self, question: str, filters: Filters | None = None) -> QueryBundle:
        b = self._plan(question, filters)
        self.check()
        return b

    def _plan(self, question: str, filters: Filters | None = None) -> QueryBundle:
        b = QueryBundle(question=question, filters=filters, queries=[question])
        t = time.perf_counter()
        if self.router.enabled or self.cfg.decompose:
            b.plan = plan_query(self.llm, question, self.stats)
            if self.router.enabled:
                b.route = b.plan.route
                if b.route == "chitchat" and len(question.split()) > self.router.chitchat_max_words:
                    b.route = "law"                 # misrouting a legal question costs more than a wasted search
                if b.route == "uploads" and not (filters and filters.session_id):
                    b.route = "law"                 # nothing uploaded in this session → statutes
                if (self.router.act_filter != "off" and b.plan.acts and explicit_acts(question)
                        and not (filters and filters.acts)):
                    b.filters = Filters(acts=list(b.plan.acts), session_id=filters.session_id if filters else None)
            if self.cfg.decompose:
                b.sub_questions = b.plan.sub_questions
        if b.route == "chitchat":
            self.last_timings = {"plan": time.perf_counter() - t}
            return b
        if self.cfg.multi_query:
            b.queries = expand_queries(self.llm, question, self.cfg.multi_query, self.stats)
        if self.cfg.hyde:
            b.hyde_text = hypothetical_passage(self.llm, question, self.stats)
        self.last_timings = {"plan": time.perf_counter() - t}
        return b

    # --- retrieve ----------------------------------------------------------------------------------------
    def retrieve(self, b: QueryBundle) -> list[RetrievedChunk]:
        if b.route == "chitchat":
            return []
        r, timings = self.retriever, dict(self.last_timings)
        main = r.retrieve_multi(b.queries, b.filters, rerank_query=b.question, hyde_text=b.hyde_text)
        _add(timings, r.last_timings)
        soft = bool(b.filters and b.filters.acts and self.router.act_filter == "soft")
        if soft:                                    # filtered first, then the unfiltered search
            unfiltered = Filters(session_id=b.filters.session_id) if b.filters.session_id else None
            main = interleave([main, r.retrieve_multi(b.queries, unfiltered, rerank_query=b.question,
                                                      hyde_text=b.hyde_text)], r.config.final_k)
            _add(timings, r.last_timings)
        if not b.sub_questions:
            self.last_timings = timings
            return main
        lists = [main]
        for sq in b.sub_questions:
            lists.append(r.retrieve_multi([sq], None if soft else b.filters))
            _add(timings, r.last_timings)
        self.last_timings = timings
        return interleave(lists, r.config.final_k)


def _add(acc: dict[str, float], new: dict[str, float]) -> None:
    for k, v in new.items():
        acc[k] = acc.get(k, 0.0) + v


def load_query_llm(model: str | None = None, max_retries: int | None = None):
    """Small structured calls (plan, variants, HyDE, CRAG grading). Defaults to a model with its own free-tier
    quota so transforms don't eat the generator's daily requests."""
    from lexrag.utils.config_loader import load_config
    from lexrag.utils.model_loader import ModelLoader

    qcfg = load_config().get("query_llm", {})
    llm = ModelLoader().load_llm(qcfg.get("provider"), model or qcfg.get("model_name"), temperature=0,
                                 max_tokens=qcfg.get("max_output_tokens", 1024),
                                 reasoning_effort=qcfg.get("reasoning_effort", "low"),
                                 max_retries=qcfg.get("max_retries", 6) if max_retries is None else max_retries)
    return llm
