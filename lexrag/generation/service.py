"""End-to-end RAG, run as a LangGraph state machine (lexrag/graph/rag_graph.py):
history rewrite → plan (route, act filter, decomposition) → multi-query / HyDE → retrieve → CRAG grade
(→ rewrite → retry) → generate → verify citations. Techniques not enabled in the pipeline config are skipped.

    service = RAGService("full")
    result = service.answer("What is the punishment for murder?")
    result.answer.citations, result.trace
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from lexrag.generation.answer import GenerationStats
from lexrag.graph.crag import CragCfg
from lexrag.model.models import GroundedAnswer
from lexrag.query.engine import QueryEngine
from lexrag.query.llm_call import CallStats
from lexrag.retrieval.pipeline import RetrievalPipeline, load_pipeline
from lexrag.retrieval.types import Filters, RetrievedChunk


class GenerationCfg(BaseModel):
    mode: Literal["grounded", "legacy"] = "grounded"
    structured_method: Literal["json_schema", "function_calling"] = "json_schema"
    min_match: float = 90.0                    # citation quote match threshold (0–100)
    max_context_chars: int = 12000             # ≈3k tokens of sources; keeps prompts inside free-tier TPM limits


class LLMCfg(BaseModel):
    provider: str | None = None                # key under `llm:` in config.yaml; default from env/config
    model: str | None = None
    temperature: float | None = None


@dataclass
class RAGResult:
    question: str
    retrieval_query: str
    answer: GroundedAnswer
    chunks: list[RetrievedChunk]               # in prompt order
    pipeline: str
    timings: dict[str, float] = field(default_factory=dict)
    generation: GenerationStats = field(default_factory=GenerationStats)
    ranked: list[RetrievedChunk] = field(default_factory=list)   # retrieval rank order (for retrieval metrics)
    trace: dict = field(default_factory=dict)                    # route, queries, CRAG grades/rewrites
    query_stats: CallStats = field(default_factory=CallStats)    # transform + grading calls


class RAGService:
    def __init__(self, pipeline: str | RetrievalPipeline, llm=None, embedder=None, query_llm=None,
                 serving: bool = False, max_retries: int | None = None):
        self.retriever = load_pipeline(pipeline, embedder=embedder) if isinstance(pipeline, str) else pipeline
        extra = self.retriever.config.model_extra or {}
        self.gen_cfg = GenerationCfg(**extra.get("generation", {}))
        self.llm_cfg = LLMCfg(**extra.get("llm", {}))
        self.crag_cfg = CragCfg(**(extra.get("crag") or {}))
        self.engine = QueryEngine(self.retriever, llm=query_llm)
        self._llm = llm
        self.serving, self.max_retries = serving, max_retries     # serving: switch to the backup model on outages
        from lexrag.graph.rag_graph import build_graph

        self.graph = build_graph(self)

    @property
    def llm(self):
        if self._llm is None:
            from lexrag.utils.model_loader import ModelLoader

            cfg = (self.llm_cfg.provider, self.llm_cfg.model, self.llm_cfg.temperature)
            self._llm = (ModelLoader().load_serving_llm(*cfg) if self.serving
                         else ModelLoader().load_llm(*cfg, max_retries=self.max_retries))
        return self._llm

    def answer(self, question: str, chat_history: list[BaseMessage] | None = None,
               filters: Filters | None = None) -> RAGResult:
        result = None
        for event, payload in self.stream(question, chat_history, filters):
            if event == "result":
                result = payload
        return result

    def stream(self, question: str, chat_history: list[BaseMessage] | None = None,
               filters: Filters | None = None):
        """Yields ("stage", (node, update)) as each graph node finishes, then ("result", RAGResult)."""
        self.engine.stats = CallStats()
        t = time.perf_counter()
        s: dict = {}
        for chunk in self.graph.stream({"question": question, "chat_history": chat_history or [],
                                        "filters": filters}, stream_mode="updates"):
            for node, update in chunk.items():
                s.update(update or {})
                yield "stage", (node, update or {})
        yield "result", self._result(question, s, t)

    def _result(self, question: str, s: dict, t: float) -> RAGResult:
        timings = dict(s.get("timings") or {})
        timings["total"] = time.perf_counter() - t
        trace = {**s.get("trace", {}), "attempts": s.get("attempts", 0)}
        if self.retriever.degraded:     # embedding API down: answered from keyword search only
            trace["degraded"] = "keyword-only retrieval (embedding service unavailable)"
        if getattr(self.retriever, "rerank_backend", None) and s.get("ranked"):
            trace["reranker"] = self.retriever.rerank_backend     # flashrank when cohere fell back
        return RAGResult(question, s["standalone"], s["answer"], s.get("context") or [], self.retriever.config.name,
                         timings, s.get("stats") or GenerationStats(), s.get("ranked") or [], trace,
                         self.engine.stats)
