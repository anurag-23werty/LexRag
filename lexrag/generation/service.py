"""End-to-end RAG: rewrite (if chat history) → retrieve → order context → generate → verify.

    service = RAGService("full")
    result = service.answer("What is the punishment for murder?")
    result.answer.citations
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from lexrag.generation.answer import GenerationStats, fit_budget, generate_grounded, generate_legacy
from lexrag.model.models import GroundedAnswer
from lexrag.query.rewrite import rewrite_question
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


class RAGService:
    def __init__(self, pipeline: str | RetrievalPipeline, llm=None, embedder=None):
        self.retriever = load_pipeline(pipeline, embedder=embedder) if isinstance(pipeline, str) else pipeline
        extra = self.retriever.config.model_extra or {}
        self.gen_cfg = GenerationCfg(**extra.get("generation", {}))
        self.llm_cfg = LLMCfg(**extra.get("llm", {}))
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:
            from lexrag.utils.model_loader import ModelLoader

            self._llm = ModelLoader().load_llm(self.llm_cfg.provider, self.llm_cfg.model, self.llm_cfg.temperature)
        return self._llm

    def answer(self, question: str, chat_history: list[BaseMessage] | None = None,
               filters: Filters | None = None) -> RAGResult:
        timings: dict[str, float] = {}

        t = time.perf_counter()
        query = rewrite_question(self.llm, question, chat_history)
        timings["rewrite"] = time.perf_counter() - t

        chunks = self.retriever.retrieve(query, filters)
        timings.update({f"retrieval.{k}": v for k, v in self.retriever.last_timings.items()})
        context = self.retriever.context_order(fit_budget(chunks, self.gen_cfg.max_context_chars))

        t = time.perf_counter()
        if self.gen_cfg.mode == "legacy":
            answer, stats = generate_legacy(self.llm, question, context, chat_history)
        else:
            answer, stats = generate_grounded(self.llm, question, context, chat_history,
                                              self.gen_cfg.structured_method, self.gen_cfg.min_match)
        timings["generate"] = time.perf_counter() - t
        timings["total"] = sum(v for k, v in timings.items() if not k.startswith("retrieval.")) + sum(
            self.retriever.last_timings.values())
        return RAGResult(question, query, answer, context, self.retriever.config.name, timings, stats, chunks)
