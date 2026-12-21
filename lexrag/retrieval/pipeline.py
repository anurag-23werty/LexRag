"""Config-driven retrieval pipeline (ARCHITECTURE.md §6–7).

    pipeline = load_pipeline("full")
    chunks = pipeline.retrieve("what is the punishment for murder")

Configs live in lexrag/config/pipelines/*.yaml. A config may `extends:` another; keys are deep-merged,
so each ablation step only states what it changes.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from lexrag.lawgraph.expand import add_linked
from lexrag.logger.custom_logger import GLOBAL_LOGGER as log
from lexrag.retrieval import lookup
from lexrag.retrieval.dense import dense_search
from lexrag.retrieval.hybrid import rrf_fuse
from lexrag.retrieval.post import dedupe, expand_parents, long_context_reorder, mmr
from lexrag.retrieval.rerank import rerank, rerank_hosted
from lexrag.retrieval.sparse import sparse_search
from lexrag.retrieval.types import Filters, RetrievedChunk

PIPELINES_DIR = Path(__file__).resolve().parents[1] / "config" / "pipelines"


# --- config schema -----------------------------------------------------------------------------------------
class ChunkingCfg(BaseModel):
    strategy: Literal["fixed", "recursive", "structure_aware", "parent_child"] = "structure_aware"
    contextual: Literal["none", "structural", "llm"] = "none"
    version: str = "v2"                          # v1 = mistral-embed vectors, v2 = Qwen3; never mixed

    @property
    def index_version(self) -> str:
        suffix = {"none": "", "structural": "+ctx_struct", "llm": "+ctx_llm"}[self.contextual]
        return f"{self.strategy}{suffix}@{self.version}"


class RetrievalCfg(BaseModel):
    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    k: int = 30                                  # candidates per retriever
    rrf_k: int = 60
    weights: dict[str, float] = Field(default_factory=dict)


class MMRCfg(BaseModel):
    fetch_k: int = 20
    lambda_mult: float = 0.5


class RerankCfg(BaseModel):
    enabled: bool = False
    backend: Literal["flashrank", "cohere", "cross_encoder"] = "flashrank"
    model: str = "ms-marco-MiniLM-L-12-v2"
    candidates: int = 30                         # how many fused candidates the cross-encoder scores
    local_candidates: int = 20                   # cohere only: candidates when the local fallback takes over


class PostCfg(BaseModel):
    mmr: MMRCfg | None = None
    reorder: bool = False                        # long-context reordering (applied when building LLM context)


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="allow")     # query/router/crag/generation keys arrive in later phases
    name: str
    description: str = ""
    chunking: ChunkingCfg = Field(default_factory=ChunkingCfg)
    retrieval: RetrievalCfg = Field(default_factory=RetrievalCfg)
    rerank: RerankCfg = Field(default_factory=RerankCfg)
    post: PostCfg = Field(default_factory=PostCfg)
    lookup: bool = False                         # sections named by number, and the BNSS First Schedule
    graph: bool = False                          # add provisions the best results refer to (law graph)
    final_k: int = 6                             # chunks handed to the generator


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config_dict(name: str, _seen: tuple[str, ...] = ()) -> dict:
    if name in _seen:
        raise ValueError(f"circular extends: {' → '.join((*_seen, name))}")
    path = PIPELINES_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no pipeline config {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("extends", None)
    if parent:
        data = _deep_merge(load_config_dict(parent, (*_seen, name)), data)
    data["name"] = name
    return data


def list_pipelines() -> list[str]:
    return sorted(p.stem for p in PIPELINES_DIR.glob("*.yaml"))


TABLE_CANDIDATES = 8


# --- pipeline ----------------------------------------------------------------------------------------------
class RetrievalPipeline:
    def __init__(self, config: PipelineConfig, embedder=None):
        self.config = config
        self._embedder = embedder
        self.last_timings: dict[str, float] = {}
        # Serving: if the embedding API is down, a hybrid pipeline answers from keyword search alone instead of
        # failing. Evals turn this off so a provider outage can never silently lower the measured numbers.
        self.allow_sparse_fallback = True
        self.rerank_backend: str | None = None      # reranker that ran last (cohere may fall back to flashrank)
        self.degraded = False                       # True when the last retrieval ran without dense search

    @property
    def embedder(self):
        if self._embedder is None:
            from lexrag.ingestion.embed import CachedEmbedder

            self._embedder = CachedEmbedder()
        return self._embedder

    def retrieve(self, query: str, filters: Filters | None = None) -> list[RetrievedChunk]:
        """Ranked chunks, best first (rank order is what retrieval metrics score)."""
        return self.retrieve_multi([query], filters)

    def retrieve_multi(self, queries: list[str], filters: Filters | None = None, rerank_query: str | None = None,
                       hyde_text: str | None = None, final_k: int | None = None) -> list[RetrievedChunk]:
        """Search every query (dense ∥ keyword per query), fuse all lists with RRF, then rerank once against
        `rerank_query` (default: the first query, i.e. the user's question).

        hyde_text  replaces the first query's *dense* vector with the embedding of a hypothetical passage;
                   keyword search still uses the real question.
        """
        cfg, timings = self.config, {}
        rerank_query = rerank_query or queries[0]
        use_dense = cfg.retrieval.mode in ("dense", "hybrid")
        needs_vec = use_dense or cfg.post.mmr is not None

        t = time.perf_counter()
        vecs: dict[str, list[float]] = {}
        hyde_vec = None
        self.degraded = False
        if needs_vec:
            texts = list(dict.fromkeys([*queries, rerank_query]))
            try:
                # with a keyword fallback at hand, a visitor shouldn't wait through long retries
                vecs = dict(zip(texts, self.embedder.embed_queries(texts, retries=2 if self.allow_sparse_fallback else 5),
                                strict=True))
                if hyde_text and use_dense:              # an imagined passage, so it is embedded as a passage
                    [hyde_vec] = self.embedder.embed([hyde_text])
            except Exception as e:
                if not self.allow_sparse_fallback or cfg.retrieval.mode == "dense":
                    raise
                log.error("embedding failed; falling back to keyword-only retrieval", error=str(e)[:300])
                self.degraded = True
        timings["embed"] = time.perf_counter() - t

        t = time.perf_counter()
        per_query = [self._candidates(q, filters, hyde_vec if (i == 0 and hyde_vec) else vecs.get(q))
                     for i, q in enumerate(queries)]
        candidates = (per_query[0] if len(per_query) == 1 else
                      rrf_fuse({f"q{i}": lst for i, lst in enumerate(per_query)}, cfg.retrieval.rrf_k))
        lookups = cfg.lookup and not (filters and filters.session_id)
        table: list[RetrievedChunk] = []
        if lookups and lookup.may_need_schedule(rerank_query):
            # ranked together with the sections, so this needs no second rerank
            table = self._candidates(rerank_query, Filters(tables=True), vecs.get(rerank_query))[:TABLE_CANDIDATES]
            candidates = table + candidates[: cfg.rerank.candidates]
        timings["retrieve"] = time.perf_counter() - t

        want = final_k or cfg.final_k
        result = self._finish(rerank_query, candidates, vecs.get(rerank_query), timings,
                              want + TABLE_CANDIDATES if table else want,
                              private=bool(filters and filters.session_id))
        if lookups:
            result = lookup.place(rerank_query, result, cfg.chunking.index_version, want)
        if cfg.graph and not (filters and filters.session_id):
            t = time.perf_counter()
            result = add_linked(result, vecs.get(rerank_query), cfg.chunking.index_version)
            timings["graph"] = time.perf_counter() - t
        self.last_timings = timings
        return result

    def _candidates(self, query: str, filters: Filters | None, dense_vec) -> list[RetrievedChunk]:
        cfg = self.config
        version = cfg.chunking.index_version
        lists: dict[str, list[RetrievedChunk]] = {}
        if cfg.retrieval.mode in ("dense", "hybrid") and dense_vec is not None:
            lists["dense"] = dense_search(dense_vec, version, cfg.retrieval.k, filters)
        if cfg.retrieval.mode in ("sparse", "hybrid"):
            lists["sparse"] = sparse_search(query, version, cfg.retrieval.k, filters)
        return (rrf_fuse(lists, cfg.retrieval.rrf_k, cfg.retrieval.weights) if len(lists) > 1
                else next(iter(lists.values())))

    def _finish(self, query: str, candidates: list[RetrievedChunk], qvec, timings: dict,
                final_k: int, private: bool = False) -> list[RetrievedChunk]:
        """MMR → rerank → parent expansion → dedupe → top final_k."""
        cfg = self.config
        # parent_child: several children can share a parent, so keep extra before expanding
        keep = final_k * 3 if cfg.chunking.strategy == "parent_child" else final_k

        if cfg.post.mmr and qvec is not None:
            t = time.perf_counter()
            pool = candidates[: cfg.post.mmr.fetch_k]
            target = cfg.rerank.candidates if cfg.rerank.enabled else keep
            candidates = mmr(qvec, pool, target, cfg.post.mmr.lambda_mult)
            timings["mmr"] = time.perf_counter() - t

        if cfg.rerank.enabled:
            t = time.perf_counter()
            tables = sum(map(lookup.is_table, candidates))         # looked up on top of the usual candidates
            pool, self.rerank_backend = candidates[: cfg.rerank.candidates + tables], cfg.rerank.backend
            if cfg.rerank.backend == "cohere":
                candidates, self.rerank_backend = rerank_hosted(
                    query, pool, cfg.rerank.model, keep, cfg.rerank.local_candidates, private=private,
                    strict=not self.allow_sparse_fallback)
            else:
                candidates = rerank(query, pool, cfg.rerank.backend, cfg.rerank.model, top_n=keep)
            timings["rerank"] = timings.get("rerank", 0.0) + time.perf_counter() - t
        else:
            candidates = candidates[:keep]

        if cfg.chunking.strategy == "parent_child":
            candidates = expand_parents(candidates)
        return dedupe(candidates)[:final_k]

    def context_order(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Order in which chunks are placed into the LLM prompt."""
        return long_context_reorder(chunks) if self.config.post.reorder else chunks


def load_pipeline(name: str, embedder=None, **overrides) -> RetrievalPipeline:
    data = _deep_merge(load_config_dict(name), overrides)
    return RetrievalPipeline(PipelineConfig(**data), embedder=embedder)
