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

from lexrag.retrieval.dense import dense_search
from lexrag.retrieval.hybrid import rrf_fuse
from lexrag.retrieval.post import dedupe, expand_parents, long_context_reorder, mmr
from lexrag.retrieval.rerank import rerank
from lexrag.retrieval.sparse import sparse_search
from lexrag.retrieval.types import Filters, RetrievedChunk

PIPELINES_DIR = Path(__file__).resolve().parents[1] / "config" / "pipelines"


# --- config schema -----------------------------------------------------------------------------------------
class ChunkingCfg(BaseModel):
    strategy: Literal["fixed", "recursive", "structure_aware", "parent_child"] = "structure_aware"
    contextual: Literal["none", "structural", "llm"] = "none"
    version: str = "v1"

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
    backend: Literal["flashrank", "cross_encoder"] = "flashrank"
    model: str = "ms-marco-MiniLM-L-12-v2"
    candidates: int = 30                         # how many fused candidates the cross-encoder scores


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


# --- pipeline ----------------------------------------------------------------------------------------------
class RetrievalPipeline:
    def __init__(self, config: PipelineConfig, embedder=None):
        self.config = config
        self._embedder = embedder
        self.last_timings: dict[str, float] = {}

    @property
    def embedder(self):
        if self._embedder is None:
            from lexrag.ingestion.embed import CachedEmbedder

            self._embedder = CachedEmbedder()
        return self._embedder

    def retrieve(self, query: str, filters: Filters | None = None) -> list[RetrievedChunk]:
        """Ranked chunks, best first (rank order is what retrieval metrics score)."""
        cfg, timings = self.config, {}
        version = cfg.chunking.index_version
        needs_vec = cfg.retrieval.mode in ("dense", "hybrid") or cfg.post.mmr is not None

        t = time.perf_counter()
        qvec = self.embedder.embed_query(query) if needs_vec else None
        timings["embed"] = time.perf_counter() - t

        t = time.perf_counter()
        lists: dict[str, list[RetrievedChunk]] = {}
        if cfg.retrieval.mode in ("dense", "hybrid"):
            lists["dense"] = dense_search(qvec, version, cfg.retrieval.k, filters)
        if cfg.retrieval.mode in ("sparse", "hybrid"):
            lists["sparse"] = sparse_search(query, version, cfg.retrieval.k, filters)
        candidates = (rrf_fuse(lists, cfg.retrieval.rrf_k, cfg.retrieval.weights) if len(lists) > 1
                      else next(iter(lists.values())))
        timings["retrieve"] = time.perf_counter() - t

        # parent_child: several children can share a parent, so keep extra before expanding
        keep = cfg.final_k * 3 if cfg.chunking.strategy == "parent_child" else cfg.final_k

        if cfg.post.mmr:
            t = time.perf_counter()
            pool = candidates[: cfg.post.mmr.fetch_k]
            target = cfg.rerank.candidates if cfg.rerank.enabled else keep
            candidates = mmr(qvec, pool, target, cfg.post.mmr.lambda_mult)
            timings["mmr"] = time.perf_counter() - t

        if cfg.rerank.enabled:
            t = time.perf_counter()
            candidates = rerank(query, candidates[: cfg.rerank.candidates], cfg.rerank.backend,
                                cfg.rerank.model, top_n=keep)
            timings["rerank"] = time.perf_counter() - t
        else:
            candidates = candidates[:keep]

        if cfg.chunking.strategy == "parent_child":
            candidates = expand_parents(candidates)
        result = dedupe(candidates)[: cfg.final_k]
        self.last_timings = timings
        return result

    def context_order(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Order in which chunks are placed into the LLM prompt."""
        return long_context_reorder(chunks) if self.config.post.reorder else chunks


def load_pipeline(name: str, embedder=None, **overrides) -> RetrievalPipeline:
    data = _deep_merge(load_config_dict(name), overrides)
    return RetrievalPipeline(PipelineConfig(**data), embedder=embedder)
