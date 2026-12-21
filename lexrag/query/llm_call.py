"""Cached LLM calls for query-time transforms (planner, multi-query, HyDE, CRAG grade/rewrite).

Transforms are deterministic enough (temperature 0) to cache by (prompt, model, inputs): repeated questions,
eval re-runs and ablation steps that share a transform cost no extra requests. Set LEXRAG_QUERY_CACHE=0 to
disable (e.g. when the DB is unavailable).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel

from lexrag.logger.custom_logger import GLOBAL_LOGGER as log
from lexrag.prompts.prompt_library import PROMPT_REGISTRY

_OTHER = {"json_schema": "function_calling", "function_calling": "json_schema"}

# Provider/network failures, as opposed to a bad generation. These must never be read as an answer or a refusal.
# 402 = out of credit; "'code': 5xx" = OpenRouter reporting a host failure inside an HTTP 200 body.
INFRA_ERRORS = ("RateLimitError", "429", "APIConnectionError", "APITimeoutError", "InternalServerError",
                "Error code: 401", "Error code: 402", "Error code: 403", "'code': 402", "'code': 408", "'code': 50")


def is_infra_error(e: BaseException | str) -> bool:
    msg = e if isinstance(e, str) else f"{type(e).__name__}: {e}"
    return any(marker in msg for marker in INFRA_ERRORS)


def error_kind(e: BaseException | str) -> str:
    """Why a provider call failed: key | credit | busy | down | error (anything else)."""
    msg = e if isinstance(e, str) else f"{type(e).__name__}: {e}"
    for kind, markers in (
            ("key", ("Error code: 401", "Error code: 403", "HTTP 401", "HTTP 403", "AuthenticationError",
                     "PermissionDeniedError", "Missing API keys")),
            ("credit", ("Error code: 402", "'code': 402", "HTTP 402")),
            ("busy", ("RateLimitError", "Error code: 429", "'code': 429", "HTTP 429")),
            ("down", ("APIConnectionError", "APITimeoutError", "InternalServerError", "Error code: 5", "'code': 408",
                      "'code': 50"))):
        if any(m in msg for m in markers):
            return kind
    return "error"


@dataclass
class CallStats:
    calls: int = 0              # requests actually sent
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)
    private: bool = False       # the input holds someone's saved details: keep it out of the shared cache

    def add_usage(self, raw) -> None:
        usage = getattr(raw, "usage_metadata", None) or {}
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)


def _cache_on(stats: CallStats) -> bool:
    return not stats.private and os.getenv("LEXRAG_QUERY_CACHE", "1") != "0"


def _key(prompt: str, llm, variables: dict) -> str:
    from lexrag.utils.llm_cache import make_key

    return make_key("query", prompt, PROMPT_REGISTRY[prompt].pretty_repr(), getattr(llm, "model_name", "?"),
                    variables)


def structured(llm, prompt: str, schema: type[BaseModel], variables: dict, stats: CallStats | None = None,
               method: str = "json_schema") -> BaseModel | None:
    """Prompt → schema instance (None on failure; callers fall back to the untransformed query)."""
    stats = stats if stats is not None else CallStats()
    key = _key(prompt, llm, variables) if _cache_on(stats) else None
    if key:
        from lexrag.utils import llm_cache

        if (hit := llm_cache.get(key)) is not None:
            stats.cache_hits += 1
            return schema(**hit)
    for m in (method, _OTHER[method]):
        chain = PROMPT_REGISTRY[prompt] | llm.with_structured_output(schema, method=m, include_raw=True)
        t = time.perf_counter()
        try:
            result = chain.invoke(variables)
        except Exception as e:  # noqa: BLE001 — provider validation errors; try the other decoding path
            result = {"parsed": None, "parsing_error": f"{type(e).__name__}: {e}"}
        stats.calls += 1
        stats.seconds += time.perf_counter() - t
        stats.add_usage(result.get("raw"))
        if (parsed := result.get("parsed")) is not None:
            if key:
                from lexrag.utils import llm_cache

                llm_cache.put(key, f"query.{prompt}", parsed.model_dump())
            return parsed
        stats.errors.append(f"{prompt}: {str(result.get('parsing_error'))[:200]}")
        log.warning("query transform failed", prompt=prompt, method=m)
    return None


def text(llm, prompt: str, variables: dict, stats: CallStats | None = None) -> str | None:
    stats = stats if stats is not None else CallStats()
    key = _key(prompt, llm, variables) if _cache_on(stats) else None
    if key:
        from lexrag.utils import llm_cache

        if (hit := llm_cache.get(key)) is not None:
            stats.cache_hits += 1
            return hit["text"]
    t = time.perf_counter()
    try:
        raw = (PROMPT_REGISTRY[prompt] | llm).invoke(variables)
    except Exception as e:  # noqa: BLE001
        stats.errors.append(f"{prompt}: {e}"[:200])
        return None
    finally:
        stats.calls += 1
        stats.seconds += time.perf_counter() - t
    stats.add_usage(raw)
    out = StrOutputParser().invoke(raw).strip().strip('"')
    if key and out:
        from lexrag.utils import llm_cache

        llm_cache.put(key, f"query.{prompt}", {"text": out})
    return out or None
