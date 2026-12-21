"""POST /chat: Server-Sent Events.

    event: stage   {"node": "plan", "route": "law", "acts": ["bns"], ...}   one per graph node as it finishes
    event: answer  {"message_id", "answer": GroundedAnswer, "sources": [...], "trace", "timings", "pipeline"}
    event: error   {"detail"}
    event: memory  {"saved": [fact], "forgotten": n}   after the answer, when long-term memory changed

Repeated first-turn questions over the law corpus are answered from a cache (no retrieval, no LLM call): demo
visitors mostly ask the same sample questions. Only clean results are cached, keyed by pipeline + app version,
so every deploy starts fresh. LEXRAG_ANSWER_CACHE=0 turns it off.

Answers are structured (JSON schema + citation verification), so the stream carries pipeline progress rather
than raw tokens: a half-generated answer could still lose citations at verification time.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api import provider_status
from api.auth import User, open_session
from api.deps import check_session_id, client_ip, get_service, get_settings, limiter
from lexrag import memory
from lexrag.db import repo
from lexrag.generation.citation_check import label_for_ref
from lexrag.logger.custom_logger import GLOBAL_LOGGER as log
from lexrag.query.engine import load_query_llm
from lexrag.query.llm_call import CallStats, error_kind
from lexrag.retrieval.types import Filters
from lexrag.utils import llm_cache

router = APIRouter()


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=2000)
    pipeline: str | None = None
    scope: Literal["law", "uploads"] = "law"


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def stage_payload(node: str, update: dict) -> dict | None:
    """Compact, UI-friendly summary of what a graph node just did (None = nothing worth showing)."""
    if node == "contextualize":
        return {"node": node, "standalone": update.get("standalone")}
    if node == "plan":
        t = update.get("trace", {})
        return {"node": node, "route": t.get("route"), "acts": t.get("acts"),
                "queries": len(t.get("queries") or []), "sub_questions": t.get("sub_questions") or []}
    if node == "retrieve":
        ranked = update.get("ranked") or []
        return {"node": node, "attempt": update.get("attempts"),
                "top": [label_for_ref(c.refs[0] if c.refs else None) for c in ranked[:5]]}
    if node == "grade":
        g = (update.get("trace") or {}).get("grades", [{}])[-1]
        rel = g.get("relevant")
        return {"node": node, "relevant": None if rel is None else len(rel), "of": len(g.get("of") or [])}
    if node == "rewrite":
        return {"node": node, "query": ((update.get("trace") or {}).get("rewrites") or [None])[-1]}
    if node in ("generate", "refuse", "chitchat"):
        return {"node": node}
    return None


def source_payload(chunks) -> list[dict]:
    return [{"n": i, "chunk_id": c.id, "label": label_for_ref(c.refs[0] if c.refs else None),
             "ref": c.refs[0] if c.refs else None, "act": c.act, "content": c.content[:6000]}
            for i, c in enumerate(chunks, 1)]


def llm_rows(result, service) -> list[dict]:
    g, q = result.generation, result.query_stats
    gen_model = getattr(service.llm, "model_name", None) if service._llm is not None else None
    rows = []
    if g.llm_calls:
        rows.append({"stage": "generate", "model": g.model or gen_model, "input_tokens": g.input_tokens,
                     "output_tokens": g.output_tokens, "latency_ms": int(g.seconds * 1000), "ok": not g.errors})
    if q.calls:
        rows.append({"stage": "query", "model": getattr(service.engine._llm, "model_name", None),
                     "input_tokens": q.input_tokens, "output_tokens": q.output_tokens,
                     "latency_ms": int(q.seconds * 1000), "ok": not q.errors})
    return rows


def answer_cache_key(pipeline: str, message: str) -> str | None:
    if os.getenv("LEXRAG_ANSWER_CACHE", "1") == "0":
        return None
    q = re.sub(r"\s+", " ", message).strip().lower().rstrip("?.! ")
    version = os.getenv("RENDER_GIT_COMMIT", os.getenv("GIT_SHA", "dev"))
    return llm_cache.make_key("serve_answer", pipeline, version, q)


def cacheable(result) -> bool:
    """Grounded answers and clean refusals only: never errors, fallbacks or unverified answers."""
    a = result.answer
    return not result.trace.get("degraded") and not result.generation.errors and (a.grounded or not a.answerable)


@router.post("/chat")
def chat(req: ChatRequest, request: Request, user: User):
    settings = get_settings()
    session_id = check_session_id(req.session_id)
    pipeline = req.pipeline or settings.default_pipeline
    if pipeline not in settings.pipelines:
        raise HTTPException(422, f"pipeline must be one of {settings.pipelines}")
    limiter.check(f"u:{user}" if user else f"s:{session_id}", *settings.session_limit)
    limiter.check(f"ip:{client_ip(request)}", *settings.ip_limit)

    open_session(session_id, user)
    chat_history = repo.history(session_id, settings.history_turns)
    filters = Filters(session_id=session_id) if req.scope == "uploads" else None
    trace_id = uuid.uuid4().hex

    facts = _recall(user, req.message, pipeline)

    # first turn on the law corpus only: follow-ups depend on the conversation, uploads are private per session
    cache_key = answer_cache_key(pipeline, req.message) if req.scope == "law" and not chat_history and not facts else None

    def events():
        t0 = time.perf_counter()
        repo.add_message(session_id, "user", req.message, pipeline=pipeline, trace_id=trace_id)
        try:
            if cache_key and (hit := _cache_get(cache_key)) is not None:
                latency = int((time.perf_counter() - t0) * 1000)
                trace = {**hit["trace"], "cached": True}
                message_id = repo.add_message(session_id, "assistant", hit["answer"]["answer"], answer=hit["answer"],
                                              pipeline=pipeline, trace_id=trace_id, trace=trace, latency_ms=latency)
                yield sse("answer", {"message_id": message_id, "answer": hit["answer"], "sources": hit["sources"],
                                     "trace": trace, "pipeline": pipeline, "latency_ms": latency,
                                     "timings": {"cache": round(latency / 1000, 3)}})
                return
            service = get_service(pipeline)
            result = None
            for kind, payload in service.stream(req.message, chat_history or None, filters,
                                                 **({"facts": facts} if facts else {})):
                if kind == "stage":
                    if (data := stage_payload(*payload)) is not None:
                        yield sse("stage", data)
                else:
                    result = payload
            provider_status.answered()
            latency = int((time.perf_counter() - t0) * 1000)
            answer = result.answer.model_dump()
            if result.trace.get("memory") or result.trace.pop("personal", False):
                # the reworded queries may repeat a saved detail, which must be gone once its owner deletes it
                result.trace = {k: v for k, v in result.trace.items() if k not in ("queries", "sub_questions", "rewrites")}
            message_id = repo.add_message(session_id, "assistant", result.answer.answer, answer=answer,
                                          pipeline=pipeline, trace_id=trace_id, trace=result.trace,
                                          latency_ms=latency)
            repo.log_llm_calls(trace_id, llm_rows(result, service))
            sources = source_payload(result.chunks)
            if cache_key and cacheable(result):
                _cache_put(cache_key, {"answer": answer, "sources": sources, "trace": result.trace})
            yield sse("answer", {"message_id": message_id, "answer": answer, "sources": sources,
                                 "trace": result.trace, "pipeline": pipeline, "latency_ms": latency,
                                 "timings": {k: round(v, 3) for k, v in result.timings.items()}})
        except Exception as e:  # noqa: BLE001 — report to the client instead of a broken stream
            yield sse("error", {"detail": provider_status.failed(e, trace_id=trace_id), "trace_id": trace_id})

    def with_memory():
        failed = False
        for event in events():
            failed = event.startswith("event: error")
            yield event
        if user and not failed:                                   # after the answer, so nobody waits for it
            changes = _learn(user, session_id, req.message, chat_history, pipeline, trace_id)
            if changes["saved"] or changes["forgotten"]:
                yield sse("memory", changes)

    return StreamingResponse(with_memory(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@lru_cache(maxsize=1)
def memory_llm():
    return load_query_llm(max_retries=1)                          # missing one update beats holding the request open


def _recall(user: str | None, message: str, pipeline: str) -> list[str]:
    try:
        if user is None or not memory.is_personal(message) or not memory.is_on(user):
            return []
        return memory.recall(user, message, get_service(pipeline).retriever.embedder)
    except Exception as e:  # noqa: BLE001 — a memory problem must never fail a question
        log.error("memory recall failed", error=type(e).__name__)
        return []


def _learn(user: str, session_id: str, message: str, history: list, pipeline: str, trace_id: str) -> dict:
    """Never raises. Logs say what kind of problem it was, not what the person wrote."""
    stats = CallStats()
    done = {"saved": [], "forgotten": 0}
    try:
        if memory.is_personal(message) and memory.is_on(user):
            llm = memory_llm()
            earlier = [m.content for m in history if m.type == "human"]
            done = memory.learn(user, session_id, message, earlier, llm, get_service(pipeline).retriever.embedder,
                                stats)
            if stats.errors:
                log.warning("memory update failed", trace_id=trace_id, problem=error_kind(stats.errors[-1]))
            if stats.calls:
                repo.log_llm_calls(trace_id, [{
                    "stage": "memory", "model": getattr(llm, "model_name", None),
                    "input_tokens": stats.input_tokens, "output_tokens": stats.output_tokens,
                    "latency_ms": int(stats.seconds * 1000), "ok": not stats.errors}])
    except Exception as e:  # noqa: BLE001
        log.error("memory update failed", trace_id=trace_id, error=type(e).__name__)
    return done


def _cache_get(key: str) -> dict | None:
    try:
        return llm_cache.get(key)
    except Exception as e:  # noqa: BLE001 — a cache problem must never fail a question
        log.warning("answer cache read failed", error=str(e)[:200])
        return None


def _cache_put(key: str, value: dict) -> None:
    try:
        llm_cache.put(key, "serve_answer", value)
    except Exception as e:  # noqa: BLE001
        log.warning("answer cache write failed", error=str(e)[:200])
