"""Shared API dependencies: settings, cached RAG services, rate limiting, session-id validation."""
from __future__ import annotations

import os
import re
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache

from fastapi import HTTPException, Request

SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class Settings:
    def __init__(self):
        self.pipelines = [p.strip() for p in os.getenv("LEXRAG_PIPELINES", "baseline,production,full").split(",")
                          if p.strip()]
        self.default_pipeline = os.getenv("LEXRAG_DEFAULT_PIPELINE", "production")
        if self.default_pipeline not in self.pipelines:
            self.pipelines.append(self.default_pipeline)
        # ARCHITECTURE.md §12: 30 messages per 10 minutes per session; a looser cap per client IP
        self.session_limit = (int(os.getenv("RATE_SESSION_MAX", "30")), int(os.getenv("RATE_WINDOW_S", "600")))
        self.ip_limit = (int(os.getenv("RATE_IP_MAX", "60")), int(os.getenv("RATE_WINDOW_S", "600")))
        self.history_turns = 3


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


_services: dict[str, object] = {}
_services_lock = threading.Lock()


def get_service(pipeline: str):
    """One RAGService per pipeline, built lazily (loads the reranker, compiles the graph)."""
    with _services_lock:
        if pipeline not in _services:
            from lexrag.generation.service import RAGService

            _services[pipeline] = RAGService(pipeline, serving=True)
        return _services[pipeline]


def upload_index_versions() -> list[str]:
    """Uploads are written into every index version a served pipeline searches."""
    from lexrag.retrieval.pipeline import PipelineConfig, load_config_dict

    return sorted({PipelineConfig(**load_config_dict(p)).chunking.index_version for p in get_settings().pipelines})


class RateLimiter:
    """Sliding-window limiter, in memory (one instance on Render's free tier; use Redis if scaled out)."""

    def __init__(self):
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str, limit: int, window_s: int) -> None:
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > window_s:
                q.popleft()
            if len(q) >= limit:
                retry = int(window_s - (now - q[0])) + 1
                raise HTTPException(429, f"rate limit: {limit} messages per {window_s // 60} min",
                                    headers={"Retry-After": str(retry)})
            q.append(now)

    def reset(self) -> None:
        with self.lock:
            self.hits.clear()


limiter = RateLimiter()


def check_session_id(session_id: str) -> str:
    if not SESSION_RE.match(session_id or ""):
        raise HTTPException(422, "session_id must be 8-64 characters of [A-Za-z0-9_-]")
    return session_id


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")       # Render terminates TLS at a proxy
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")
