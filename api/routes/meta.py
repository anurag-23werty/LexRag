from __future__ import annotations

import os

from fastapi import APIRouter

from api import provider_status
from api.auth import firebase_config
from api.deps import get_settings
from lexrag.db import repo

router = APIRouter()


@router.get("/health")
def health():
    from lexrag.db.session import ping

    try:
        db = ping()
    except Exception:  # noqa: BLE001
        db = False
    model, search = provider_status.current(), provider_status.search()
    ok = db and model["answers"] != "failing" and search != "keyword-only"
    return {"status": "ok" if ok else "degraded", "db": db, **model, "search": search,
            "version": os.getenv("RENDER_GIT_COMMIT", os.getenv("GIT_SHA", "dev"))[:7]}


@router.get("/stats")
def stats():
    return repo.stats()


@router.get("/config")
def config():
    from lexrag.retrieval.pipeline import load_config_dict

    s = get_settings()
    return {"auth": firebase_config(), "default_pipeline": s.default_pipeline,
            "pipelines": [{"name": p, "description": load_config_dict(p).get("description", "")} for p in s.pipelines],
            "rate_limit": {"messages": s.session_limit[0], "window_s": s.session_limit[1]}}
