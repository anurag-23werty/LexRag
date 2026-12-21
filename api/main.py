"""LexRAG API, plus the built frontend (web/out, a static Next.js export) when it exists.

  uv run uvicorn api.main:app --reload            # http://localhost:8000
  cd web && npm run dev                           # http://localhost:3000, proxies /api to :8000
"""
from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from api import provider_status
from api.routes import account, acts, chat, documents, evals, feedback, meta, uploads
from lexrag.logger.custom_logger import GLOBAL_LOGGER as log

FRONTEND = Path(__file__).resolve().parents[1] / "web" / "out"


def delete_expired_uploads() -> None:
    from lexrag.ingestion.uploads import delete_expired
    from lexrag.storage import get_store

    try:
        if n := delete_expired(get_store()):
            log.info("expired uploads deleted", count=n)
    except Exception as e:  # noqa: BLE001 — keep serving; expired uploads are already hidden, and the next hour retries
        log.error("upload cleanup failed", error=str(e)[:300])


async def _cleanup_hourly() -> None:
    """Runs at startup and every hour. A free server that slept catches up when it wakes."""
    while True:
        await asyncio.to_thread(delete_expired_uploads)
        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("ENV", "local").lower() != "production":
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    if os.getenv("LEXRAG_INIT_DB", "1") == "1":
        from lexrag.db.session import init_db

        init_db()                                   # idempotent: schema + migrations
    cleanup = asyncio.create_task(_cleanup_hourly())
    key_check = asyncio.create_task(asyncio.to_thread(provider_status.check_key))
    yield
    key_check.cancel()
    cleanup.cancel()
    with suppress(asyncio.CancelledError):
        await cleanup


def create_app() -> FastAPI:
    app = FastAPI(title="LexRAG", version="0.6.0", lifespan=lifespan,
                  description="Cited answers over Indian statutes. Educational tool, not legal advice.")
    for r in (chat.router, acts.router, uploads.router, documents.router, feedback.router, evals.router, meta.router,
              account.router):
        app.include_router(r, prefix="/api")
    if FRONTEND.is_dir():                           # absent in API-only runs and Python CI
        app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="web")
    return app


app = create_app()
