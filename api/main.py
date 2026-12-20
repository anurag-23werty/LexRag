"""LexRAG API, plus the built frontend (web/out, a static Next.js export) when it exists.

  uv run uvicorn api.main:app --reload            # http://localhost:8000
  cd web && npm run dev                           # http://localhost:3000, proxies /api to :8000
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from api.routes import acts, chat, documents, evals, feedback, meta, uploads

FRONTEND = Path(__file__).resolve().parents[1] / "web" / "out"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("ENV", "local").lower() != "production":
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    if os.getenv("LEXRAG_INIT_DB", "1") == "1":
        from lexrag.db.session import init_db

        init_db()                                   # idempotent: schema + migrations
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="LexRAG", version="0.6.0", lifespan=lifespan,
                  description="Cited answers over Indian statutes. Educational tool, not legal advice.")
    for r in (chat.router, acts.router, uploads.router, documents.router, feedback.router, evals.router, meta.router):
        app.include_router(r, prefix="/api")
    if FRONTEND.is_dir():                           # absent in API-only runs and Python CI
        app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="web")
    return app


app = create_app()
