"""Postgres-backed cache for expensive LLM results: answers, judge verdicts, synthetic items, query transforms."""
from __future__ import annotations

import hashlib
import json

from sqlalchemy import text

from lexrag.db.session import get_engine


def make_key(*parts) -> str:
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def get(key: str):
    with get_engine().connect() as conn:
        row = conn.execute(text("SELECT value FROM llm_cache WHERE key = :k"), {"k": key}).first()
    return row[0] if row else None


def put(key: str, kind: str, value) -> None:
    with get_engine().begin() as conn:
        conn.execute(text("""INSERT INTO llm_cache (key, kind, value) VALUES (:k, :kind, CAST(:v AS jsonb))
                             ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value"""),
                     {"k": key, "kind": kind, "v": json.dumps(value, ensure_ascii=False, default=str)})
