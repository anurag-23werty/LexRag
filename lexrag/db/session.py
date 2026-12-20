"""Database engine/session helpers. Works with local Docker Postgres and Neon (via DATABASE_URL)."""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
DEFAULT_URL = "postgresql+psycopg://lexrag:lexrag@localhost:5432/lexrag"


def database_url() -> str:
    load_dotenv()
    url = os.getenv("DATABASE_URL", DEFAULT_URL)
    # Neon/Heroku style URLs use postgres:// or postgresql://; SQLAlchemy needs the psycopg driver.
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return create_engine(database_url(), pool_pre_ping=True, pool_size=5, max_overflow=5)


@contextmanager
def get_session() -> Iterator[Session]:
    session = sessionmaker(bind=get_engine(), expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


MIGRATIONS_DIR = Path(__file__).with_name("migrations")


def init_db() -> None:
    """Apply schema.sql, then every migrations/*.sql in name order. All files are idempotent."""
    files = [SCHEMA_PATH, *sorted(MIGRATIONS_DIR.glob("*.sql"))]
    with get_engine().begin() as conn:
        raw = conn.connection.driver_connection  # psycopg: no params → '%' in SQL is not a placeholder
        raw.execute("SELECT pg_advisory_xact_lock(727269)")   # two servers starting at once take turns, not deadlock
        for f in files:
            raw.execute(f.read_text(encoding="utf-8"))


def ping() -> bool:
    with get_engine().connect() as conn:
        return conn.execute(text("SELECT 1")).scalar() == 1


if __name__ == "__main__":
    init_db()
    print("schema applied, ping =", ping())
