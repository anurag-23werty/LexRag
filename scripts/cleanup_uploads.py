"""Delete uploads older than N hours: storage objects first, then document rows (chunks cascade).

  uv run python scripts/cleanup_uploads.py --max-age-hours 24 [--dry-run]

Run hourly by .github/workflows/cleanup.yml (ARCHITECTURE.md §8.1).
"""
from __future__ import annotations

import argparse

from dotenv import load_dotenv
from sqlalchemy import text

from lexrag.db.session import get_engine
from lexrag.storage import get_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-age-hours", type=float, default=24)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    load_dotenv()

    with get_engine().connect() as conn:
        rows = conn.execute(text("""
            SELECT id, file_path FROM documents
            WHERE doc_type = 'upload' AND created_at < now() - make_interval(secs => :s)"""),
            {"s": args.max_age_hours * 3600}).all()
    print(f"{len(rows)} expired upload(s)")
    if not rows or args.dry_run:
        return
    keys = [r.file_path for r in rows if r.file_path]
    if keys:
        get_store().delete("uploads", keys)      # objects first: a crash here leaves rows to retry next hour
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM documents WHERE id = ANY(:ids)"), {"ids": [r.id for r in rows]})
    print(f"deleted {len(rows)} document(s) and {len(keys)} object(s)")


if __name__ == "__main__":
    main()
