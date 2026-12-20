"""Delete uploads older than N hours. The API does this by itself every hour; use this to run it by hand.

  uv run python scripts/cleanup_uploads.py [--max-age-hours 24] [--dry-run]
"""
from __future__ import annotations

import argparse

from dotenv import load_dotenv
from sqlalchemy import text

from lexrag.db.repo import MAX_AGE_HOURS
from lexrag.db.session import get_engine
from lexrag.ingestion.uploads import delete_expired
from lexrag.storage import get_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-age-hours", type=float, default=MAX_AGE_HOURS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    load_dotenv()
    if args.dry_run:
        with get_engine().connect() as conn:
            n = conn.execute(text("""SELECT count(*) FROM documents WHERE doc_type = 'upload'
                                     AND created_at < now() - make_interval(secs => :s)"""),
                             {"s": args.max_age_hours * 3600}).scalar_one()
        print(f"{n} expired upload(s)")
        return
    print(f"deleted {delete_expired(get_store(), args.max_age_hours)} upload(s)")


if __name__ == "__main__":
    main()
