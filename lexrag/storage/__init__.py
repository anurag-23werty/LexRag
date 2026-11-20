"""Pick the object store from STORAGE_BACKEND (local | supabase)."""
from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

from lexrag.storage.base import BUCKETS, ObjectStore

__all__ = ["BUCKETS", "ObjectStore", "get_store"]


@lru_cache(maxsize=1)
def get_store() -> ObjectStore:
    load_dotenv()
    backend = os.getenv("STORAGE_BACKEND", "local").lower()
    if backend == "supabase":
        from lexrag.storage.supabase_store import SupabaseStore

        return SupabaseStore()
    if backend == "local":
        from lexrag.storage.local_store import LocalStore

        return LocalStore(os.getenv("LOCAL_STORAGE_DIR", ".storage"))
    raise ValueError(f"Unknown STORAGE_BACKEND {backend!r}")
