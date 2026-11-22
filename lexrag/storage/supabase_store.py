"""Supabase Storage backend. Uses the service_role key; never expose it to the browser."""
from __future__ import annotations

import os

from supabase import Client, create_client

from lexrag.storage.base import ObjectStore


class SupabaseStore(ObjectStore):
    def __init__(self, url: str | None = None, key: str | None = None):
        url = url or os.getenv("SUPABASE_URL")
        key = key or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        if not url or not key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set")
        self.client: Client = create_client(url, key)

    def put(self, bucket: str, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self._check(bucket, key)
        self.client.storage.from_(bucket).upload(
            key, data, file_options={"content-type": content_type, "upsert": "true"}
        )
        return key

    def get(self, bucket: str, key: str) -> bytes:
        self._check(bucket, key)
        return self.client.storage.from_(bucket).download(key)

    def exists(self, bucket: str, key: str) -> bool:
        self._check(bucket, key)
        folder, _, name = key.rpartition("/")
        items = self.client.storage.from_(bucket).list(folder or None, {"search": name})
        return any(item.get("name") == name for item in items)

    def signed_url(self, bucket: str, key: str, expires_in: int = 300) -> str:
        self._check(bucket, key)
        res = self.client.storage.from_(bucket).create_signed_url(key, expires_in)
        url = res.get("signedURL") or res.get("signedUrl")
        if not url:
            raise RuntimeError(f"Could not sign {bucket}/{key}")
        return url

    def delete(self, bucket: str, keys: list[str]) -> None:
        for key in keys:
            self._check(bucket, key)
        if keys:
            self.client.storage.from_(bucket).remove(keys)

    def ensure_buckets(self) -> None:
        """Create the private buckets if missing (one-time setup)."""
        from lexrag.storage.base import BUCKETS

        existing = {b.name for b in self.client.storage.list_buckets()}
        for name in BUCKETS:
            if name not in existing:
                self.client.storage.create_bucket(name, options={"public": False})


if __name__ == "__main__":       # one-time setup: uv run python -m lexrag.storage.supabase_store
    from dotenv import load_dotenv

    load_dotenv()
    SupabaseStore().ensure_buckets()
    print("buckets ready")
