"""Folder-on-disk store for local development and tests."""
from __future__ import annotations

from pathlib import Path

from lexrag.storage.base import ObjectStore


class LocalStore(ObjectStore):
    def __init__(self, root: str | Path = ".storage"):
        self.root = Path(root).resolve()

    def _path(self, bucket: str, key: str) -> Path:
        self._check(bucket, key)
        return self.root / bucket / key

    def put(self, bucket: str, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        path = self._path(bucket, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def get(self, bucket: str, key: str) -> bytes:
        return self._path(bucket, key).read_bytes()

    def exists(self, bucket: str, key: str) -> bool:
        return self._path(bucket, key).is_file()

    def signed_url(self, bucket: str, key: str, expires_in: int = 300) -> str:
        # Local dev has no signing; the API serves this path directly.
        return self._path(bucket, key).as_uri()

    def delete(self, bucket: str, keys: list[str]) -> None:
        for key in keys:
            self._path(bucket, key).unlink(missing_ok=True)
