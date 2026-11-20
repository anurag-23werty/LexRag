"""Object storage interface (ARCHITECTURE.md §8.1). Postgres stores only object keys; bytes live here."""
from __future__ import annotations

from abc import ABC, abstractmethod

BUCKETS = ("corpus", "uploads", "figures")


class ObjectStore(ABC):
    @abstractmethod
    def put(self, bucket: str, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Store bytes and return the object key."""

    @abstractmethod
    def get(self, bucket: str, key: str) -> bytes: ...

    @abstractmethod
    def exists(self, bucket: str, key: str) -> bool: ...

    @abstractmethod
    def signed_url(self, bucket: str, key: str, expires_in: int = 300) -> str:
        """Short-lived URL the browser can fetch directly."""

    @abstractmethod
    def delete(self, bucket: str, keys: list[str]) -> None: ...

    @staticmethod
    def _check(bucket: str, key: str) -> None:
        if bucket not in BUCKETS:
            raise ValueError(f"Unknown bucket {bucket!r}; expected one of {BUCKETS}")
        if not key or key.startswith("/") or ".." in key.split("/"):
            raise ValueError(f"Invalid object key {key!r}")
