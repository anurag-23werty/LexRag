"""Batched, cached embeddings (ARCHITECTURE.md §4.5). Cache key = sha256(model + text)."""
from __future__ import annotations

import hashlib
import time

from sqlalchemy import text

from lexrag.db.session import get_engine
from lexrag.logger.custom_logger import GLOBAL_LOGGER as log


# How the last real request to the embedding service went: None = none sent yet, "" = fine, else the problem.
# Cached texts send no request, so they can't make a broken service look healthy. Read by /api/health.
last_problem: str | None = None


def _key(model: str, s: str) -> str:
    return hashlib.sha256(f"{model}\x1f{s}".encode()).hexdigest()


def _to_pg(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vec) + "]"


def _from_pg(s: str) -> list[float]:
    return [float(x) for x in s.strip("[]").split(",")]


class CachedEmbedder:
    def __init__(self, embeddings=None, model: str | None = None, batch_size: int = 64):
        if embeddings is None:
            from lexrag.utils.model_loader import ModelLoader

            loader = ModelLoader()
            embeddings = loader.load_embeddings()
            model = model or loader.config["embedding_model"]["model_name"]
        self.embeddings = embeddings
        self.model = model or "unknown"
        self.batch_size = batch_size

    def _lookup(self, keys: list[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        with get_engine().connect() as conn:
            for i in range(0, len(keys), 1000):
                rows = conn.execute(
                    text("SELECT key, embedding::text FROM embedding_cache WHERE key = ANY(:k)"),
                    {"k": keys[i:i + 1000]},
                )
                found.update({k: _from_pg(v) for k, v in rows})
        return found

    def _store(self, items: dict[str, list[float]]) -> None:
        with get_engine().begin() as conn:
            conn.execute(
                text("INSERT INTO embedding_cache (key, model, embedding) VALUES (:key, :model, CAST(:emb AS vector)) "
                     "ON CONFLICT (key) DO NOTHING"),
                [{"key": k, "model": self.model, "emb": _to_pg(v)} for k, v in items.items()],
            )

    def _embed_batch(self, texts: list[str], retries: int = 5) -> list[list[float]]:
        global last_problem
        try:
            vectors = self._request(texts, retries)
        except Exception as e:
            last_problem = str(e)
            raise
        last_problem = ""
        return vectors

    def _request(self, texts: list[str], retries: int) -> list[list[float]]:
        for attempt in range(retries):
            try:
                return self.embeddings.embed_documents(texts)
            except Exception as e:  # provider rate limits / transient errors (permanent ones re-raised)
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status in (400, 401, 402, 403, 404):    # bad key / unpaid / bad request: retrying can't help
                    hint = {401: ": Mistral rejected the key, replace MISTRAL_API_KEY",
                            403: ": Mistral rejected the key, replace MISTRAL_API_KEY",
                            402: ": the Mistral account needs a paid plan"}.get(status, "")
                    raise RuntimeError(f"embedding failed (HTTP {status}, not retried){hint}") from e
                wait = 2 ** attempt * 3
                log.warning("embed retry", attempt=attempt + 1, wait_s=wait, error=str(e)[:200])
                time.sleep(wait)
        raise RuntimeError("embedding failed after retries")

    def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [_key(self.model, t) for t in texts]
        cache = self._lookup(list(set(keys)))
        missing = list(dict.fromkeys(k for k in keys if k not in cache))
        by_key = dict(zip(keys, texts, strict=True))
        log.info("embed", total=len(texts), cached=len(texts) - len(missing), to_embed=len(missing))
        for i in range(0, len(missing), self.batch_size):
            batch = missing[i:i + self.batch_size]
            vectors = self._embed_batch([by_key[k] for k in batch])
            fresh = dict(zip(batch, vectors, strict=True))
            self._store(fresh)
            cache.update(fresh)
            if (i // self.batch_size) % 10 == 0:
                log.info("embed progress", done=min(i + self.batch_size, len(missing)), of=len(missing))
        return [cache[k] for k in keys]

    def embed_uncached(self, texts: list[str]) -> list[list[float]]:
        """For personal text: the cache has no owner, so nothing in it could be deleted with an account."""
        return self._embed_batch(texts, retries=1)

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query])[0]
