"""Embeddings from Cloudflare Workers AI (free tier: 10,000 neurons a day, about 9 million tokens of this model).

The model embeds a question and a passage differently, so the caller says which one it has. Zero data retention:
https://developers.cloudflare.com/workers-ai/models/qwen3-embedding-0.6b/
"""
from __future__ import annotations

import httpx
from langchain_core.embeddings import Embeddings

MAX_BATCH = 32      # the API rejects more texts than this in one request


class CloudflareEmbeddings(Embeddings):
    def __init__(self, account_id: str, api_token: str, model: str, instruction: str, dimensions: int = 1024,
                 timeout_s: float = 30):
        self.model, self.instruction, self.dimensions = model, instruction, dimensions
        self._http = httpx.Client(timeout=timeout_s, headers={"Authorization": f"Bearer {api_token}"})
        self._url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"

    def _run(self, texts: list[str], body: dict) -> list[list[float]]:
        r = self._http.post(self._url, json=body)
        if r.is_error:
            # own message: httpx's includes the URL, and with it the account id
            raise httpx.HTTPStatusError(f"Cloudflare HTTP {r.status_code}: {r.text[:200]}", request=r.request, response=r)
        vectors = r.json()["result"]["data"]
        if len(vectors) != len(texts) or any(len(v) != self.dimensions for v in vectors):
            raise ValueError(f"Cloudflare returned {len(vectors)} vectors for {len(texts)} texts, or the wrong size")
        return vectors

    def _batched(self, texts: list[str], body) -> list[list[float]]:
        return [v for i in range(0, len(texts), MAX_BATCH)
                for v in self._run(texts[i:i + MAX_BATCH], body(texts[i:i + MAX_BATCH]))]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._batched(texts, lambda t: {"documents": t})

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._batched(texts, lambda t: {"queries": t, "instruction": self.instruction})

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]
