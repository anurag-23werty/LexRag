"""Cross-encoder reranking: score each (query, chunk) pair jointly, which is far more accurate than
comparing two independently computed embeddings, but too slow to run over the whole corpus — so it runs
on the top candidates only.

Backends
- flashrank      ONNX cross-encoders, no PyTorch, ~30–100MB; fits small deploy targets. Default.
- cohere         hosted Cohere Rerank; used in production because a free-tier CPU needs ~36 s for 20 passages.
                 Falls back to flashrank when serving (no key, quota used up, outage). Never sees uploads.
- cross_encoder  sentence-transformers CrossEncoder (e.g. BAAI/bge-reranker-v2-m3). Needs `torch`;
                 install with `uv add sentence-transformers`. Better quality, heavy.
"""
from __future__ import annotations

import os
import time
from functools import lru_cache

import httpx

from lexrag.logger.custom_logger import GLOBAL_LOGGER as log
from lexrag.retrieval.types import RetrievedChunk

LOCAL_MODEL = "ms-marco-MiniLM-L-12-v2"
CACHE_DIR = ".cache/flashrank"
# Passages per ONNX run. 1 = canonical scores: the int8 model quantizes activations dynamically over the
# whole batch (padding included), so a passage's score depends on its batch-mates. It's also the memory win:
# one 30×512 batch peaks at ~400 MiB of activations, one passage at a few MiB.
BATCH_SIZE = int(os.getenv("LEXRAG_RERANK_BATCH", "1"))


@lru_cache(maxsize=4)
def _flashrank(model: str):
    import onnxruntime as ort
    from flashrank import Ranker
    from flashrank.Config import model_file_map

    ranker = Ranker(model_name=model, cache_dir=CACHE_DIR, max_length=512)
    # The default CPU arena keeps the peak activation memory allocated after every run; free it instead.
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    ranker.session = ort.InferenceSession(str(ranker.model_dir / model_file_map[model]), sess_options=opts,
                                          providers=["CPUExecutionProvider"])
    return ranker


@lru_cache(maxsize=2)
def _cross_encoder(model: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("cross_encoder backend needs: uv add sentence-transformers") from e
    return CrossEncoder(model, max_length=512)


def _cohere_scores(query: str, texts: list[str], model: str, patient: bool = False) -> dict[int, float]:
    """patient (evals): wait out the trial key's 10 requests/minute and cache scores, so re-runs cost no quota."""
    cache_key = None
    if patient:
        from lexrag.utils import llm_cache

        cache_key = llm_cache.make_key("rerank", "cohere", model, query, texts)
        if (hit := llm_cache.get(cache_key)) is not None:
            return {int(i): s for i, s in hit.items()}
    key = os.getenv("COHERE_API_KEY")
    if not key:
        raise RuntimeError("COHERE_API_KEY is not set")
    for _ in range(15 if patient else 1):
        r = httpx.post("https://api.cohere.com/v2/rerank", headers={"Authorization": f"Bearer {key}"},
                       json={"model": model, "query": query, "documents": texts}, timeout=30 if patient else 6)
        if r.status_code != 429 or not patient:
            break
        time.sleep(10)
    if r.status_code in (401, 403):
        raise RuntimeError(f"Cohere rejected the key (HTTP {r.status_code}): replace COHERE_API_KEY")
    r.raise_for_status()
    scores = {x["index"]: float(x["relevance_score"]) for x in r.json()["results"]}
    if cache_key:
        llm_cache.put(cache_key, "rerank", scores)
    return scores


def rerank_hosted(query: str, chunks: list[RetrievedChunk], model: str, top_n: int, local_candidates: int,
                  private: bool = False, strict: bool = False) -> tuple[list[RetrievedChunk], str]:
    """Cohere with the local model as fallback. Returns (chunks, backend used).
    private: user uploads stay on this server. strict (evals): an outage must fail, not change the reranker."""
    if not private:
        try:
            return rerank(query, chunks, "cohere", model, top_n, patient=strict), "cohere"
        except Exception as e:
            if strict:
                raise
            log.warning("cohere rerank failed; using the local reranker", error=f"{type(e).__name__}: {e}"[:200])
    return rerank(query, chunks[:local_candidates], "flashrank", LOCAL_MODEL, top_n), "flashrank"


def rerank(query: str, chunks: list[RetrievedChunk], backend: str = "flashrank",
           model: str = LOCAL_MODEL, top_n: int = 6, patient: bool = False) -> list[RetrievedChunk]:
    if not chunks:
        return []
    texts = [c.text_for_rerank for c in chunks]
    if backend == "flashrank":
        from flashrank import RerankRequest

        ranker, passages = _flashrank(model), [{"id": i, "text": t} for i, t in enumerate(texts)]
        scores = {}
        for k in range(0, len(passages), BATCH_SIZE):
            for r in ranker.rerank(RerankRequest(query=query, passages=passages[k:k + BATCH_SIZE])):
                scores[int(r["id"])] = float(r["score"])
    elif backend == "cohere":
        scores = _cohere_scores(query, texts, model, patient)
    elif backend == "cross_encoder":
        raw = _cross_encoder(model).predict([(query, t) for t in texts])
        scores = {i: float(s) for i, s in enumerate(raw)}
    else:
        raise ValueError(f"unknown rerank backend {backend!r}")

    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:top_n]
    out = []
    for rank, i in enumerate(order, 1):
        c = chunks[i]
        c.score = scores[i]
        c.ranks["rerank"], c.scores["rerank"] = rank, c.score
        out.append(c)
    return out
