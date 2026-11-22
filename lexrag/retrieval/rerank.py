"""Cross-encoder reranking: score each (query, chunk) pair jointly, which is far more accurate than
comparing two independently computed embeddings, but too slow to run over the whole corpus — so it runs
on the top candidates only.

Backends
- flashrank      ONNX cross-encoders, no PyTorch, ~30–100MB; fits small deploy targets. Default.
- cross_encoder  sentence-transformers CrossEncoder (e.g. BAAI/bge-reranker-v2-m3). Needs `torch`;
                 install with `uv add sentence-transformers`. Better quality, heavy.
"""
from __future__ import annotations

import os
from functools import lru_cache

from lexrag.retrieval.types import RetrievedChunk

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


def rerank(query: str, chunks: list[RetrievedChunk], backend: str = "flashrank",
           model: str = "ms-marco-MiniLM-L-12-v2", top_n: int = 6) -> list[RetrievedChunk]:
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
