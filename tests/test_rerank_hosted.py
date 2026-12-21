"""Hosted reranking: ordering, local fallback, and uploads never leaving the server. No network."""
import httpx
import pytest

from lexrag.retrieval import pipeline as pl
from lexrag.retrieval import rerank as rr
from lexrag.retrieval.types import Filters, RetrievedChunk


def chunks(n=25):
    return [RetrievedChunk(id=i, content=f"passage {i}", refs=[], structure_path=None, act=None, page=None)
            for i in range(n)]


@pytest.fixture
def cohere(monkeypatch):
    """Fake Cohere API that likes the last passage best; records calls. Local reranker records its input size."""
    state = {"status": 200, "calls": 0, "local": []}

    def post(url, headers, json, timeout):
        state["calls"] += 1
        req = httpx.Request("POST", url)
        n = len(json["documents"])
        return httpx.Response(state["status"], request=req,
                              json={"results": [{"index": i, "relevance_score": i / n} for i in range(n)]})

    real = rr.rerank

    def rerank(query, cs, backend="flashrank", model="", top_n=6, patient=False):
        if backend == "flashrank":
            state["local"].append(len(cs))
            return cs[:top_n]
        return real(query, cs, backend, model, top_n)
    monkeypatch.setattr(rr.httpx, "post", post)
    monkeypatch.setattr(rr, "rerank", rerank)
    monkeypatch.setenv("COHERE_API_KEY", "c-test")
    return state


def test_orders_by_cohere_score(cohere):
    out, backend = rr.rerank_hosted("q", chunks(), "m", 3, 20)
    assert backend == "cohere" and [c.id for c in out] == [24, 23, 22] and cohere["local"] == []


@pytest.mark.parametrize("status", [401, 429, 500])
def test_outage_falls_back_to_local_with_fewer_candidates(cohere, status):
    cohere["status"] = status
    out, backend = rr.rerank_hosted("q", chunks(), "m", 3, 20)
    assert backend == "flashrank" and len(out) == 3 and cohere == {**cohere, "calls": 1, "local": [20]}


def test_missing_key_falls_back(cohere, monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY")
    assert rr.rerank_hosted("q", chunks(), "m", 3, 20)[1] == "flashrank" and cohere["calls"] == 0


def test_evals_fail_instead_of_falling_back(cohere):
    cohere["status"] = 500
    with pytest.raises(httpx.HTTPStatusError):
        rr.rerank_hosted("q", chunks(), "m", 3, 20, strict=True)
    assert cohere["local"] == []


def test_uploads_are_never_sent_to_cohere(cohere, monkeypatch):
    p = pl.load_pipeline("side_cohere_fast")
    monkeypatch.setattr(p, "_embedder", type("E", (), {"embed_queries": lambda self, ts, retries=5: [[0.0]] * len(ts)})())
    monkeypatch.setattr(p, "_candidates", lambda q, f, v: chunks())
    monkeypatch.setattr(pl, "expand_parents", lambda c: c)
    p.retrieve("q", Filters(session_id="session-1"))
    assert cohere["calls"] == 0 and p.rerank_backend == "flashrank"
    p.retrieve("q")
    assert cohere["calls"] == 1 and p.rerank_backend == "cohere"
