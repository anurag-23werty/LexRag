"""API tests: SSE chat, persistence, feedback, rate limits, uploads (validation, indexing, privacy), eval routes.
Fake LLMs/retriever/embedder: no Groq or Cloudflare calls. Needs Postgres (skipped otherwise)."""
import json
import time
import uuid

import pytest
from test_query import S103, FakeLLM, FakeRetriever, good_answer


def _db_available() -> bool:
    try:
        from lexrag.db.session import ping

        return ping()
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _db_available(), reason="Postgres not running (docker compose up -d)")


@pytest.fixture
def client(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from api import deps, provider_status
    from api.main import create_app
    from lexrag.generation.service import RAGService
    from lexrag.storage.local_store import LocalStore

    monkeypatch.setenv("LEXRAG_QUERY_CACHE", "0")
    monkeypatch.setenv("LEXRAG_ANSWER_CACHE", "0")     # tests reuse questions; the cache test turns it back on
    monkeypatch.setattr("api.provider_status.check_key", lambda: None)
    provider_status.reset()
    deps._services.clear()
    deps.limiter.reset()

    def fake_service(pipeline):
        gen = FakeLLM({"LLMAnswer": [good_answer() for _ in range(20)]})
        return RAGService(FakeRetriever([S103]), llm=gen, query_llm=FakeLLM())

    monkeypatch.setattr("api.routes.chat.get_service", fake_service)
    store = LocalStore(tmp_path)
    monkeypatch.setattr("api.routes.uploads.get_store", lambda: store)
    monkeypatch.setattr("api.routes.uploads.index_upload", lambda *a, **k: None)   # indexing tested below
    with TestClient(create_app()) as c:
        c.store = store
        yield c


def sid() -> str:
    return "test_" + uuid.uuid4().hex[:12]


def events(resp) -> list[tuple[str, dict]]:
    out = []
    for frame in resp.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_health_and_config(client):
    assert client.get("/api/health").json()["db"] is True
    cfg = client.get("/api/config").json()
    assert cfg["default_pipeline"] in [p["name"] for p in cfg["pipelines"]]


@pytest.mark.parametrize(("error", "problem", "says"), [
    ("AuthenticationError: Error code: 401 - {'error': {'message': 'Invalid API Key'}}", "key", "fault on this site"),
    ("RateLimitError: Error code: 429 - too many requests", "busy", "few minutes"),
    ("ValueError: could not use the generated text", "error", "Something went wrong"),      # "geneRATEd" is not a rate limit
])
def test_failed_answers_show_in_health_until_one_works(client, monkeypatch, error, problem, says):
    import api.routes.chat as chat_route

    def broken(_):
        raise RuntimeError(error)

    working = chat_route.get_service
    assert client.get("/api/health").json()["answers"] == "unknown"
    monkeypatch.setattr("api.routes.chat.get_service", broken)
    [(kind, data)] = events(client.post("/api/chat", json={"session_id": sid(), "message": "hello there"}))
    assert kind == "error" and says in data["detail"] and "401" not in data["detail"]
    r = client.get("/api/health")
    assert r.status_code == 200                                          # Render must not restart over a bad key
    assert (r.json()["status"], r.json()["answers"], r.json()["problem"]) == ("degraded", "failing", problem)
    monkeypatch.setattr("api.routes.chat.get_service", working)
    client.post("/api/chat", json={"session_id": sid(), "message": "hello there"})
    assert (h := client.get("/api/health").json())["status"] == "ok" and h["answers"] == "ok" and h["problem"] is None


def test_health_reports_keyword_only_search(client, monkeypatch):
    import httpx

    from lexrag.ingestion import embed

    class Refused:
        def embed_documents(self, texts):
            r = httpx.Response(401, request=httpx.Request("POST", "https://api.cloudflare.com"))
            raise httpx.HTTPStatusError("401", request=r.request, response=r)

    monkeypatch.setattr(embed, "last_problem", None)
    assert client.get("/api/health").json()["search"] == "unknown"
    with pytest.raises(RuntimeError, match="rejected the login"):
        embed.CachedEmbedder(Refused()).embed_uncached(["x"])
    assert (h := client.get("/api/health").json())["search"] == "keyword-only" and h["status"] == "degraded"
    Refused.embed_documents = lambda self, texts: [[0.0]] * len(texts)
    embed.CachedEmbedder(Refused()).embed_uncached(["x"])
    assert client.get("/api/health").json()["search"] == "ok"


@pytest.mark.parametrize(("status", "answers"), [(401, "failing"), (200, "unknown"), (500, "unknown")])
def test_startup_key_check(monkeypatch, status, answers):
    import httpx

    from api import provider_status

    provider_status.reset()
    for key in ("GROQ_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):     # CI has no keys
        monkeypatch.setenv(key, "test")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setattr("httpx.get", lambda url, **k: httpx.Response(status))
    provider_status.check_key()
    assert provider_status.current()["answers"] == answers
    provider_status.reset()


def test_a_pasted_key_with_trailing_spaces_works_and_never_reaches_the_log(monkeypatch):
    """A key typed into a secret store with spaces after it once broke every answer and leaked into the log."""
    import httpx
    import structlog

    from api import provider_status

    provider_status.reset()
    for key in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        monkeypatch.setenv(key, "test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret123  \n")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    sent = {}
    monkeypatch.setattr("httpx.get", lambda url, headers, **k: sent.update(headers) or httpx.Response(200))
    provider_status.check_key()
    assert sent["Authorization"] == "Bearer gsk_secret123"

    def bad_header(url, headers, **k):
        raise httpx.LocalProtocolError(f"Illegal header value {headers['Authorization']!r}")
    monkeypatch.setattr("httpx.get", bad_header)
    with structlog.testing.capture_logs() as logs:
        provider_status.check_key()
    assert logs and "gsk_secret123" not in repr(logs)
    provider_status.reset()


def test_repeated_first_question_is_served_from_cache(client, monkeypatch):
    monkeypatch.setenv("LEXRAG_ANSWER_CACHE", "1")
    q = f"punishment for murder? {uuid.uuid4().hex[:8]}"          # unique: the cache lives in Postgres
    first = events(client.post("/api/chat", json={"session_id": sid(), "message": q}))
    assert any(e == "stage" for e, _ in first) and not first[-1][1]["trace"].get("cached")

    monkeypatch.setattr("api.routes.chat.get_service", lambda p: pytest.fail("cache hit must not run the pipeline"))
    second = events(client.post("/api/chat", json={"session_id": sid(), "message": "  " + q.upper() + " "}))
    assert [e for e, _ in second] == ["answer"]
    ans = second[0][1]
    assert ans["trace"]["cached"] and ans["answer"] == first[-1][1]["answer"] and ans["message_id"]


def test_chat_streams_stages_then_answer_and_persists(client):
    s = sid()
    r = client.post("/api/chat", json={"session_id": s, "message": "punishment for murder?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = events(r)
    assert [e for e, _ in ev][-1] == "answer"
    assert {d["node"] for e, d in ev if e == "stage"} >= {"plan", "retrieve", "generate"}
    ans = ev[-1][1]
    assert ans["answer"]["grounded"] and ans["sources"][0]["label"] == "Section 103, BNS"
    assert ans["answer"]["citations"][0]["marker"] == 1

    from lexrag.db import repo

    hist = repo.history(s)
    assert [m.type for m in hist] == ["human", "ai"]
    assert client.post("/api/feedback", json={"message_id": ans["message_id"], "rating": 1}).status_code == 204
    assert client.post("/api/feedback", json={"message_id": 10**9, "rating": 1}).status_code == 404


def test_chat_validates_session_and_pipeline(client):
    assert client.post("/api/chat", json={"session_id": "x", "message": "hi"}).status_code == 422
    assert client.post("/api/chat", json={"session_id": sid(), "message": "hi", "pipeline": "nope"}).status_code == 422


def test_rate_limit_per_session(client, monkeypatch):
    from api.deps import get_settings

    monkeypatch.setattr(get_settings(), "session_limit", (2, 600))
    s = sid()
    codes = [client.post("/api/chat", json={"session_id": s, "message": "q"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_upload_validation(client):
    s = sid()
    bad = client.post("/api/upload", data={"session_id": s}, files={"files": ("x.exe", b"MZ...", "application/octet-stream")})
    assert bad.status_code == 422
    fake_pdf = client.post("/api/upload", data={"session_id": s}, files={"files": ("x.pdf", b"not a pdf", "application/pdf")})
    assert fake_pdf.status_code == 422
    ok = client.post("/api/upload", data={"session_id": s}, files={"files": ("notes.txt", b"Some notes " * 20, "text/plain")})
    assert ok.status_code == 202 and ok.json()["accepted"][0]["document_id"]
    docs = client.get("/api/uploads", params={"session_id": s}).json()["documents"]
    assert docs[0]["title"] == "notes.txt" and docs[0]["status"] == "indexing"


def test_upload_indexing_and_privacy(client):
    from lexrag.ingestion import uploads

    class FakeEmbedder:
        def embed(self, texts):
            return [[0.001 * (i + 1)] * 1024 for i in range(len(texts))]

    s, other = sid(), sid()
    text = ("Clause 4. The tenant shall pay rent on the fifth day of each month. " * 30).encode()
    doc_id = uploads.accept(s, "lease.txt", text, client.store)
    uploads.index(doc_id, client.store, ["test_upload@v0"], embedder=FakeEmbedder())

    from sqlalchemy import text as sql

    from lexrag.db import repo
    from lexrag.db.session import get_engine

    doc = repo.get_document(doc_id)
    assert doc["status"] == "ready" and doc["n_chunks"] >= 2
    with get_engine().connect() as conn:
        chunk_id = conn.execute(sql("SELECT id FROM chunks WHERE document_id = :d LIMIT 1"), {"d": doc_id}).scalar_one()
    assert client.get(f"/api/chunks/{chunk_id}", params={"session_id": s}).status_code == 200
    assert client.get(f"/api/chunks/{chunk_id}", params={"session_id": other}).status_code == 404   # private
    assert client.get(f"/api/chunks/{chunk_id}").status_code == 404

    # search: only the owner's "uploads" scope may find it; the law scope and other sessions must not
    from lexrag.retrieval.dense import dense_search
    from lexrag.retrieval.sparse import sparse_search
    from lexrag.retrieval.types import Filters

    def found(filters):
        return (len(sparse_search("tenant rent", "test_upload@v0", 5, filters)),
                len(dense_search([0.001] * 1024, "test_upload@v0", 5, filters)))
    assert min(found(Filters(session_id=s))) > 0
    for filters in (None, Filters(), Filters(session_id=other)):
        assert found(filters) == (0, 0), f"private upload leaked with {filters}"
    with get_engine().begin() as conn:
        conn.execute(sql("DELETE FROM documents WHERE id = :d"), {"d": doc_id})


def test_uploads_expire_after_24_hours(client, monkeypatch):
    from sqlalchemy import text as sql

    from api.main import delete_expired_uploads
    from lexrag.db import repo
    from lexrag.db.session import get_engine
    from lexrag.ingestion import uploads
    from lexrag.retrieval.sparse import sparse_search
    from lexrag.retrieval.types import Filters

    class FakeEmbedder:
        def embed(self, texts):
            return [[0.001] * 1024 for _ in texts]

    s = sid()
    ids = [uploads.accept(s, f"{n}.txt", f"{n}: the tenant shall pay rent on the fifth day. ".encode() * 5, client.store)
           for n in ("old", "new")]
    for i in ids:
        uploads.index(i, client.store, ["test_upload@v0"], embedder=FakeEmbedder())
    old_file = repo.get_document(ids[0])["file_path"]
    with get_engine().begin() as conn:
        conn.execute(sql("UPDATE documents SET created_at = now() - interval '25 hours' WHERE id = :i"), {"i": ids[0]})

    # out of reach at once, even if nothing has deleted it yet
    assert [d["title"] for d in client.get("/api/uploads", params={"session_id": s}).json()["documents"]] == ["new.txt"]
    assert {c.content[:3] for c in sparse_search("tenant rent", "test_upload@v0", 5, Filters(session_id=s))} == {"new"}
    assert client.get(f"/api/documents/{ids[0]}/source", params={"session_id": s}).status_code == 404

    monkeypatch.setattr("lexrag.storage.get_store", lambda: client.store)
    delete_expired_uploads()
    with get_engine().connect() as conn:
        assert conn.execute(sql("SELECT id FROM documents WHERE id = ANY(:ids)"), {"ids": ids}).scalars().all() == [ids[1]]
        assert not conn.execute(sql("SELECT 1 FROM chunks WHERE document_id = :i"), {"i": ids[0]}).first()
        new_file = conn.execute(sql("SELECT file_path FROM documents WHERE id = :i"), {"i": ids[1]}).scalar_one()
    assert not client.store.exists("uploads", old_file) and client.store.exists("uploads", new_file)
    with get_engine().begin() as conn:
        conn.execute(sql("DELETE FROM documents WHERE id = ANY(:ids)"), {"ids": ids})


def test_eval_routes(client):
    assert "runs" in client.get("/api/eval/runs").json()
    lad = client.get("/api/eval/ladder", params={"mode": "retrieval"}).json()
    assert lad["mode"] == "retrieval" and isinstance(lad["rows"], list)
    assert client.get("/api/eval/runs/999999999").status_code == 404


def test_acts_reader_serves_whole_provisions_and_never_uploads(client, monkeypatch):
    from sqlalchemy import text as sql

    from api.routes import acts
    from lexrag.db import repo
    from lexrag.db.session import get_engine

    version, owner = f"test_acts_{uuid.uuid4().hex[:8]}@v0", sid()
    repo.ensure_session(owner)
    repeated = "and this sentence is long enough to be an overlap"
    rows = [("statute", 1, "bns/section-1", f"Section 1. Short title (part 1 of 2)\n(1) First clause {repeated}"),
            ("statute", 2, "bns/section-1", f"Section 1. Short title (part 2 of 2)\n{repeated} of two parts."),
            ("statute", 3, "bns/section-2", "Section 2. Definitions\nIn this Sanhita—"),
            ("upload", 4, "bns/section-3", "Section 3. Private\nsecret")]
    insert_doc = sql("INSERT INTO documents (doc_type, title, source_url, session_id) "
                     "VALUES (:t, 'Test Act', 'https://example.org/a.pdf', :s) RETURNING id")
    insert_chunk = sql("INSERT INTO chunks (document_id, index_version, content, act, page, content_hash, refs, ordinal, "
                       "is_parent) VALUES (:d, :v, :c, 'bns', 7, :h, ARRAY[:r], :o, true)")
    with get_engine().begin() as conn:
        docs = {k: conn.execute(insert_doc, {"t": k, "s": s}).scalar_one() for k, s in (("statute", None), ("upload", owner))}
        for kind, n, ref, content in rows:
            conn.execute(insert_chunk, {"d": docs[kind], "v": version, "c": content, "h": f"h{n}", "r": ref, "o": n})
    try:
        monkeypatch.setattr(acts, "_corpus", acts._load(version))
        monkeypatch.setattr(acts, "_read_at", time.monotonic())        # just read: a missing section is a plain 404
        assert client.get("/api/acts").json()["acts"][0]["provisions"] == 2
        assert [i["label"] for i in client.get("/api/acts/bns").json()["items"]] == ["Section 1", "Section 2"]
        p = client.get("/api/acts/bns/section-1").json()
        assert p["title"] == "Short title" and p["body"] == f"(1) First clause {repeated} of two parts."
        assert p["prev"] is None and p["next"]["slug"] == "section-2"
        assert client.get("/api/acts/bns/section-3").status_code == 404             # someone's upload
        assert client.get("/api/acts/ipc").status_code == 404
    finally:
        with get_engine().begin() as conn:
            conn.execute(sql("DELETE FROM documents WHERE id = ANY(:ids)"), {"ids": list(docs.values())})


def test_chapter_headings_are_readable():
    from api.routes.acts import _group

    assert _group("The Constitution of India › Part V (THE UNION) › Chapter I (THE EXECUTIVE) › Article 52",
                  "constitution") == "Part V: The Union, Chapter I: The executive"
    assert _group("BNS › Chapter XIV (Of False Evidence And Offences Against Public) › Section 227", "bns") \
        == "Chapter XIV: Of false evidence and offences against public justice"
