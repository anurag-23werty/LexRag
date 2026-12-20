"""Accounts: token checks with a locally made key, and one account never reaching another's data."""
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from test_api import client, events, pytestmark, sid  # noqa: F401

PROJECT = "demo-lexrag"
KEY, OTHER_KEY = (rsa.generate_private_key(public_exponent=65537, key_size=2048) for _ in range(2))


def token(uid="alice", key=KEY, alg="RS256", **change):
    now = int(time.time())
    claims = {"sub": uid, "aud": PROJECT, "iss": f"https://securetoken.google.com/{PROJECT}", "iat": now - 5,
              "auth_time": now - 5, "exp": now + 3600} | change
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm=alg, headers={"kid": "k1"})


def bearer(uid):
    return {"Authorization": f"Bearer {token(uid)}"}


@pytest.fixture
def api(client, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    from sqlalchemy import text

    from lexrag.db.session import get_engine

    monkeypatch.setenv("FIREBASE_PROJECT_ID", PROJECT)
    monkeypatch.setenv("FIREBASE_API_KEY", "public-key")
    keys = SimpleNamespace(get_signing_key_from_jwt=lambda t: SimpleNamespace(key=KEY.public_key()))
    monkeypatch.setattr("api.auth._keys", lambda: keys)
    for route in ("account", "documents"):
        monkeypatch.setattr(f"api.routes.{route}.get_store", lambda: client.store)
    yield client
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM documents WHERE session_id IN (SELECT id FROM sessions WHERE user_id IN ('alice', 'bob'))"))
        conn.execute(text("DELETE FROM users WHERE id IN ('alice', 'bob')"))


def ask(api, session, headers=None):
    return api.post("/api/chat", json={"session_id": session, "message": "punishment for murder?"}, headers=headers)


@pytest.mark.parametrize("bad", [
    lambda: token(key=OTHER_KEY),                                        # not signed by Google
    lambda: token(exp=int(time.time()) - 60),
    lambda: token(aud="someone-elses-project"),
    lambda: token(iss="https://securetoken.google.com/someone-elses-project"),
    lambda: token(sub=""),
    lambda: token(sub=None),
    lambda: token(auth_time=int(time.time()) + 600),
    lambda: token(key="x" * 32, alg="HS256"),
    lambda: token(key=None, alg="none"),
    lambda: "nonsense",
])
def test_bad_tokens_are_refused_not_treated_as_signed_out(api, bad):
    h = {"Authorization": f"Bearer {bad()}"}
    assert api.get("/api/conversations", headers=h).status_code == 401
    assert ask(api, sid(), h).status_code == 401


def test_sign_in_is_off_without_firebase_settings(api, monkeypatch):
    assert api.get("/api/config").json()["auth"]["authDomain"] == f"{PROJECT}.firebaseapp.com"
    monkeypatch.delenv("FIREBASE_API_KEY")
    assert api.get("/api/config").json()["auth"] is None
    assert api.get("/api/conversations", headers=bearer("alice")).status_code == 401
    assert ask(api, sid()).status_code == 200                            # signed-out use is unaffected


def test_conversations_are_saved_and_private(api):
    from lexrag.ingestion import uploads

    s = sid()
    message_id = events(ask(api, s, bearer("alice")))[-1][1]["message_id"]
    doc = uploads.accept(s, "lease.txt", b"The tenant shall pay rent on the fifth day.", api.store)
    [c] = api.get("/api/conversations", headers=bearer("alice")).json()["conversations"]
    assert (c["id"], c["title"], c["questions"]) == (s, "punishment for murder?", 1)
    saved = api.get(f"/api/conversations/{s}", headers=bearer("alice")).json()["messages"]
    assert [m["role"] for m in saved] == ["user", "assistant"] and saved[1]["answer"]["citations"]

    rate = {"message_id": message_id, "rating": 1}
    assert api.get("/api/conversations", headers=bearer("bob")).json()["conversations"] == []
    assert api.get("/api/conversations").status_code == 401
    for h in (bearer("bob"), {}):                                        # even knowing the session id
        assert ask(api, s, h).status_code == 404
        assert api.get("/api/uploads", params={"session_id": s}, headers=h).status_code == 404
        assert api.post("/api/upload", data={"session_id": s}, files={"files": ("a.txt", b"hello")}, headers=h).status_code == 404
        assert api.get(f"/api/documents/{doc}/source", params={"session_id": s}, headers=h).status_code == 404
        assert api.delete(f"/api/conversations/{s}", headers=h).status_code == 404
        assert api.post("/api/feedback", json=rate, headers=h).status_code == 404
    for call in (api.get, api.put):
        assert call(f"/api/conversations/{s}", headers=bearer("bob")).status_code == 404
    assert api.get(f"/api/documents/{doc}/source", params={"session_id": s}, headers=bearer("alice")).status_code == 200
    assert api.post("/api/feedback", json=rate, headers=bearer("alice")).status_code == 204


def test_signed_out_conversation_joins_the_account_once(api):
    s = sid()
    ask(api, s)
    assert api.get(f"/api/conversations/{s}", headers=bearer("alice")).status_code == 404   # not hers yet
    assert api.put(f"/api/conversations/{s}", headers=bearer("alice")).status_code == 204
    assert api.get("/api/conversations", headers=bearer("alice")).json()["conversations"][0]["id"] == s
    assert api.put(f"/api/conversations/{s}", headers=bearer("bob")).status_code == 404


def test_delete_one_conversation_and_everything(api):
    from sqlalchemy import text

    from lexrag.db import repo
    from lexrag.db.session import get_engine
    from lexrag.ingestion import uploads

    mine, second, bobs, anon = sid(), sid(), sid(), sid()
    for s, h in ((mine, bearer("alice")), (second, bearer("alice")), (bobs, bearer("bob")), (anon, {})):
        assert ask(api, s, h).status_code == 200
    files = {s: repo.get_document(uploads.accept(s, "a.txt", b"some text to keep", api.store))["file_path"]
             for s in (mine, second, bobs, anon)}

    def left(s):
        with get_engine().connect() as conn:
            rows = conn.execute(text("""SELECT (SELECT count(*) FROM sessions WHERE id = :s),
                (SELECT count(*) FROM messages WHERE session_id = :s),
                (SELECT count(*) FROM documents WHERE session_id = :s)"""), {"s": s}).one()
        return sum(rows) + api.store.exists("uploads", files[s])

    assert api.delete(f"/api/conversations/{second}", headers=bearer("alice")).status_code == 204
    assert left(second) == 0 and left(mine) == 5
    assert api.delete("/api/me").status_code == 401
    assert api.delete("/api/me", headers=bearer("alice")).status_code == 204
    assert left(mine) == 0 and left(bobs) == 5 and left(anon) == 5
    assert api.get("/api/conversations", headers=bearer("alice")).json()["conversations"] == []
    assert api.delete(f"/api/conversations/{anon}").status_code == 204                      # "Start over", signed out
    assert left(anon) == 0
