"""App persistence: sessions, messages, feedback, llm_calls, upload documents, stats (ARCHITECTURE.md §8)."""
from __future__ import annotations

import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy import text

from lexrag.db.session import get_engine

# Uploads are promised to last 24 hours. Every query that can return one uses this condition (documents aliased as d),
# so an expired file is out of reach even before it is deleted.
MAX_AGE_HOURS = 24
NOT_EXPIRED = f"(d.doc_type <> 'upload' OR d.created_at > now() - interval '{MAX_AGE_HOURS} hours')"


def ensure_session(session_id: str, user_id: str | None = None) -> bool:
    """Create the session if needed; a signed-out session joins the account that uses it.
    False if it belongs to someone else."""
    with get_engine().begin() as conn:
        if user_id is not None:
            conn.execute(text("INSERT INTO users (id) VALUES (:u) ON CONFLICT DO NOTHING"), {"u": user_id})
        owner = conn.execute(text("""
            INSERT INTO sessions (id, user_id) VALUES (:id, :u)
            ON CONFLICT (id) DO UPDATE SET user_id = coalesce(sessions.user_id, EXCLUDED.user_id)
            RETURNING user_id"""), {"id": session_id, "u": user_id}).scalar_one()
    return owner == user_id


def session_owner(session_id: str) -> str | None:
    with get_engine().connect() as conn:
        return conn.execute(text("SELECT user_id FROM sessions WHERE id = :id"), {"id": session_id}).scalar()


def user_sessions(user_id: str) -> list[str]:
    with get_engine().connect() as conn:
        return list(conn.execute(text("SELECT id FROM sessions WHERE user_id = :u"), {"u": user_id}).scalars())


def conversations(user_id: str, limit: int = 200) -> list[dict]:
    """Newest first, titled by their first question."""
    with get_engine().connect() as conn:
        rows = conn.execute(text("""
            SELECT s.id, (array_agg(left(m.content, 200) ORDER BY m.id) FILTER (WHERE m.role = 'user'))[1] AS title,
                   count(*) FILTER (WHERE m.role = 'user') AS questions, max(m.created_at) AS updated_at
            FROM sessions s JOIN messages m ON m.session_id = s.id
            WHERE s.user_id = :u GROUP BY s.id ORDER BY max(m.id) DESC LIMIT :n"""),
            {"u": user_id, "n": limit}).mappings().all()
    return [dict(r) for r in rows]


def messages(session_id: str) -> list[dict]:
    with get_engine().connect() as conn:
        rows = conn.execute(text("""
            SELECT id, role, content, answer, pipeline, trace_id, trace, latency_ms FROM messages
            WHERE session_id = :s ORDER BY id"""), {"s": session_id}).mappings().all()
    return [dict(r) for r in rows]


def delete_session(session_id: str) -> None:
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM sessions WHERE id = :s"), {"s": session_id})      # messages, feedback cascade


def delete_user(user_id: str) -> None:
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM users WHERE id = :u"), {"u": user_id})            # sessions cascade


def history(session_id: str, turns: int = 3) -> list[BaseMessage]:
    """Last `turns` question/answer pairs, oldest first (refusals included: they are context too)."""
    with get_engine().connect() as conn:
        rows = conn.execute(text("""
            SELECT role, content FROM messages WHERE session_id = :s ORDER BY id DESC LIMIT :n"""),
            {"s": session_id, "n": turns * 2}).all()
    return [HumanMessage(r.content) if r.role == "user" else AIMessage(r.content) for r in reversed(rows)]


def add_message(session_id: str, role: str, content: str, *, answer: dict | None = None, pipeline: str | None = None,
                trace_id: str | None = None, trace: dict | None = None, latency_ms: int | None = None) -> int:
    with get_engine().begin() as conn:
        return conn.execute(text("""
            INSERT INTO messages (session_id, role, content, answer, pipeline, trace_id, trace, latency_ms)
            VALUES (:s, :role, :content, CAST(:answer AS jsonb), :pipeline, :trace_id, CAST(:trace AS jsonb), :lat)
            RETURNING id"""),
            {"s": session_id, "role": role, "content": content, "pipeline": pipeline, "trace_id": trace_id,
             "answer": json.dumps(answer, default=str) if answer is not None else None,
             "trace": json.dumps(trace, default=str) if trace is not None else None, "lat": latency_ms}).scalar_one()


def add_feedback(message_id: int, rating: int, reason: str | None, user_id: str | None = None) -> bool:
    with get_engine().begin() as conn:
        ok = conn.execute(text("""SELECT 1 FROM messages m JOIN sessions s ON s.id = m.session_id
                                  WHERE m.id = :m AND m.role = 'assistant'
                                    AND (s.user_id IS NULL OR s.user_id = :u)"""), {"m": message_id, "u": user_id}).first()
        if not ok:
            return False
        conn.execute(text("INSERT INTO feedback (message_id, rating, reason) VALUES (:m, :r, :why)"),
                     {"m": message_id, "r": rating, "why": reason})
    return True


def log_llm_calls(trace_id: str, rows: list[dict]) -> None:
    """rows: {stage, model, input_tokens, output_tokens, latency_ms, ok}"""
    if not rows:
        return
    with get_engine().begin() as conn:
        conn.execute(text("""
            INSERT INTO llm_calls (trace_id, stage, model, input_tokens, output_tokens, latency_ms, ok)
            VALUES (:trace_id, :stage, :model, :input_tokens, :output_tokens, :latency_ms, :ok)"""),
            [{"trace_id": trace_id, **r} for r in rows])


def get_chunk(chunk_id: int) -> dict | None:
    with get_engine().connect() as conn:
        r = conn.execute(text(f"""
            SELECT c.id, c.document_id, c.content, c.refs, c.structure_path, c.act, c.page, c.context_prefix,
                   d.session_id, d.title, d.doc_type
            FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = :id
              AND {NOT_EXPIRED}"""), {"id": chunk_id}).mappings().first()
    return dict(r) if r else None


def get_document(doc_id: int) -> dict | None:
    with get_engine().connect() as conn:
        r = conn.execute(text(f"""
            SELECT id, session_id, doc_type, act, title, source_url, file_path, status, error, n_chunks, n_pages,
                   created_at FROM documents d WHERE id = :id AND {NOT_EXPIRED}"""), {"id": doc_id}).mappings().first()
    return dict(r) if r else None


def session_uploads(session_id: str) -> list[dict]:
    with get_engine().connect() as conn:
        rows = conn.execute(text(f"""
            SELECT id, title, status, error, n_chunks, n_pages, created_at FROM documents d
            WHERE session_id = :s AND doc_type = 'upload' AND {NOT_EXPIRED} ORDER BY id"""), {"s": session_id}).mappings().all()
    return [dict(r) for r in rows]


def stats() -> dict:
    with get_engine().connect() as conn:
        r = conn.execute(text("""
            SELECT (SELECT count(*) FROM sessions)                                   AS sessions,
                   (SELECT count(*) FROM messages WHERE role = 'user')               AS queries,
                   (SELECT count(*) FROM messages WHERE role = 'user'
                        AND created_at > now() - interval '24 hours')                AS queries_24h,
                   (SELECT count(*) FROM feedback)                                   AS feedback,
                   (SELECT avg((rating + 1) / 2.0) FROM feedback)                    AS thumbs_up_rate,
                   (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)
                        FROM messages WHERE role = 'assistant')                      AS p50_latency_ms,
                   (SELECT percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)
                        FROM messages WHERE role = 'assistant')                      AS p95_latency_ms,
                   (SELECT avg((answer->>'answerable')::boolean::int) FROM messages
                        WHERE role = 'assistant' AND answer IS NOT NULL)             AS answered_rate,
                   (SELECT count(*) FROM documents WHERE doc_type = 'upload')        AS uploads
        """)).mappings().one()
    return {k: (float(v) if v is not None and not isinstance(v, int) else v) for k, v in r.items()}
