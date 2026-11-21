"""Write documents and chunks to Postgres (ARCHITECTURE.md §4.6). Idempotent upserts keyed by
(index_version, content_hash); several chunking strategies coexist via `index_version`."""
from __future__ import annotations

import hashlib
from pathlib import Path

from sqlalchemy import text

from lexrag.db.session import get_engine
from lexrag.ingestion.chunkers import Chunk
from lexrag.ingestion.embed import _to_pg


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def upsert_document(*, path: str | Path, doc_type: str, act: str | None, title: str, source_url: str | None,
                    file_path: str, session_id: str | None = None) -> int:
    with get_engine().begin() as conn:
        return conn.execute(
            text("""
                INSERT INTO documents (session_id, doc_type, act, title, source_url, file_path, file_hash)
                VALUES (:session_id, :doc_type, :act, :title, :source_url, :file_path, :file_hash)
                ON CONFLICT (file_hash) DO UPDATE SET title = EXCLUDED.title, source_url = EXCLUDED.source_url,
                                                      file_path = EXCLUDED.file_path
                RETURNING id"""),
            {"session_id": session_id, "doc_type": doc_type, "act": act, "title": title,
             "source_url": source_url, "file_path": file_path, "file_hash": file_sha256(path)},
        ).scalar_one()


_INSERT = text("""
    INSERT INTO chunks (document_id, index_version, chunk_type, parent_id, content, context_prefix,
                        structure_path, act, article_no, section_no, page, content_hash, refs, ordinal,
                        is_parent, embedding)
    VALUES (:document_id, :index_version, :chunk_type, :parent_id, :content, :context_prefix,
            :structure_path, :act, :article_no, :section_no, :page, :content_hash, :refs, :ordinal,
            :is_parent, CAST(:embedding AS vector))
    ON CONFLICT (index_version, content_hash) DO UPDATE SET
        context_prefix = EXCLUDED.context_prefix,
        parent_id      = EXCLUDED.parent_id,
        embedding      = COALESCE(EXCLUDED.embedding, chunks.embedding)
""")


def _row(c: Chunk, document_id: int, index_version: str, parent_id: int | None, vec) -> dict:
    return {
        "document_id": document_id, "index_version": index_version, "chunk_type": c.chunk_type,
        "parent_id": parent_id, "content": c.content, "context_prefix": c.context_prefix,
        "structure_path": c.structure_path, "act": c.act, "article_no": c.article_no,
        "section_no": c.section_no, "page": c.page, "content_hash": c.content_hash, "refs": c.refs,
        "ordinal": c.ordinal, "is_parent": c.is_parent, "embedding": _to_pg(vec) if vec is not None else None,
    }


def write_chunks(document_id: int, index_version: str, chunks: list[Chunk],
                 vectors: dict[str, list[float]] | None = None, rebuild: bool = False) -> int:
    """Insert chunks (parents first so children can reference them). `vectors` maps chunk.key → embedding."""
    vectors = vectors or {}
    with get_engine().begin() as conn:
        if rebuild:
            conn.execute(text("DELETE FROM chunks WHERE document_id = :d AND index_version = :v"),
                         {"d": document_id, "v": index_version})
        parents = [c for c in chunks if c.is_parent]
        if parents:
            conn.execute(_INSERT, [_row(c, document_id, index_version, None, vectors.get(c.key)) for c in parents])
        ids = dict(conn.execute(
            text("SELECT content_hash, id FROM chunks WHERE document_id = :d AND index_version = :v"),
            {"d": document_id, "v": index_version},
        ).all())
        key_to_id = {c.key: ids[c.content_hash] for c in parents}
        rest = [c for c in chunks if not c.is_parent]
        if rest:
            conn.execute(_INSERT, [
                _row(c, document_id, index_version, key_to_id.get(c.parent_key) if c.parent_key else None,
                     vectors.get(c.key))
                for c in rest
            ])
    return len(chunks)
