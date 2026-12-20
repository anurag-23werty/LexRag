"""User uploads (ARCHITECTURE.md §8.1, §14): validate → store in the `uploads` bucket → index in the background.

Uploads are scoped to a session (documents.session_id): retrieval with scope='uploads' filters to them, and
statute questions never see another user's files. Chunks are written into every index version the served
pipelines search, so any pipeline can answer from them. Files expire after 24 hours: from then
on no query returns them (repo.NOT_EXPIRED), and the API deletes them within the hour while it runs (api/main.py).
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import text

from lexrag.db.repo import MAX_AGE_HOURS, NOT_EXPIRED
from lexrag.db.session import get_engine
from lexrag.ingestion.chunkers import Chunk
from lexrag.logger.custom_logger import GLOBAL_LOGGER as log

ALLOWED = {".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown"}
MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 200
MAX_PER_SESSION = 5


class UploadError(ValueError):
    pass


def validate(filename: str, data: bytes, existing: int) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED:
        raise UploadError(f"unsupported file type {ext or '(none)'}; allowed: {', '.join(ALLOWED)}")
    if not data:
        raise UploadError("empty file")
    if len(data) > MAX_BYTES:
        raise UploadError(f"file too large ({len(data) / 1e6:.1f} MB > {MAX_BYTES // 2**20} MB)")
    if existing >= MAX_PER_SESSION:
        raise UploadError(f"at most {MAX_PER_SESSION} uploads per session")
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise UploadError("not a valid PDF")
    return ext


def accept(session_id: str, filename: str, data: bytes, store) -> int:
    """Validate, store and register an upload; returns the document id (status 'indexing')."""
    with get_engine().connect() as conn:
        existing = conn.execute(text(f"SELECT count(*) FROM documents d WHERE session_id = :s AND doc_type = 'upload' AND {NOT_EXPIRED}"),
                                {"s": session_id}).scalar_one()
    ext = validate(filename, data, existing)
    # hash includes the session: the same file uploaded by two users is two private documents
    digest = hashlib.sha256(session_id.encode() + b"\0" + data).hexdigest()
    key = f"sessions/{session_id}/{digest}{ext}"
    store.put("uploads", key, data, ALLOWED[ext])
    with get_engine().begin() as conn:
        return conn.execute(text("""
            INSERT INTO documents (session_id, doc_type, title, file_path, file_hash, status)
            VALUES (:s, 'upload', :title, :key, :hash, 'indexing')
            ON CONFLICT (file_hash) DO UPDATE SET status = CASE WHEN documents.status = 'failed'
                                                  THEN 'indexing' ELSE documents.status END, created_at = now()
            RETURNING id"""), {"s": session_id, "title": Path(filename).name[:200], "key": key, "hash": digest}
        ).scalar_one()


def delete_expired(store, max_age_hours: float = MAX_AGE_HOURS) -> int:
    """Delete files first, then rows (chunks cascade): a crash in between leaves rows to retry next time."""
    with get_engine().connect() as conn:
        rows = conn.execute(text("""
            SELECT id, file_path FROM documents
            WHERE doc_type = 'upload' AND created_at < now() - make_interval(secs => :s)"""),
            {"s": max_age_hours * 3600}).all()
    if not rows:
        return 0
    if keys := [r.file_path for r in rows if r.file_path]:
        store.delete("uploads", keys)
    with get_engine().begin() as conn:
        # the age check again: the same file may have been uploaded anew since the first query
        conn.execute(text("""DELETE FROM documents WHERE id = ANY(:ids)
                             AND created_at < now() - make_interval(secs => :s)"""),
                     {"ids": [r.id for r in rows], "s": max_age_hours * 3600})
    return len(rows)


def delete_sessions_uploads(store, session_ids: list[str]) -> None:
    """Delete every upload of these sessions: files first, then rows, as in delete_expired."""
    with get_engine().connect() as conn:
        rows = conn.execute(text("""SELECT id, file_path FROM documents
                                    WHERE doc_type = 'upload' AND session_id = ANY(:s)"""), {"s": session_ids}).all()
    if not rows:
        return
    if keys := [r.file_path for r in rows if r.file_path]:
        store.delete("uploads", keys)
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM documents WHERE id = ANY(:ids)"), {"ids": [r.id for r in rows]})


def extract_pages(data: bytes, ext: str) -> list[tuple[int, str]]:
    if ext != ".pdf":
        return [(1, data.decode("utf-8", errors="replace"))]
    from lexrag.ingestion.parsers import clean_page, read_pdf

    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(data)
        f.flush()
        pages = read_pdf(f.name)
    if len(pages) > MAX_PAGES:
        raise UploadError(f"too many pages ({len(pages)} > {MAX_PAGES})")
    return [(p.number, clean_page(p.text)) for p in pages]


def chunk_pages(doc_id: int, title: str, pages: list[tuple[int, str]], size: int = 1000,
                overlap: int = 200) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks, n = [], 0
    for page, body in pages:
        for i, piece in enumerate(splitter.split_text(body)):
            if len(piece.strip()) < 30:
                continue
            chunks.append(Chunk(content=piece, act="upload", refs=[f"upload/page-{page}"],
                                structure_path=f"{title} › page {page}", page=page, ordinal=n,
                                key=f"upload:{doc_id}:{page}:{i}", context_prefix=f"{title}, page {page}."))
            n += 1
    return chunks


def index(doc_id: int, store, index_versions: list[str], embedder=None) -> None:
    """Background task: parse → chunk → embed → write into each index version. Never raises."""
    from lexrag.ingestion.indexer import write_chunks

    try:
        with get_engine().connect() as conn:
            doc = conn.execute(text("SELECT title, file_path FROM documents WHERE id = :id"), {"id": doc_id}).one()
        data = store.get("uploads", doc.file_path)
        pages = extract_pages(data, Path(doc.file_path).suffix.lower())
        chunks = chunk_pages(doc_id, doc.title, pages)
        if not chunks:
            raise UploadError("no extractable text (scanned PDF? OCR is not supported yet)")
        if embedder is None:
            from lexrag.ingestion.embed import CachedEmbedder

            embedder = CachedEmbedder()
        vectors = dict(zip([c.key for c in chunks], embedder.embed([c.embed_text for c in chunks]), strict=True))
        for version in index_versions:
            write_chunks(doc_id, version, chunks, vectors)
        _set_status(doc_id, "ready", n_chunks=len(chunks), n_pages=len(pages))
        log.info("upload indexed", document_id=doc_id, chunks=len(chunks), versions=index_versions)
    except Exception as e:  # noqa: BLE001 — surface any failure to the user via documents.status
        log.error("upload indexing failed", document_id=doc_id, error=str(e))
        _set_status(doc_id, "failed", error=str(e)[:500])


def _set_status(doc_id: int, status: str, error: str | None = None, n_chunks: int | None = None,
                n_pages: int | None = None) -> None:
    with get_engine().begin() as conn:
        conn.execute(text("""UPDATE documents SET status = :st, error = :err, n_chunks = :nc, n_pages = :np
                             WHERE id = :id"""),
                     {"st": status, "err": error, "nc": n_chunks, "np": n_pages, "id": doc_id})
