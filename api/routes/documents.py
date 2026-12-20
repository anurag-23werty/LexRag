"""Citation popovers and "view source": a chunk's full text, and a redirect to the original document."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, RedirectResponse

from api.auth import User, check_access
from lexrag.db import repo
from lexrag.storage import get_store

router = APIRouter()


def _authorise(owner: str | None, session_id: str | None, user: str | None) -> None:
    """Statute rows are public; an upload is visible only to the session that uploaded it, and its account."""
    if owner is not None and owner != session_id:
        raise HTTPException(404, "not found")             # 404, not 403: don't reveal it exists
    if owner is not None:
        check_access(owner, user)


@router.get("/documents/{doc_id}/chunks/{chunk_id}")
def get_chunk(doc_id: int, chunk_id: int, user: User, session_id: str | None = None):
    c = repo.get_chunk(chunk_id)
    if not c or c["document_id"] != doc_id:
        raise HTTPException(404, "not found")
    _authorise(c.pop("session_id"), session_id, user)
    return c


@router.get("/chunks/{chunk_id}")
def get_chunk_by_id(chunk_id: int, user: User, session_id: str | None = None):
    c = repo.get_chunk(chunk_id)
    if not c:
        raise HTTPException(404, "not found")
    _authorise(c.pop("session_id"), session_id, user)
    return c


@router.get("/documents/{doc_id}/source")
def source(doc_id: int, user: User, session_id: str | None = None):
    d = repo.get_document(doc_id)
    if not d:
        raise HTTPException(404, "not found")
    _authorise(d["session_id"], session_id, user)
    if d["doc_type"] == "statute" and d["source_url"]:
        return RedirectResponse(d["source_url"], status_code=307)       # official government PDF
    store = get_store()
    bucket = "uploads" if d["doc_type"] == "upload" else "corpus"
    url = store.signed_url(bucket, d["file_path"], expires_in=300)
    if url.startswith("file://"):                                       # LocalStore (dev): serve the file
        return FileResponse(Path(url.removeprefix("file://")), filename=d["title"])
    return RedirectResponse(url, status_code=307)
