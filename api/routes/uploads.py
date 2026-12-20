"""POST /upload (multipart) → indexed in the background; GET /uploads?session_id= → status per document."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from api.auth import User, check_access, open_session
from api.deps import upload_index_versions
from lexrag.db import repo
from lexrag.ingestion import uploads
from lexrag.ingestion.uploads import index as index_upload
from lexrag.storage import get_store

router = APIRouter()


@router.post("/upload", status_code=202)
async def upload(background: BackgroundTasks, user: User, session_id: Annotated[str, Form()],
                 files: Annotated[list[UploadFile], File()]):
    open_session(session_id, user)
    store, accepted, rejected = get_store(), [], []
    for f in files:
        data = await f.read(uploads.MAX_BYTES + 1)
        try:
            doc_id = uploads.accept(session_id, f.filename or "upload", data, store)
        except uploads.UploadError as e:
            rejected.append({"filename": f.filename, "error": str(e)})
            continue
        accepted.append({"document_id": doc_id, "filename": f.filename})
        background.add_task(index_upload, doc_id, store, upload_index_versions())
    if not accepted and rejected:
        raise HTTPException(422, {"rejected": rejected})
    return {"accepted": accepted, "rejected": rejected}


@router.get("/uploads")
def list_uploads(session_id: str, user: User):
    check_access(session_id, user)
    return {"documents": repo.session_uploads(session_id)}
