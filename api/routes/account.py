"""Saved conversations, and deleting them. Everything here belongs to the signed-in account."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response

from api.auth import NOT_YOURS, SignedIn, User, check_access, open_session
from lexrag.db import repo
from lexrag.ingestion.uploads import delete_sessions_uploads
from lexrag.storage import get_store

router = APIRouter()


@router.get("/conversations")
def conversations(user: SignedIn):
    return {"conversations": repo.conversations(user)}


@router.get("/conversations/{session_id}")
def conversation(session_id: str, user: SignedIn):
    if repo.session_owner(session_id) != user:
        raise HTTPException(404, NOT_YOURS)
    return {"id": session_id, "messages": repo.messages(session_id)}


@router.put("/conversations/{session_id}", status_code=204)
def keep(session_id: str, user: SignedIn):
    """Save the conversation that was open when the visitor signed in."""
    open_session(session_id, user)
    return Response(status_code=204)


@router.delete("/conversations/{session_id}", status_code=204)
def delete(session_id: str, user: User):
    """Also used by signed-out visitors starting over: knowing the random id is what makes it theirs."""
    check_access(session_id, user)
    delete_sessions_uploads(get_store(), [session_id])
    repo.delete_session(session_id)
    return Response(status_code=204)


@router.delete("/me", status_code=204)
def delete_me(user: SignedIn):
    delete_sessions_uploads(get_store(), repo.user_sessions(user))
    repo.delete_user(user)
    return Response(status_code=204)
