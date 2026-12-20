from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from api.auth import User
from lexrag.db import repo

router = APIRouter()


class FeedbackRequest(BaseModel):
    message_id: int
    rating: Literal[-1, 1]
    reason: str | None = Field(default=None, max_length=1000)


@router.post("/feedback", status_code=204)
def feedback(req: FeedbackRequest, user: User):
    if not repo.add_feedback(req.message_id, req.rating, req.reason, user):
        raise HTTPException(404, "no such assistant message")
    return Response(status_code=204)
