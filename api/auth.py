"""Sign-in with Firebase. The browser signs in with Google and sends Firebase's ID token as `Authorization: Bearer`;
this module checks the token's signature against Google's public keys, so the server needs no Firebase secret.

Signing in is optional: no header means a signed-out visitor, whose conversation is protected only by its random
session id. A conversation that belongs to an account opens only with that account's token.
Rules for checking a token: https://firebase.google.com/docs/auth/admin/verify-id-tokens
"""
from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request

from api.deps import check_session_id
from lexrag.db import repo

KEYS_URL = "https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com"
NOT_YOURS = "This conversation was deleted, or it belongs to an account you are not signed in to."


def firebase_config() -> dict | None:
    """What the website needs to start Firebase; None turns sign-in off. These values are public by design."""
    project, key = os.getenv("FIREBASE_PROJECT_ID", "").strip(), os.getenv("FIREBASE_API_KEY", "").strip()
    if not (project and key):
        return None
    return {"projectId": project, "apiKey": key, "authDomain": f"{project}.firebaseapp.com"}


@lru_cache(maxsize=1)
def _keys() -> jwt.PyJWKClient:
    return jwt.PyJWKClient(KEYS_URL, lifespan=3600, timeout=10)


def verify_token(token: str, project: str) -> str:
    """The Firebase user id, or an exception from `jwt`."""
    key = _keys().get_signing_key_from_jwt(token).key
    claims = jwt.decode(token, key, algorithms=["RS256"], audience=project, leeway=10,
                        issuer=f"https://securetoken.google.com/{project}",
                        options={"require": ["exp", "iat", "aud", "iss", "sub"]})
    if not claims["sub"] or claims.get("auth_time", 0) > time.time() + 10:
        raise jwt.InvalidTokenError("bad sub or auth_time")
    return claims["sub"]


def current_user(request: Request) -> str | None:
    header = request.headers.get("authorization")
    if not header:
        return None
    scheme, _, token = header.partition(" ")
    config = firebase_config()
    if scheme.lower() != "bearer" or not config:
        raise HTTPException(401, "Sign in again to continue.")
    try:
        return verify_token(token.strip(), config["projectId"])
    except jwt.PyJWKClientConnectionError as e:
        raise HTTPException(503, "Sign-in could not be checked just now. Try again in a minute.") from e
    except jwt.PyJWTError as e:                                  # a bad token is an error, never "signed out"
        raise HTTPException(401, "Sign in again to continue.") from e


def signed_in(user: Annotated[str | None, Depends(current_user)]) -> str:
    if user is None:
        raise HTTPException(401, "Sign in to see this.")
    return user


User = Annotated[str | None, Depends(current_user)]
SignedIn = Annotated[str, Depends(signed_in)]


def open_session(session_id: str, user: str | None) -> str:
    """Before writing: create the session, or attach a signed-out one to the account now using it."""
    check_session_id(session_id)
    if not repo.ensure_session(session_id, user):
        raise HTTPException(404, NOT_YOURS)
    return session_id


def check_access(session_id: str, user: str | None) -> str:
    """Before reading: the session must be signed-out, or belong to this account."""
    check_session_id(session_id)
    if repo.session_owner(session_id) not in (None, user):
        raise HTTPException(404, NOT_YOURS)
    return session_id
