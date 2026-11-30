"""POST /auth/login, GET /auth/me."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import text

from api import metrics
from api.deps import CurrentReviewer, State
from api.schemas import LoginIn, ReviewerOut, TokenOut
from api.security import DUMMY_HASH, issue_token, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, state: State) -> TokenOut:
    """Exchange email + password for a bearer token."""
    with state.engine.connect() as conn:
        row = conn.execute(
            text("SELECT id, password_hash FROM reviewers WHERE lower(email) = lower(:e)"),
            {"e": body.email.strip()},
        ).one_or_none()
    # Hash even for an unknown email: same response time either way.
    ok = verify_password(body.password, row.password_hash if row else DUMMY_HASH)
    if row is None or not ok:
        metrics.LOGINS.labels("failed").inc()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid email or password")
    metrics.LOGINS.labels("ok").inc()
    issued = issue_token(row.id, state.jwt_key, state.settings.api.jwt_ttl_minutes)
    return TokenOut(access_token=issued.token, expires_at=issued.expires_at)


@router.get("/me", response_model=ReviewerOut)
def me(reviewer: CurrentReviewer) -> ReviewerOut:
    return ReviewerOut(id=reviewer.id, email=reviewer.email)
