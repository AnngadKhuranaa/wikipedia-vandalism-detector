"""Per-app state and FastAPI dependencies.

Routes are plain ``def`` functions using sync SQLAlchemy (FastAPI runs them in
its thread pool), like the rest of the codebase; only I/O to other services
(MediaWiki, metrics endpoints, Kafka) is async.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import Connection, Engine, text

from api.diffs import DiffSource
from api.health import SystemHealth
from api.live import LiveHub
from api.schedule import RetrainScheduler
from api.security import InvalidTokenError, reviewer_id_from_token
from api.training import TrainingRunner
from revert_core.config import Settings


@dataclass
class AppState:
    settings: Settings
    engine: Engine
    jwt_key: str
    diffs: DiffSource
    health: SystemHealth
    hub: LiveHub
    trainer: TrainingRunner
    scheduler: RetrainScheduler


def get_state(request: Request) -> AppState:
    state: AppState = request.app.state.revert
    return state


State = Annotated[AppState, Depends(get_state)]


@dataclass(frozen=True)
class Reviewer:
    id: int
    email: str


_bearer = HTTPBearer(auto_error=False)


def current_reviewer(
    state: State,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> Reviewer:
    unauthorized = HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "invalid or missing bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None:
        raise unauthorized
    try:
        reviewer_id = reviewer_id_from_token(credentials.credentials, state.jwt_key)
    except InvalidTokenError:
        raise unauthorized from None
    with state.engine.connect() as conn:
        row = conn.execute(
            text("SELECT id, email FROM reviewers WHERE id = :id"), {"id": reviewer_id}
        ).one_or_none()
    if row is None:  # account deleted after the token was issued
        raise unauthorized
    return Reviewer(row.id, row.email)


CurrentReviewer = Annotated[Reviewer, Depends(current_reviewer)]


def event_now(conn: Connection) -> datetime:
    """Newest stored edit (never ahead of the wall clock), else the wall clock.

    Same clock as the worker's detectors, so "the last 6 hours" on the
    trending page means the same thing as in the spike detector, and a dev
    database without a running ingestor still shows its data.
    """
    wall = datetime.now(UTC)
    newest: datetime | None = conn.execute(text("SELECT max(ts) FROM edits")).scalar()
    return wall if newest is None else min(newest, wall)
