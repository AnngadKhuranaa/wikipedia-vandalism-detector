"""GET /edit-wars?status=, GET /edit-wars/{id}."""

from __future__ import annotations

from datetime import timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import text

from api.deps import State
from api.schemas import EditWarDetail, EditWarOut, TimelineEdit

router = APIRouter(prefix="/edit-wars", tags=["edit wars"])

WAR_COLS = "id, page_id, page_title, users, revert_count, started_at, last_activity_at, status"

LIST_SQL = text(
    f"""
    SELECT {WAR_COLS} FROM edit_wars
    WHERE CAST(:status AS text) IS NULL OR status = :status
    ORDER BY last_activity_at DESC, id DESC
    LIMIT :limit
    """  # noqa: S608 - constant column list
)
ONE_SQL = text(f"SELECT {WAR_COLS} FROM edit_wars WHERE id = :id")  # noqa: S608
# Every edit on the page from one detector window before the war started to its
# last activity: the edits that were fought over, and the reverts.
TIMELINE_SQL = text(
    """
    SELECT rev_id, ts, user_name, comment, byte_delta, is_revert, revert_method, reverted_rev_ids
    FROM edits
    WHERE page_id = :page_id AND ts >= :start AND ts <= :end
    ORDER BY ts, rev_id
    LIMIT :limit
    """
)


@router.get("", response_model=list[EditWarOut])
def list_wars(
    state: State,
    status_: Annotated[Literal["ACTIVE", "COOLED"] | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1)] = 100,
) -> list[EditWarOut]:
    """Edit wars, most recently active first."""
    with state.engine.connect() as conn:
        rows = conn.execute(
            LIST_SQL, {"status": status_, "limit": min(limit, state.settings.api.max_limit)}
        ).all()
    return [EditWarOut.model_validate(r) for r in rows]


@router.get("/{war_id}", response_model=EditWarDetail)
def war_detail(war_id: int, state: State) -> EditWarDetail:
    """One war with its timeline of edits on the page."""
    window = timedelta(minutes=state.settings.edit_war.window_minutes)
    with state.engine.connect() as conn:
        war = conn.execute(ONE_SQL, {"id": war_id}).one_or_none()
        if war is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "edit war not found")
        timeline = conn.execute(
            TIMELINE_SQL,
            {
                "page_id": war.page_id,
                "start": war.started_at - window,
                "end": war.last_activity_at,
                "limit": state.settings.api.max_limit,
            },
        ).all()
    return EditWarDetail(
        **war._asdict(), timeline=[TimelineEdit.model_validate(t) for t in timeline]
    )
