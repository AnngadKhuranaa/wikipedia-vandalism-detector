"""Edits: GET /edits/live, GET /edits/{rev_id}, POST /edits/{rev_id}/review, GET /flags."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import Connection, text

from api import metrics
from api.deps import AppState, CurrentReviewer, State, event_now
from api.diffs import DiffUnavailableError
from api.schemas import (
    EditDetail,
    EffectiveLabel,
    FlagItem,
    FlagsOut,
    LabelOut,
    LiveOut,
    ReviewIn,
    ScoredEdit,
    ScoreOut,
)

router = APIRouter(tags=["edits"])

EDIT_COLS = """e.rev_id, e.ts, e.page_id, e.page_title, e.user_name, e.user_is_anon,
               e.user_is_bot, e.is_minor, e.comment, e.byte_delta, e.is_revert"""
SCORE_COLS = "s.model_version, s.stage1_score, s.stage2_score, s.final_score, s.flagged"

# Newest score per edit (an edit is scored once per model version that saw it).
LIVE_SQL = text(
    f"""
    SELECT {EDIT_COLS}, {SCORE_COLS}
    FROM edits e
    CROSS JOIN LATERAL (
        SELECT * FROM scores s
        WHERE s.rev_id = e.rev_id AND s.ts = e.ts
        ORDER BY s.scored_at DESC LIMIT 1
    ) s
    WHERE e.ts > :since AND e.ts <= :until
      AND (NOT :anon_only OR e.user_is_anon)
      AND (NOT :flagged_only OR s.flagged)
      AND s.final_score >= :min_score
    ORDER BY e.ts DESC, e.rev_id DESC
    LIMIT :limit
    """  # noqa: S608 - column lists are constants
)

# Keyset pagination on (ts, rev_id): stable while new flags arrive, and no
# OFFSET scans. DISTINCT ON drops a second flagged score of the same edit.
FLAGS_SQL = text(
    f"""
    SELECT DISTINCT ON (s.ts, s.rev_id) {EDIT_COLS}, {SCORE_COLS}, r.label AS review_label
    FROM scores s
    JOIN edits e ON e.rev_id = s.rev_id AND e.ts = s.ts
    LEFT JOIN LATERAL (
        SELECT label FROM labels l
        WHERE l.rev_id = s.rev_id AND l.source = 'REVIEWER'
        ORDER BY l.created_at DESC, l.id DESC LIMIT 1
    ) r ON true
    WHERE s.flagged
      AND s.ts >= :since
      AND (CAST(:before_ts AS timestamptz) IS NULL
           OR s.ts < :before_ts OR (s.ts = :before_ts AND s.rev_id < :before_rev))
      AND s.final_score >= :min_score
      AND (:status = 'all' OR (:status = 'open') = (r.label IS NULL))
    ORDER BY s.ts DESC, s.rev_id DESC, s.scored_at DESC
    LIMIT :limit
    """  # noqa: S608 - column lists are constants
)

Limit = Annotated[int | None, Query(ge=1, description="Defaults to api.live_default_limit")]
MinScore = Annotated[float, Query(ge=0, le=1)]


def _limit(state: AppState, limit: int | None) -> int:
    return min(limit or state.settings.api.live_default_limit, state.settings.api.max_limit)


@router.get("/edits/live", response_model=LiveOut)
def live_edits(
    state: State,
    limit: Limit = None,
    flagged_only: bool = False,
    anon_only: bool = False,
    min_score: MinScore = 0.0,
) -> LiveOut:
    """Most recent scored edits, newest first (the live feed's initial page)."""
    with state.engine.connect() as conn:
        until = event_now(conn)
        rows = conn.execute(
            LIVE_SQL,
            {
                "since": until - timedelta(hours=state.settings.api.live_lookback_hours),
                "until": until,
                "anon_only": anon_only,
                "flagged_only": flagged_only,
                "min_score": min_score,
                "limit": _limit(state, limit),
            },
        ).all()
    return LiveOut(edits=[ScoredEdit.model_validate(r) for r in rows], as_of=until)


def encode_cursor(ts: datetime, rev_id: int) -> str:
    return f"{ts.isoformat()}~{rev_id}"


def decode_cursor(cursor: str) -> tuple[datetime, int]:
    try:
        ts, rev = cursor.rsplit("~", 1)
        parsed = datetime.fromisoformat(ts)
        if parsed.tzinfo is None:
            raise ValueError("cursor timestamp has no timezone")
        return parsed, int(rev)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid cursor") from exc


@router.get("/flags", response_model=FlagsOut)
def flags(
    state: State,
    status_: Annotated[
        Literal["open", "reviewed", "all"],
        Query(alias="status", description="open = no reviewer verdict yet"),
    ] = "all",
    min_score: MinScore = 0.0,
    limit: Limit = None,
    cursor: Annotated[str | None, Query(description="next_cursor of the previous page")] = None,
) -> FlagsOut:
    """Flagged edits, newest first."""
    before_ts, before_rev = decode_cursor(cursor) if cursor else (None, 0)
    n = _limit(state, limit)
    with state.engine.connect() as conn:
        now = event_now(conn)
        rows = conn.execute(
            FLAGS_SQL,
            {
                "since": now - timedelta(days=state.settings.api.flags_lookback_days),
                "before_ts": before_ts,
                "before_rev": before_rev,
                "min_score": min_score,
                "status": status_,
                "limit": n,
            },
        ).all()
    items = [FlagItem.model_validate(r) for r in rows]
    last = items[-1] if len(items) == n else None
    return FlagsOut(flags=items, next_cursor=encode_cursor(last.ts, last.rev_id) if last else None)


# ---- detail ---------------------------------------------------------------------------

EDIT_SQL = text(
    """
    SELECT rev_id, parent_rev_id, ts, page_id, page_title, user_name, user_is_anon,
           user_is_bot, user_edit_count, is_minor, comment, old_len, new_len, byte_delta,
           is_revert, revert_method, reverted_rev_ids
    FROM edits WHERE rev_id = :rev_id
    ORDER BY ts DESC LIMIT 1
    """
)
SCORES_SQL = text(
    """
    SELECT model_version, stage1_score, stage2_score, final_score, flagged, top_features,
           features, scored_at
    FROM scores WHERE rev_id = :rev_id AND ts = :ts
    ORDER BY scored_at DESC
    """
)
LABELS_SQL = text(
    """
    SELECT l.id, l.source, l.label, l.reviewer_id, r.email AS reviewer_email, l.created_at
    FROM labels l LEFT JOIN reviewers r ON r.id = l.reviewer_id
    WHERE l.rev_id = :rev_id
    ORDER BY l.created_at DESC, l.id DESC
    """
)


def effective_label(labels: list[LabelOut]) -> EffectiveLabel:
    """Latest VANDALISM/OK reviewer verdict, else the auto label (as in ml/train.py)."""
    for lab in labels:  # newest first
        if lab.source == "REVIEWER" and lab.label != "UNSURE":
            return EffectiveLabel(label=lab.label, source="REVIEWER")
    auto = next((lab for lab in labels if lab.source == "AUTO_REVERT"), None)
    return EffectiveLabel(label=auto.label if auto else None, source=auto.source if auto else None)


def wikipedia_diff_url(api_url: str, rev_id: int) -> str:
    return f"{api_url.removesuffix('api.php')}index.php?diff={rev_id}"


def _load_detail(state: AppState, rev_id: int) -> dict[str, Any] | None:
    with state.engine.connect() as conn:
        edit = conn.execute(EDIT_SQL, {"rev_id": rev_id}).one_or_none()
        if edit is None:
            return None
        scores = conn.execute(SCORES_SQL, {"rev_id": rev_id, "ts": edit.ts}).all()
        labels = conn.execute(LABELS_SQL, {"rev_id": rev_id}).all()
    return {
        "edit": edit._asdict(),
        "scores": [ScoreOut.model_validate(s) for s in scores],
        "labels": [LabelOut.model_validate(lab) for lab in labels],
    }


@router.get("/edits/{rev_id}", response_model=EditDetail)
async def edit_detail(rev_id: int, state: State) -> EditDetail:
    """Edit + every score (features, SHAP explanation) + labels + sanitised diff."""
    loaded = await run_in_threadpool(_load_detail, state, rev_id)
    if loaded is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "edit not found (or past retention)")
    edit, scores, labels = loaded["edit"], loaded["scores"], loaded["labels"]

    diff_html: str | None = None
    diff_error: str | None = None
    if edit["parent_rev_id"]:
        try:
            diff_html = await state.diffs.diff_html(edit["parent_rev_id"], rev_id)
        except DiffUnavailableError as exc:
            metrics.DIFF_ERRORS.inc()
            diff_error = str(exc)
    else:
        diff_error = "page creation: no previous revision to compare with"

    return EditDetail(
        **edit,
        wikipedia_diff_url=wikipedia_diff_url(state.settings.wikimedia.api_url, rev_id),
        score=scores[0] if scores else None,
        scores=scores,
        labels=labels,
        effective_label=effective_label(labels),
        diff_html=diff_html,
        diff_error=diff_error,
    )


# ---- review ---------------------------------------------------------------------------

EXISTS_SQL = text(
    """
    SELECT EXISTS (SELECT 1 FROM edits WHERE rev_id = :r)
        OR EXISTS (SELECT 1 FROM training_examples WHERE rev_id = :r)
    """
)
# One verdict per reviewer per edit: reviewing again replaces it.
REVIEW_SQL = text(
    """
    INSERT INTO labels (rev_id, source, label, reviewer_id)
    VALUES (:rev_id, 'REVIEWER', :label, :reviewer_id)
    ON CONFLICT (rev_id, reviewer_id) WHERE source = 'REVIEWER'
    DO UPDATE SET label = excluded.label, created_at = now()
    RETURNING id, source, label, reviewer_id, created_at
    """
)


def _review(conn: Connection, rev_id: int, label: str, reviewer_id: int) -> Any:
    return conn.execute(
        REVIEW_SQL, {"rev_id": rev_id, "label": label, "reviewer_id": reviewer_id}
    ).one()


@router.post("/edits/{rev_id}/review", response_model=LabelOut)
def review(rev_id: int, body: ReviewIn, state: State, reviewer: CurrentReviewer) -> LabelOut:
    """Record (or replace) this reviewer's verdict. Reviewer labels override auto labels."""
    with state.engine.begin() as conn:
        if not conn.execute(EXISTS_SQL, {"r": rev_id}).scalar():
            raise HTTPException(status.HTTP_404_NOT_FOUND, "edit not found")
        row = _review(conn, rev_id, body.label, reviewer.id)
    return LabelOut(
        id=row.id,
        source=row.source,
        label=row.label,
        reviewer_id=row.reviewer_id,
        reviewer_email=reviewer.email,
        created_at=row.created_at,
    )
