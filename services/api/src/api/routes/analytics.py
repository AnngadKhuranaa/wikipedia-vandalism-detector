"""GET /analytics/hourly?days=: edits per hour by editor class, flag rate."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import text

from api.deps import State
from api.schemas import HourlyBucket, HourlyOut, HourOfDay

router = APIRouter(prefix="/analytics", tags=["analytics"])

# Continuous aggregates edits_hourly + flags_hourly. flags_hourly is per model
# version; summing versions keeps flagged/scored a rate even if an edit was
# scored by two versions.
HOURLY_SQL = text(
    """
    SELECT h.bucket, h.edits_total, h.edits_bot, h.edits_anon, h.edits_registered, h.reverts,
           coalesce(f.scored, 0) AS scored, coalesce(f.flagged, 0) AS flagged
    FROM edits_hourly h
    LEFT JOIN (
        SELECT bucket, sum(scored) AS scored, sum(flagged) AS flagged
        FROM flags_hourly WHERE bucket >= :since GROUP BY bucket
    ) f ON f.bucket = h.bucket
    WHERE h.bucket >= :since
    ORDER BY h.bucket
    """
)


def _rate(flagged: int, scored: int) -> float | None:
    return flagged / scored if scored else None


@router.get("/hourly", response_model=HourlyOut)
def hourly(state: State, days: Annotated[int, Query(ge=1)] = 7) -> HourlyOut:
    """Per hour for the last ``days`` days, plus flag rate by hour of day (UTC)."""
    if days > state.settings.api.analytics_max_days:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"days must be <= {state.settings.api.analytics_max_days}",
        )
    since = datetime.now(UTC) - timedelta(days=days)
    with state.engine.connect() as conn:
        rows = conn.execute(HOURLY_SQL, {"since": since}).all()
    buckets = [
        HourlyBucket(**r._asdict(), flag_rate=_rate(int(r.flagged), int(r.scored))) for r in rows
    ]
    by_hour = {h: [0, 0] for h in range(24)}
    for b in buckets:
        by_hour[b.bucket.astimezone(UTC).hour][0] += b.scored
        by_hour[b.bucket.astimezone(UTC).hour][1] += b.flagged
    return HourlyOut(
        days=days,
        buckets=buckets,
        by_hour_of_day=[
            HourOfDay(hour=h, scored=s, flagged=f, flag_rate=_rate(f, s))
            for h, (s, f) in by_hour.items()
        ],
    )
