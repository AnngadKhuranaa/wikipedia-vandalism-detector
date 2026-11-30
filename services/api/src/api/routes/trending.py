"""GET /trending: spiking pages + top edited pages, each with a sparkline."""

from __future__ import annotations

from datetime import datetime, timedelta

from fastapi import APIRouter
from sqlalchemy import Connection, text

from api.deps import State, event_now
from api.schemas import SpikeOut, TopPage, TrendingOut

router = APIRouter(tags=["trending"])

BUCKET = timedelta(minutes=15)  # page_edits_15m

# Latest spike per page (a page spiking in several windows is one card).
SPIKES_SQL = text(
    """
    SELECT * FROM (
        SELECT DISTINCT ON (page_id)
               id, page_id, page_title, window_start, edit_count, baseline_mean, z_score,
               detected_at
        FROM spikes
        WHERE window_start >= :since AND window_start <= :now
        ORDER BY page_id, window_start DESC
    ) latest
    ORDER BY window_start DESC, z_score DESC
    LIMIT :limit
    """
)
TOP_SQL = text(
    """
    SELECT page_id, last(page_title, bucket) AS page_title, sum(edit_count) AS edit_count
    FROM page_edits_15m
    WHERE bucket >= :since AND bucket <= :now
    GROUP BY page_id
    ORDER BY edit_count DESC, page_id
    LIMIT :limit
    """
)
SPARK_SQL = text(
    """
    SELECT page_id, bucket, edit_count FROM page_edits_15m
    WHERE page_id = ANY(CAST(:pages AS bigint[])) AND bucket >= :start AND bucket <= :now
    """
)


def sparklines(
    conn: Connection, pages: list[int], start: datetime, now: datetime, buckets: int
) -> dict[int, list[int]]:
    """Edits per 15-minute bucket from ``start``, zero-filled, per page."""
    out = {p: [0] * buckets for p in pages}
    if not pages:
        return out
    for row in conn.execute(SPARK_SQL, {"pages": pages, "start": start, "now": now}):
        i = int((row.bucket - start) / BUCKET)
        if 0 <= i < buckets:
            out[row.page_id][i] = int(row.edit_count)
    return out


@router.get("/trending", response_model=TrendingOut)
def trending(state: State) -> TrendingOut:
    """What the world is editing right now (event time: newest stored edit)."""
    cfg = state.settings.api
    with state.engine.connect() as conn:
        now = event_now(conn)
        current = conn.execute(
            text("SELECT time_bucket(INTERVAL '15 minutes', CAST(:now AS timestamptz))"),
            {"now": now},
        ).scalar_one()
        spikes = conn.execute(
            SPIKES_SQL,
            {
                "since": now - timedelta(hours=cfg.trending_spike_hours),
                "now": now,
                "limit": cfg.trending_limit,
            },
        ).all()
        top = conn.execute(
            TOP_SQL,
            {
                "since": current - timedelta(minutes=cfg.top_pages_minutes) + BUCKET,
                "now": now,
                "limit": cfg.trending_limit,
            },
        ).all()
        start = current - (cfg.sparkline_buckets - 1) * BUCKET
        pages = sorted({s.page_id for s in spikes} | {t.page_id for t in top})
        lines = sparklines(conn, pages, start, now, cfg.sparkline_buckets)
    return TrendingOut(
        as_of=now,
        sparkline_start=start,
        spikes=[SpikeOut(**s._asdict(), sparkline=lines[s.page_id]) for s in spikes],
        top_pages=[
            TopPage(
                page_id=t.page_id,
                page_title=t.page_title,
                edit_count=int(t.edit_count),
                sparkline=lines[t.page_id],
            )
            for t in top
        ],
    )
