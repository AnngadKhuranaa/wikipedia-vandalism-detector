"""Per-page spike detector (SPEC §9), run on a timer by the worker.

Rule: a page's edit count in a 15-minute bucket against that page's own
15-minute baseline over the previous 7 days; spike if count >= ``min_edit_count``
and z >= ``min_z_score``.

- Counts come from the ``page_edits_15m`` continuous aggregate (real-time mode,
  so the bucket in progress is included). The in-progress bucket is checked
  on every run, so breaking news shows up before its 15 minutes are over. The
  bucket just finished is checked too, so its final count gets recorded.
- The aggregate has no rows for empty buckets, so the baseline is computed
  from sum and sum of squares over the *number of buckets*, zeros included.
  That number starts at our first stored edit (older buckets were not observed
  as zero, they were not observed at all), so a young deployment does not
  treat a page's whole unseen week as quiet.
- std is floored at ``min_std``: a page with an all-zero baseline would
  otherwise have an infinite z for any edit.
- Time is event time (newest stored edit), as in the edit-war detector.

``spikes`` has UNIQUE (page_id, window_start): a re-run upserts and only a new
spike, or a bucket whose count grew, is written and published again.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import Connection, Engine, text

from revert_core.config import Settings, SpikeSettings
from revert_core.logging import get_logger
from revert_core.models import SpikeEvent
from worker.detectors import event_now, try_lock

log = get_logger(__name__)

# pg_try_advisory_xact_lock key ("SPKE").
LOCK_KEY = 0x53504B45

# Bucket width of the page_edits_15m continuous aggregate (migration 0002).
AGGREGATE_BUCKET_MINUTES = 15


@dataclass(frozen=True)
class Baseline:
    mean: float
    std: float
    buckets: int


@dataclass(frozen=True)
class SpikeCandidate:
    page_id: int
    page_title: str
    window_start: datetime
    edit_count: int
    baseline_mean: float
    z_score: float


# ---- pure logic -------------------------------------------------------------------


def baseline_from_sums(total: float, total_sq: float, buckets: int) -> Baseline:
    """Population mean and std over ``buckets`` buckets (absent buckets = 0 edits)."""
    if buckets <= 0:
        raise ValueError("baseline needs at least one bucket")
    mean = total / buckets
    var = max(0.0, total_sq / buckets - mean * mean)  # clamp float error
    return Baseline(mean=mean, std=math.sqrt(var), buckets=buckets)


def baseline_from_counts(counts: Sequence[int], buckets: int) -> Baseline:
    """Same, from the non-empty buckets' counts (tests, and documentation)."""
    return baseline_from_sums(float(sum(counts)), float(sum(c * c for c in counts)), buckets)


def z_score(count: int, baseline: Baseline, cfg: SpikeSettings) -> float:
    return (count - baseline.mean) / max(baseline.std, cfg.min_std)


def is_spike(count: int, z: float, cfg: SpikeSettings) -> bool:
    return count >= cfg.min_edit_count and z >= cfg.min_z_score


def baseline_buckets(window_start: datetime, observed_from: datetime, cfg: SpikeSettings) -> int:
    """Buckets in [window_start - baseline_days, window_start), not before ``observed_from``."""
    width = timedelta(minutes=cfg.window_minutes)
    start = max(window_start - timedelta(days=cfg.baseline_days), observed_from)
    return max(0, math.ceil((window_start - start) / width))


def evaluate(
    page_id: int,
    page_title: str,
    window_start: datetime,
    count: int,
    total: float,
    total_sq: float,
    observed_from: datetime,
    cfg: SpikeSettings,
) -> SpikeCandidate | None:
    """A spike for this page and bucket, or None. None also when there is no
    baseline yet (the very first observed bucket)."""
    buckets = baseline_buckets(window_start, observed_from, cfg)
    if buckets == 0:
        return None
    baseline = baseline_from_sums(total, total_sq, buckets)
    z = z_score(count, baseline, cfg)
    if not is_spike(count, z, cfg):
        return None
    return SpikeCandidate(page_id, page_title, window_start, count, baseline.mean, z)


# ---- database -----------------------------------------------------------------------

OBSERVED_FROM_SQL = text("SELECT time_bucket(:width, min(ts)) FROM edits")
BUCKET_SQL = text("SELECT time_bucket(:width, CAST(:now AS timestamptz))")

# Buckets to check (count already above the floor) with their page's baseline
# sums. Baseline rows: same page, before the bucket, within baseline_days, and
# not before we started observing.
CANDIDATES_SQL = text(
    """
    WITH cur AS (
        SELECT page_id, page_title, bucket, edit_count
        FROM page_edits_15m
        WHERE bucket >= :since AND bucket <= :now AND edit_count >= :min_count
    )
    SELECT c.page_id, c.page_title, c.bucket, c.edit_count,
           coalesce(sum(h.edit_count), 0) AS total,
           coalesce(sum(h.edit_count * h.edit_count), 0) AS total_sq
    FROM cur c
    LEFT JOIN page_edits_15m h
           ON h.page_id = c.page_id
          AND h.bucket < c.bucket
          AND h.bucket >= greatest(c.bucket - :baseline, CAST(:observed_from AS timestamptz))
    GROUP BY c.page_id, c.page_title, c.bucket, c.edit_count
    ORDER BY c.bucket, c.page_id
    """
)

# Insert, or update when the bucket's count grew; RETURNING gives exactly the
# rows that changed. (xmax = 0) is true for a freshly inserted row.
UPSERT_SQL = text(
    """
    INSERT INTO spikes (page_id, page_title, window_start, edit_count, baseline_mean, z_score)
    VALUES (:page_id, :page_title, :window_start, :edit_count, :baseline_mean, :z_score)
    ON CONFLICT (page_id, window_start) DO UPDATE
        SET edit_count = excluded.edit_count,
            baseline_mean = excluded.baseline_mean,
            z_score = excluded.z_score,
            page_title = excluded.page_title
        WHERE spikes.edit_count < excluded.edit_count
    RETURNING id, page_id, page_title, window_start, edit_count, baseline_mean, z_score,
              detected_at, (xmax = 0) AS inserted
    """
)


def _wall_now() -> datetime:
    return datetime.now(UTC)


class SpikeDetector:
    """One run = candidates -> z-scores -> upsert -> publish -> commit (one
    transaction; publish before commit, as in ``EditWarDetector``)."""

    name = "spikes"

    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        publish: Callable[[Sequence[SpikeEvent]], None],
        wall_clock: Callable[[], datetime] = _wall_now,
    ) -> None:
        if settings.spike.window_minutes != AGGREGATE_BUCKET_MINUTES:
            raise ValueError(
                f"spike.window_minutes={settings.spike.window_minutes} but the "
                f"page_edits_15m aggregate has {AGGREGATE_BUCKET_MINUTES}-minute buckets; "
                "changing the window needs a new continuous aggregate (migration)"
            )
        self.engine = engine
        self.cfg = settings.spike
        self.publish = publish
        self.wall_clock = wall_clock

    def run_once(self) -> list[SpikeEvent]:
        with self.engine.begin() as conn:
            if not try_lock(conn, LOCK_KEY):
                log.debug("spike detector already running elsewhere; skipping")
                return []
            now = event_now(conn, self.wall_clock())
            if now is None:
                return []
            events = self._detect(conn, now)
            if events:
                self.publish(events)
        return events

    def _detect(self, conn: Connection, now: datetime) -> list[SpikeEvent]:
        width = timedelta(minutes=self.cfg.window_minutes)
        observed_from: datetime = conn.execute(OBSERVED_FROM_SQL, {"width": width}).scalar_one()
        current: datetime = conn.execute(BUCKET_SQL, {"width": width, "now": now}).scalar_one()
        rows = conn.execute(
            CANDIDATES_SQL,
            {
                "since": current - width,  # the bucket just finished + the current one
                "now": now,
                "min_count": self.cfg.min_edit_count,
                "baseline": timedelta(days=self.cfg.baseline_days),
                "observed_from": observed_from,
            },
        ).all()

        events: list[SpikeEvent] = []
        for row in rows:
            spike = evaluate(
                page_id=row.page_id,
                page_title=row.page_title,
                window_start=row.bucket,
                count=int(row.edit_count),
                total=float(row.total),
                total_sq=float(row.total_sq),
                observed_from=observed_from,
                cfg=self.cfg,
            )
            if spike is None:
                continue
            stored = conn.execute(
                UPSERT_SQL,
                {
                    "page_id": spike.page_id,
                    "page_title": spike.page_title,
                    "window_start": spike.window_start,
                    "edit_count": spike.edit_count,
                    "baseline_mean": spike.baseline_mean,
                    "z_score": spike.z_score,
                },
            ).one_or_none()
            if stored is None:  # already stored with this count
                continue
            events.append(
                SpikeEvent(
                    change="new" if stored.inserted else "updated",
                    id=stored.id,
                    page_id=stored.page_id,
                    page_title=stored.page_title,
                    window_start=stored.window_start,
                    edit_count=stored.edit_count,
                    baseline_mean=stored.baseline_mean,
                    z_score=stored.z_score,
                    detected_at=stored.detected_at,
                )
            )
        return events
