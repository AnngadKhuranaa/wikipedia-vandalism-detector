"""Spike detector: z-score logic on synthetic bucket series, and DB runs."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, insert, select, text

from revert_core.config import Settings, SpikeSettings
from revert_core.models import Edit, SpikeEvent
from revert_core.tables import EditRow, SpikeRow
from worker.parsing import edit_to_row
from worker.spikes import (
    LOCK_KEY,
    SpikeDetector,
    baseline_buckets,
    baseline_from_counts,
    evaluate,
    is_spike,
    z_score,
)

CFG = SpikeSettings()  # 15 min, 7 days, count >= 5, z >= 4, std floor 1
WEEK = 7 * 96  # 15-minute buckets in 7 days


def series(pattern: Sequence[int], buckets: int) -> list[int]:
    """Repeat ``pattern`` to fill ``buckets`` buckets."""
    return [pattern[i % len(pattern)] for i in range(buckets)]


# ---- pure logic -------------------------------------------------------------------


def test_baseline_counts_empty_buckets_as_zero() -> None:
    b = baseline_from_counts([4], buckets=4)  # one bucket with 4 edits, three empty
    assert b.mean == 1.0
    assert b.std == pytest.approx(3**0.5)


def test_normal_busy_page_is_not_a_spike() -> None:
    # Busy every bucket (4..12 edits); 14 now is a bit above normal.
    baseline = baseline_from_counts(series([4, 8, 12], WEEK), WEEK)
    z = z_score(14, baseline, CFG)
    assert baseline.mean == pytest.approx(8.0)
    assert z < CFG.min_z_score
    assert not is_spike(14, z, CFG)


def test_quiet_page_that_suddenly_gets_busy_is_a_spike() -> None:
    # One edit every two hours, then 9 edits in 15 minutes.
    baseline = baseline_from_counts(series([1, 0, 0, 0, 0, 0, 0, 0], WEEK), WEEK)
    z = z_score(9, baseline, CFG)
    assert z >= CFG.min_z_score
    assert is_spike(9, z, CFG)


def test_busy_page_with_a_real_burst_is_a_spike() -> None:
    baseline = baseline_from_counts(series([4, 8, 12], WEEK), WEEK)
    assert is_spike(40, z_score(40, baseline, CFG), CFG)


def test_too_few_edits_is_never_a_spike() -> None:
    baseline = baseline_from_counts([], WEEK)  # never edited
    z = z_score(4, baseline, CFG)
    assert z >= CFG.min_z_score  # z alone would fire...
    assert not is_spike(4, z, CFG)  # ...but 4 < min_edit_count


def test_std_floor_keeps_z_finite() -> None:
    baseline = baseline_from_counts([], WEEK)
    assert z_score(5, baseline, CFG) == pytest.approx(5.0)
    assert z_score(5, baseline, SpikeSettings(min_std=2.0)) == pytest.approx(2.5)


def test_constant_baseline_uses_the_floor() -> None:
    # A page edited exactly 6 times every bucket: std 0 -> floor 1.
    baseline = baseline_from_counts(series([6], WEEK), WEEK)
    assert baseline.std == 0.0
    assert not is_spike(9, z_score(9, baseline, CFG), CFG)  # z = 3
    assert is_spike(10, z_score(10, baseline, CFG), CFG)  # z = 4


def test_baseline_starts_when_observation_starts() -> None:
    window = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    assert baseline_buckets(window, window - timedelta(days=30), CFG) == WEEK
    assert baseline_buckets(window, window - timedelta(hours=2), CFG) == 8
    assert baseline_buckets(window, window, CFG) == 0


def test_young_deployment_does_not_see_a_quiet_week() -> None:
    # Observed for 2 h: a page with 6 edits/bucket all along is not spiking at 8,
    # even though over a "full week of zeros" it would look like one.
    window = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    observed = window - timedelta(hours=2)
    counts = series([4, 8], 8)
    total, total_sq = sum(counts), sum(c * c for c in counts)
    assert evaluate(1, "P", window, 8, total, total_sq, observed, CFG) is None
    full_week = window - timedelta(days=7)
    assert evaluate(1, "P", window, 8, total, total_sq, full_week, CFG) is not None


def test_first_observed_bucket_has_no_baseline() -> None:
    window = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    assert evaluate(1, "P", window, 50, 0, 0, window, CFG) is None


def test_thresholds_come_from_config() -> None:
    window = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    week_ago = window - timedelta(days=7)
    assert evaluate(1, "P", window, 6, 0, 0, week_ago, CFG) is not None
    assert evaluate(1, "P", window, 6, 0, 0, week_ago, SpikeSettings(min_edit_count=7)) is None
    assert evaluate(1, "P", window, 6, 0, 0, week_ago, SpikeSettings(min_z_score=7)) is None


def test_window_must_match_the_aggregate(db: Engine) -> None:
    with pytest.raises(ValueError, match="page_edits_15m"):
        SpikeDetector(db, Settings(spike=SpikeSettings(window_minutes=30)), lambda _: None)


# ---- database ---------------------------------------------------------------------

_rev = itertools.count(5_000_000)
BUSY, QUIET, SMALL = 101, 102, 103


def _bucket_start() -> datetime:
    """A bucket 3 days ago: recent enough for retention, settled for the aggregate."""
    t = datetime.now(UTC) - timedelta(days=3)
    return t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)


B = _bucket_start()


def row(page_id: int, ts: datetime) -> dict[str, Any]:
    rev = next(_rev)
    edit = Edit(
        event_id=f"s{rev}",
        rev_id=rev,
        page_id=page_id,
        page_title=f"Page {page_id}",
        ts=ts,
        user_name="U",
        user_is_anon=False,
        user_is_bot=False,
        is_minor=False,
        new_len=100,
        byte_delta=1,
    )
    return edit_to_row(edit)


def add(engine: Engine, rows: list[dict[str, Any]]) -> None:
    with engine.begin() as conn:
        conn.execute(insert(EditRow), rows)
    # The aggregate's real-time part only covers buckets after its last
    # refresh; refresh explicitly so tests do not depend on the policy job.
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(
            text("CALL refresh_continuous_aggregate('page_edits_15m', :a, :b)"),
            {"a": B - timedelta(days=8), "b": B + timedelta(hours=2)},
        )


def burst(page_id: int, bucket: datetime, n: int) -> list[dict[str, Any]]:
    return [row(page_id, bucket + timedelta(seconds=30 * (i + 1))) for i in range(n)]


@pytest.fixture
def spikes_db(db: Engine) -> Engine:
    with db.begin() as conn:
        conn.execute(text("TRUNCATE spikes"))
    # One day of history before B.
    width = timedelta(minutes=15)
    history: list[dict[str, Any]] = []
    for i in range(1, 97):
        bucket = B - i * width
        history += burst(BUSY, bucket, [4, 8, 12][i % 3])  # busy every bucket
        if i % 8 == 0:
            history += burst(QUIET, bucket, 1)  # an edit every 2 h
    add(db, history)
    return db


@pytest.fixture
def published() -> list[SpikeEvent]:
    return []


@pytest.fixture
def detector(spikes_db: Engine, published: list[SpikeEvent]) -> SpikeDetector:
    return SpikeDetector(spikes_db, Settings(), published.extend)


def stored(engine: Engine) -> list[Any]:
    table = SpikeRow.__table__
    with engine.connect() as conn:
        return list(conn.execute(select(table).order_by(table.c.id)).all())


def test_db_spike_vs_normal_busy_page(
    spikes_db: Engine, detector: SpikeDetector, published: list[SpikeEvent]
) -> None:
    add(
        spikes_db,
        burst(BUSY, B, 14)  # busy page, a bit above its normal 8
        + burst(QUIET, B, 6)  # quiet page wakes up
        + burst(SMALL, B, 4),  # new page, below min_edit_count
    )

    events = detector.run_once()
    assert [(e.change, e.page_id, e.edit_count, e.window_start) for e in events] == [
        ("new", QUIET, 6, B)
    ]
    assert events[0].baseline_mean == pytest.approx(12 / 96)  # 12 edits over 96 buckets
    assert events[0].z_score >= 4
    assert published == events
    assert [(r.page_id, r.edit_count) for r in stored(spikes_db)] == [(QUIET, 6)]

    # Same data again: idempotent, nothing republished.
    published.clear()
    assert detector.run_once() == []
    assert published == []

    # The bucket keeps growing: the spike is updated, not duplicated.
    add(spikes_db, [row(QUIET, B + timedelta(minutes=10)) for _ in range(3)])
    (update,) = detector.run_once()
    assert (update.change, update.id, update.edit_count) == ("updated", events[0].id, 9)
    assert len(stored(spikes_db)) == 1


def test_db_finished_bucket_is_still_checked(spikes_db: Engine, detector: SpikeDetector) -> None:
    # The burst is in B, but event time has moved into the next bucket.
    add(spikes_db, [*burst(QUIET, B, 7), row(BUSY, B + timedelta(minutes=16))])
    (event,) = detector.run_once()
    assert (event.page_id, event.window_start) == (QUIET, B)

    # Two buckets later B is no longer checked; nothing new either.
    add(spikes_db, [row(BUSY, B + timedelta(minutes=31))])
    assert detector.run_once() == []


def test_db_publish_failure_rolls_back(spikes_db: Engine) -> None:
    add(spikes_db, burst(QUIET, B, 6))

    def fail(_: Sequence[SpikeEvent]) -> None:
        raise TimeoutError("broker down")

    with pytest.raises(TimeoutError):
        SpikeDetector(spikes_db, Settings(), fail).run_once()
    assert stored(spikes_db) == []

    published: list[SpikeEvent] = []
    (event,) = SpikeDetector(spikes_db, Settings(), published.extend).run_once()
    assert event.change == "new"


def test_db_skips_while_another_run_holds_the_lock(
    spikes_db: Engine, detector: SpikeDetector
) -> None:
    add(spikes_db, burst(QUIET, B, 6))
    with spikes_db.connect() as other, other.begin():
        other.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": LOCK_KEY})
        assert detector.run_once() == []
    assert len(detector.run_once()) == 1


def test_db_no_edits_no_run(db: Engine) -> None:
    with db.begin() as conn:
        conn.execute(text("TRUNCATE spikes"))
    assert SpikeDetector(db, Settings(), lambda _: None).run_once() == []
