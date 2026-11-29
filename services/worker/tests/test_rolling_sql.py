"""Rolling features from TimescaleDB match the in-memory (training) backend."""

from __future__ import annotations

import random
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from sqlalchemy import Engine

from revert_core.config import ScoringSettings
from revert_core.features import RollingCounts
from revert_core.models import Edit
from revert_core.rolling import HistoryIndex, RollingWindows, fetch_rolling_counts
from worker.store import EditStore

MakeEdit = Callable[..., Edit]
WINDOWS = RollingWindows.from_settings(ScoringSettings())
T0 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def synthetic_history(make_edit: MakeEdit, n: int = 400, seed: int = 7) -> list[Edit]:
    """Random edits on a few pages by a few users over ~2 days, with reverts.

    Few pages/users and many same-second timestamps make window boundaries,
    rev_id tie-breaks and revert ranges all occur often.
    """
    rng = random.Random(seed)  # noqa: S311 - reproducible test data, not crypto
    pages, users = [1, 2, 3, 4], ["Alice", "Bob", "~2026-1-1", None]
    edits: list[Edit] = []
    by_page: dict[int, list[int]] = {p: [] for p in pages}
    ts = T0 - timedelta(days=2)
    for i in range(n):
        rev_id = 1000 + i
        ts += timedelta(seconds=rng.choice([0, 0, 1, 30, 300, 1800]))
        page = rng.choice(pages)
        reverted = None
        if by_page[page] and rng.random() < 0.2:
            newest = by_page[page][-1]
            oldest = rng.choice(by_page[page][-3:])
            reverted = sorted({oldest, newest})
        edits.append(
            make_edit(
                rev_id=rev_id,
                ts=ts,
                page_id=page,
                user_name=rng.choice(users),
                is_revert=reverted is not None,
                reverted_rev_ids=reverted,
            )
        )
        by_page[page].append(rev_id)
    return edits


def test_sql_matches_in_memory_backend(db: Engine, make_edit: MakeEdit) -> None:
    history = synthetic_history(make_edit)
    EditStore(db).upsert_edits(history)

    with db.connect() as conn:
        sql = fetch_rolling_counts(conn, history, WINDOWS)
    index = HistoryIndex(history, WINDOWS)

    mismatches = [e.rev_id for e in history if sql[e.rev_id] != index.counts_for(e)]
    assert mismatches == []
    # The scenario actually exercises every feature.
    assert any(c.user_previously_reverted for c in sql.values())
    assert max(c.page_edits_short for c in sql.values()) >= 3
    assert any(c.page_edits_long > c.page_edits_short for c in sql.values())


def test_sql_counts_for_known_case(db: Engine, make_edit: MakeEdit) -> None:
    def at(minutes: float) -> datetime:
        return T0 + timedelta(minutes=minutes)

    EditStore(db).upsert_edits(
        [
            make_edit(rev_id=1, ts=at(-120), page_id=9, user_name="Vandal"),
            make_edit(
                rev_id=2,
                ts=at(-110),
                page_id=9,
                user_name="P",
                is_revert=True,
                reverted_rev_ids=[1],
            ),
            make_edit(rev_id=3, ts=at(-10), page_id=9, user_name="Other"),
            make_edit(rev_id=4, ts=at(-5), page_id=8, user_name="Vandal"),
        ]
    )
    target = make_edit(rev_id=5, ts=at(0), page_id=9, user_name="Vandal")
    with db.connect() as conn:
        counts = fetch_rolling_counts(conn, [target], WINDOWS)
    assert counts == {
        5: RollingCounts(
            page_edits_short=1,
            page_edits_long=3,
            user_edits_recent=1,
            user_previously_reverted=True,
        )
    }


def test_sql_empty_batch(db: Engine) -> None:
    with db.connect() as conn:
        assert fetch_rolling_counts(conn, [], WINDOWS) == {}


def test_sql_target_not_stored_yet_and_hidden_user(db: Engine, make_edit: MakeEdit) -> None:
    EditStore(db).upsert_edits([make_edit(rev_id=1, ts=T0, user_name=None)])
    target = make_edit(rev_id=2, ts=T0, user_name=None)
    with db.connect() as conn:
        counts = fetch_rolling_counts(conn, [target], WINDOWS)
    assert counts[2] == RollingCounts(page_edits_short=1, page_edits_long=1)
