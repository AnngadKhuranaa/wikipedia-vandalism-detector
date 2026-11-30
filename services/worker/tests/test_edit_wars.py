"""Edit-war detector: synthetic revert sequences (pure logic) and DB runs."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, insert, select, text

from revert_core.config import EditWarSettings, Settings
from revert_core.models import Edit, EditWarEvent
from revert_core.tables import EditRow, EditWarRow
from worker.edit_wars import (
    EditWarDetector,
    RevertEvent,
    WarState,
    advance,
    find_war_start,
    war_reverts,
)
from worker.parsing import edit_to_row

T0 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
CFG = EditWarSettings()  # 3 reverts, 2 users, 60 min window, 120 min cooldown
PAGE = 4242

_rev_ids = itertools.count(1)


def m(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def rv(user: str, reverted: str, minute: float, page_id: int = PAGE) -> RevertEvent:
    return RevertEvent(
        rev_id=next(_rev_ids),
        page_id=page_id,
        page_title="Contested page",
        ts=m(minute),
        user=user,
        reverted_users=frozenset({reverted} - {user}),
    )


def ping_pong(start: float = 0, step: float = 10, n: int = 3) -> list[RevertEvent]:
    """A reverts B, B reverts A, A reverts B, ..."""
    pairs = [("A", "B"), ("B", "A")]
    return [rv(*pairs[i % 2], start + i * step) for i in range(n)]


# ---- war_reverts ------------------------------------------------------------------


def test_mutual_reverts_make_participants() -> None:
    users, war = war_reverts(ping_pong())
    assert users == {"A", "B"}
    assert len(war) == 3


def test_patrollers_reverting_one_vandal_are_not_a_war() -> None:
    reverts = [rv("P1", "V", 0), rv("P2", "V", 5), rv("P3", "V", 10)]
    users, war = war_reverts(reverts)
    assert users == frozenset()
    assert war == []


def test_self_reverts_are_ignored() -> None:
    reverts = [rv("A", "A", 0), rv("A", "A", 1), rv("A", "A", 2)]
    assert war_reverts(reverts) == (frozenset(), [])


def test_bystander_reverts_are_dropped_from_the_war() -> None:
    # A and B war; a patroller also reverts a vandal on the same page.
    reverts = [*ping_pong(), rv("P", "V", 15)]
    users, war = war_reverts(reverts)
    assert users == {"A", "B"}
    assert all(r.user in {"A", "B"} for r in war)


def test_one_sided_chain_collapses() -> None:
    # C reverts A once, nobody reverts C: C drops out, then nothing reverted
    # A except C, so A only counts if B also reverted A.
    reverts = [rv("C", "A", 0), rv("A", "B", 1), rv("B", "A", 2)]
    users, war = war_reverts(reverts)
    assert users == {"A", "B"}
    assert [r.user for r in war] == ["A", "B"]


# ---- find_war_start ---------------------------------------------------------------


def test_war_starts_at_the_third_revert_within_the_window() -> None:
    reverts = ping_pong(step=10)
    assert find_war_start(reverts[:2], CFG) is None
    assert find_war_start(reverts, CFG) == m(0)


def test_reverts_spread_beyond_the_window_are_not_a_war() -> None:
    reverts = ping_pong(step=31)  # 0, 31, 62 min: first-to-last > 60
    assert find_war_start(reverts, CFG) is None


def test_window_slides_to_a_later_burst() -> None:
    reverts = [rv("A", "B", 0), *ping_pong(start=200, n=3)]
    assert find_war_start(reverts, CFG) == m(200)


def test_window_edge_is_inclusive() -> None:
    assert find_war_start(ping_pong(step=30), CFG) == m(0)  # exactly 60 min


# ---- advance: lifecycle ---------------------------------------------------------


def test_war_starts_then_cools_down() -> None:
    reverts = ping_pong()  # 0, 10, 20 min

    war = advance(reverts, None, None, now=m(20), cfg=CFG)
    assert war is not None
    assert (war.status, war.revert_count, war.users) == ("ACTIVE", 3, ("A", "B"))
    assert (war.started_at, war.last_activity_at) == (m(0), m(20))

    # Still active 1h59 after the last revert...
    still = advance(reverts, war, None, now=m(20 + 119), cfg=CFG)
    assert still is not None and still.same_as(war)
    # ...cooled at 2h.
    cooled = advance(reverts, war, None, now=m(20 + 120), cfg=CFG)
    assert cooled is not None and cooled.status == "COOLED"
    assert cooled.last_activity_at == m(20)


def test_more_reverts_extend_an_active_war() -> None:
    war = advance(ping_pong(), None, None, now=m(20), cfg=CFG)
    assert war is not None
    reverts = ping_pong(n=5)  # two more: 30, 40 min
    later = advance(reverts, war, None, now=m(100), cfg=CFG)
    assert later is not None
    assert (later.status, later.revert_count, later.last_activity_at) == ("ACTIVE", 5, m(40))
    # A third user joining the war is added.
    joined = advance([*reverts, rv("C", "A", 50), rv("A", "C", 55)], later, None, m(60), CFG)
    assert joined is not None and joined.users == ("A", "B", "C")


def test_activity_keeps_war_from_cooling() -> None:
    war = advance(ping_pong(), None, None, now=m(20), cfg=CFG)
    reverts = [*ping_pong(), rv("A", "B", 130)]  # 110 min after the last one
    after = advance(reverts, war, None, now=m(20 + 125), cfg=CFG)
    assert after is not None and after.status == "ACTIVE"


def test_patrol_activity_does_not_keep_a_war_alive() -> None:
    war = advance(ping_pong(), None, None, now=m(20), cfg=CFG)
    reverts = [*ping_pong(), rv("P", "V", 100)]  # not between participants
    after = advance(reverts, war, None, now=m(20 + 120), cfg=CFG)
    assert after is not None and after.status == "COOLED"


def test_cooled_war_is_not_redetected_from_its_own_reverts() -> None:
    reverts = ping_pong()
    assert advance(reverts, None, last_cooled_at=m(20), now=m(140), cfg=CFG) is None
    # A fresh round after cooling starts a new war.
    fresh = [*reverts, *ping_pong(start=300)]
    war = advance(fresh, None, last_cooled_at=m(20), now=m(320), cfg=CFG)
    assert war is not None and war.started_at == m(300) and war.revert_count == 3


def test_war_found_late_is_new_and_already_cooled() -> None:
    war = advance(ping_pong(), None, None, now=m(500), cfg=CFG)
    assert war is not None and war.status == "COOLED"


def test_thresholds_come_from_config() -> None:
    strict = EditWarSettings(min_reverts=4)
    assert advance(ping_pong(), None, None, m(20), strict) is None
    assert advance(ping_pong(n=4), None, None, m(30), strict) is not None


def test_no_reverts_no_war() -> None:
    assert advance([], None, None, m(0), CFG) is None


# ---- database ---------------------------------------------------------------------

_db_rev = itertools.count(1_000_000)


def edit(user: str, minute: float, page_id: int = PAGE, **over: Any) -> Edit:
    base: dict[str, Any] = {
        "event_id": f"e{next(_db_rev)}",
        "rev_id": next(_db_rev),
        "page_id": page_id,
        "page_title": "Contested page",
        "ts": m(minute),
        "user_name": user,
        "user_is_anon": False,
        "user_is_bot": False,
        "is_minor": False,
        "new_len": 1000,
        "byte_delta": 10,
    }
    base.update(over)
    return Edit(**base)


class Page:
    """Builds a page history in which users revert each other's last edit."""

    def __init__(self, engine: Engine, page_id: int = PAGE) -> None:
        self.engine = engine
        self.page_id = page_id
        self.last: Edit | None = None

    def add(self, e: Edit) -> Edit:
        with self.engine.begin() as conn:
            conn.execute(insert(EditRow).values(edit_to_row(e)))
        self.last = e
        return e

    def edit(self, user: str, minute: float) -> Edit:
        return self.add(edit(user, minute, self.page_id))

    def revert(self, user: str, minute: float) -> Edit:
        """``user`` undoes the page's latest edit."""
        assert self.last is not None
        target = self.last.rev_id
        return self.add(
            edit(
                user,
                minute,
                self.page_id,
                is_revert=True,
                revert_method="undo",
                reverted_rev_ids=[target],
                parent_rev_id=target,
            )
        )


@pytest.fixture
def wars_db(db: Engine) -> Engine:
    with db.begin() as conn:
        conn.execute(text("TRUNCATE edit_wars"))
    return db


@pytest.fixture
def published() -> list[EditWarEvent]:
    return []


@pytest.fixture
def detector(wars_db: Engine, published: list[EditWarEvent]) -> EditWarDetector:
    return EditWarDetector(wars_db, Settings(), published.extend)


def stored_rows(engine: Engine) -> list[Any]:
    table = EditWarRow.__table__
    with engine.connect() as conn:
        return list(conn.execute(select(table).order_by(table.c.id)).all())


def test_db_war_lifecycle(
    wars_db: Engine, detector: EditWarDetector, published: list[EditWarEvent]
) -> None:
    page = Page(wars_db)
    page.edit("A", 0)
    page.revert("B", 5)
    page.revert("A", 10)
    assert detector.run_once() == []  # two reverts: no war yet

    page.revert("B", 15)
    events = detector.run_once()
    assert [(e.change, e.status, e.revert_count, e.users) for e in events] == [
        ("new", "ACTIVE", 3, ["A", "B"])
    ]
    assert events[0].started_at == m(5) and events[0].last_activity_at == m(15)
    (row,) = stored_rows(wars_db)
    assert row.status == "ACTIVE"

    # Re-run on the same data: nothing changes, nothing is published.
    published.clear()
    assert detector.run_once() == []
    assert published == []

    page.revert("A", 20)
    (update,) = detector.run_once()
    assert (update.change, update.id, update.revert_count) == ("updated", events[0].id, 4)

    # Unrelated edits move event time forward; 2 h after the last revert it cools.
    page.edit("Someone", 20 + 119)
    assert detector.run_once() == []
    page.edit("Someone", 20 + 120)
    (cooled,) = detector.run_once()
    assert (cooled.change, cooled.status, cooled.id) == ("cooled", "COOLED", events[0].id)
    assert len(stored_rows(wars_db)) == 1

    # Cooled for good: running again does not resurrect it.
    assert detector.run_once() == []


def test_db_patrol_is_not_a_war(wars_db: Engine, detector: EditWarDetector) -> None:
    page = Page(wars_db)
    for i, patroller in enumerate(["P1", "P2", "P3"]):
        page.edit("Vandal", i * 10)
        page.revert(patroller, i * 10 + 1)
    assert detector.run_once() == []
    assert stored_rows(wars_db) == []


def test_db_wars_on_two_pages_are_separate(wars_db: Engine, detector: EditWarDetector) -> None:
    for page_id in (1, 2):
        page = Page(wars_db, page_id)
        page.edit("A", 0)
        page.revert("B", 1)
        page.revert("A", 2)
        page.revert("B", 3)
    events = detector.run_once()
    assert sorted(e.page_id for e in events) == [1, 2]


def test_db_publish_failure_rolls_back(wars_db: Engine) -> None:
    page = Page(wars_db)
    page.edit("A", 0)
    for i, user in enumerate(["B", "A", "B"]):
        page.revert(user, i + 1)

    def fail(_: Sequence[EditWarEvent]) -> None:
        raise TimeoutError("broker down")

    with pytest.raises(TimeoutError):
        EditWarDetector(wars_db, Settings(), fail).run_once()
    assert stored_rows(wars_db) == []  # not stored without being announced

    published: list[EditWarEvent] = []
    (event,) = EditWarDetector(wars_db, Settings(), published.extend).run_once()
    assert event.change == "new" and published == [event]


def test_db_detector_skips_while_another_run_holds_the_lock(
    wars_db: Engine, detector: EditWarDetector
) -> None:
    page = Page(wars_db)
    page.edit("A", 0)
    for i, user in enumerate(["B", "A", "B"]):
        page.revert(user, i + 1)
    with wars_db.connect() as other, other.begin():
        other.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": 0x57415253})
        assert detector.run_once() == []
    assert len(detector.run_once()) == 1


def test_db_unknown_reverted_author_is_not_counted(
    wars_db: Engine, detector: EditWarDetector
) -> None:
    # Reverts of revisions we never stored: nobody is known to be reverted.
    page = Page(wars_db)
    for i, user in enumerate(["B", "A", "B"]):
        page.add(edit(user, i, is_revert=True, revert_method="undo", reverted_rev_ids=[1 + i]))
    assert detector.run_once() == []


@pytest.fixture
def make_detector(wars_db: Engine) -> Callable[..., EditWarDetector]:
    return lambda **kw: EditWarDetector(wars_db, Settings(**kw), lambda _: None)


def test_db_config_thresholds(
    wars_db: Engine, make_detector: Callable[..., EditWarDetector]
) -> None:
    page = Page(wars_db)
    page.edit("A", 0)
    for i, user in enumerate(["B", "A", "B"]):
        page.revert(user, i + 1)
    assert make_detector(edit_war=EditWarSettings(min_reverts=4)).run_once() == []
    assert len(make_detector().run_once()) == 1


def test_state_equality_ignores_id() -> None:
    a = WarState(1, "t", ("A", "B"), 3, m(0), m(1), "ACTIVE", id=None)
    b = WarState(1, "t", ("A", "B"), 3, m(0), m(1), "ACTIVE", id=7)
    assert a.same_as(b)
