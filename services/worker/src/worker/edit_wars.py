"""Edit-war detector (SPEC §9), run on a timer by the worker.

Rule: on one page, >= ``min_reverts`` revert edits involving the same
>= ``min_users`` users within ``window_minutes`` -> ACTIVE; no such revert for
``cooldown_minutes`` -> COOLED.

"Involving the same users" is read as users reverting *each other*: every
revert is an edge reverter -> author(s) of the reverted revisions, and only
users who are both a reverter and reverted count as war participants. That
separates a war (A reverts B, B reverts A, A reverts B) from patrolling (three
patrollers each revert the same vandal: three reverts, but nobody reverts the
patrollers back). Self-reverts are ignored.

Time is event time: "now" is the newest stored edit's timestamp (capped at the
wall clock). A worker that is catching up after an outage then judges wars by
when the reverts happened, not by when it read them, and does not cool every
war just because it was away for two hours.

The pure functions (``war_reverts``, ``find_war_start``, ``advance``) hold the
logic and are tested on synthetic sequences; ``EditWarDetector`` loads reverts,
writes ``edit_wars`` and publishes the changes.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import Connection, Engine, Row, insert, select, text, update

from revert_core.config import EditWarSettings, Settings
from revert_core.logging import get_logger
from revert_core.models import EditWarEvent, EditWarStatus
from revert_core.tables import EditWarRow
from worker import metrics
from worker.detectors import event_now, try_lock

log = get_logger(__name__)

# pg_try_advisory_xact_lock key: one detector run at a time across workers ("WARS").
LOCK_KEY = 0x57415253

Change = Literal["new", "updated", "cooled"]

WARS = EditWarRow.__table__


@dataclass(frozen=True)
class RevertEvent:
    """A revert edit and whom it reverted."""

    rev_id: int
    page_id: int
    page_title: str
    ts: datetime
    user: str
    # Authors of the reverted revisions (the range endpoints we store), minus
    # the reverter. Empty if those revisions are not in our data.
    reverted_users: frozenset[str]


@dataclass(frozen=True)
class WarState:
    page_id: int
    page_title: str
    users: tuple[str, ...]
    revert_count: int
    started_at: datetime
    last_activity_at: datetime
    status: EditWarStatus
    id: int | None = None

    def same_as(self, other: WarState) -> bool:
        """Equal apart from ``id`` (nothing to write or publish)."""
        return dataclasses.replace(self, id=None) == dataclasses.replace(other, id=None)


# ---- pure logic -------------------------------------------------------------------


def war_reverts(reverts: Iterable[RevertEvent]) -> tuple[frozenset[str], list[RevertEvent]]:
    """The war participants and the reverts between them.

    Keeps reverts whose reverter was reverted by someone and who reverted a
    participant, repeated until nothing changes (dropping a revert can remove a
    participant, which can drop another revert). The result is the largest set
    of reverts in which every participant both reverts and is reverted.
    """
    current = list(reverts)
    while True:
        reverters = {r.user for r in current}
        targets: set[str] = set()
        for r in current:
            targets |= r.reverted_users
        users = reverters & targets
        kept = [r for r in current if r.user in users and r.reverted_users & users]
        if len(kept) == len(current):
            return frozenset(users), kept
        current = kept


def find_war_start(reverts: Sequence[RevertEvent], cfg: EditWarSettings) -> datetime | None:
    """Time of the first revert of the earliest window that qualifies as a war.

    ``reverts`` must be one page's reverts sorted by time. Checking only the
    windows that end at a revert is enough: adding reverts to a window never
    removes participants, so if any window qualifies, the window that ends at
    its last revert does too.
    """
    window = timedelta(minutes=cfg.window_minutes)
    lo = 0
    for hi, last in enumerate(reverts):
        while last.ts - reverts[lo].ts > window:
            lo += 1
        if hi - lo + 1 < cfg.min_reverts:
            continue
        users, war = war_reverts(reverts[lo : hi + 1])
        if len(war) >= cfg.min_reverts and len(users) >= cfg.min_users:
            return war[0].ts
    return None


def advance(
    reverts: Sequence[RevertEvent],
    active: WarState | None,
    last_cooled_at: datetime | None,
    now: datetime,
    cfg: EditWarSettings,
) -> WarState | None:
    """A page's war state after looking at its reverts (sorted by time).

    - No active war: start one if a window qualifies, using only reverts after
      the page's last cooled war (so a cooled war is never re-detected from
      its own reverts). None if there is no war.
    - Active war: recount the participants and reverts since it started, so a
      re-run on the same data gives the same answer.
    - Either way, COOLED once ``now`` is ``cooldown_minutes`` past the last
      war revert. A war found late (worker catching up) may be new and COOLED.
    """
    if active is None:
        if last_cooled_at is not None:
            reverts = [r for r in reverts if r.ts > last_cooled_at]
        started = find_war_start(reverts, cfg)
        if started is None:
            return None
        state = WarState(
            page_id=reverts[0].page_id,
            page_title=reverts[0].page_title,
            users=(),
            revert_count=0,
            started_at=started,
            last_activity_at=started,
            status="ACTIVE",
        )
    else:
        state = active

    users, war = war_reverts(r for r in reverts if r.ts >= state.started_at)
    if war:
        state = dataclasses.replace(
            state,
            page_title=war[-1].page_title,
            users=tuple(sorted(users | set(state.users))),
            # max(): never shrink because older reverts were not loaded.
            revert_count=max(len(war), state.revert_count),
            last_activity_at=max(war[-1].ts, state.last_activity_at),
        )
    if now - state.last_activity_at >= timedelta(minutes=cfg.cooldown_minutes):
        state = dataclasses.replace(state, status="COOLED")
    return state


def change_kind(before: WarState | None, after: WarState) -> Change:
    if before is None:
        return "new"
    if before.status == "ACTIVE" and after.status == "COOLED":
        return "cooled"
    return "updated"


# ---- database -----------------------------------------------------------------------

# Recent reverts (and every revert of an active war since it started), with the
# authors of the reverted range endpoints. reverted_rev_ids are on the same
# page and older than the revert; both conditions let the (page_id, ts) index
# do the lookup.
REVERTS_SQL = text(
    """
    SELECT r.rev_id, r.page_id, r.page_title, r.ts, r.user_name,
           coalesce(
               array_agg(DISTINCT t.user_name)
                   FILTER (WHERE t.user_name IS NOT NULL AND t.user_name <> r.user_name),
               CAST('{}' AS text[])
           ) AS reverted_users
    FROM edits r
    LEFT JOIN edits t
           ON t.page_id = r.page_id
          AND t.ts <= r.ts
          AND t.rev_id = ANY(r.reverted_rev_ids)
    WHERE r.is_revert
      AND r.user_name IS NOT NULL
      AND r.ts <= :now
      AND (r.ts >= :since
           OR (r.page_id = ANY(CAST(:active_pages AS bigint[]))
               AND r.ts >= CAST(:active_since AS timestamptz)))
    GROUP BY r.rev_id, r.ts, r.page_id, r.page_title, r.user_name
    ORDER BY r.page_id, r.ts, r.rev_id
    """
)

LAST_COOLED_SQL = text(
    """
    SELECT page_id, max(last_activity_at)
    FROM edit_wars
    WHERE status = 'COOLED' AND page_id = ANY(CAST(:pages AS bigint[]))
    GROUP BY page_id
    """
)


def _row_to_state(row: Row[Any]) -> WarState:
    return WarState(
        id=row.id,
        page_id=row.page_id,
        page_title=row.page_title,
        users=tuple(row.users),
        revert_count=row.revert_count,
        started_at=row.started_at,
        last_activity_at=row.last_activity_at,
        status="COOLED" if row.status == "COOLED" else "ACTIVE",
    )


def to_event(state: WarState, change: Change) -> EditWarEvent:
    if state.id is None:
        raise ValueError("edit war has no id yet (not written)")
    return EditWarEvent(
        change=change,
        id=state.id,
        page_id=state.page_id,
        page_title=state.page_title,
        users=list(state.users),
        revert_count=state.revert_count,
        started_at=state.started_at,
        last_activity_at=state.last_activity_at,
        status=state.status,
    )


def _wall_now() -> datetime:
    return datetime.now(UTC)


class EditWarDetector:
    """One run = load -> advance every page -> write -> publish -> commit.

    Everything happens in one transaction and the publish comes before the
    commit: if publishing fails the writes roll back and the next run redoes
    them, so a change is never stored without being announced. (A commit that
    fails after publishing means a repeat announcement, which consumers absorb
    because events are full snapshots.)
    """

    name = "edit_wars"

    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        publish: Callable[[Sequence[EditWarEvent]], None],
        wall_clock: Callable[[], datetime] = _wall_now,
    ) -> None:
        self.engine = engine
        self.cfg = settings.edit_war
        self.publish = publish
        self.wall_clock = wall_clock

    def run_once(self) -> list[EditWarEvent]:
        with self.engine.begin() as conn:
            if not try_lock(conn, LOCK_KEY):
                log.debug("edit-war detector already running elsewhere; skipping")
                return []
            now = event_now(conn, self.wall_clock())
            if now is None:
                return []
            events = self._detect(conn, now)
            if events:
                self.publish(events)
            active = conn.execute(select(EditWarRow.id).where(EditWarRow.status == "ACTIVE")).all()
        metrics.EDIT_WARS_ACTIVE.set(len(active))
        return events

    def _detect(self, conn: Connection, now: datetime) -> list[EditWarEvent]:
        active = {
            row.page_id: _row_to_state(row)
            for row in conn.execute(select(WARS).where(WARS.c.status == "ACTIVE"))
        }
        since = now - timedelta(minutes=self.cfg.window_minutes + self.cfg.cooldown_minutes)
        active_since = min((w.started_at for w in active.values()), default=None)
        by_page: dict[int, list[RevertEvent]] = defaultdict(list)
        for row in conn.execute(
            REVERTS_SQL,
            {
                "now": now,
                "since": since,
                "active_pages": list(active),
                "active_since": active_since,
            },
        ):
            by_page[row.page_id].append(
                RevertEvent(
                    rev_id=row.rev_id,
                    page_id=row.page_id,
                    page_title=row.page_title,
                    ts=row.ts,
                    user=row.user_name,
                    reverted_users=frozenset(row.reverted_users),
                )
            )
        candidates = [p for p in by_page if p not in active]
        last_cooled: dict[int, datetime] = (
            {p: ts for p, ts in conn.execute(LAST_COOLED_SQL, {"pages": candidates})}
            if candidates
            else {}
        )

        events: list[EditWarEvent] = []
        for page_id in sorted(set(by_page) | set(active)):
            before = active.get(page_id)
            after = advance(
                by_page.get(page_id, []), before, last_cooled.get(page_id), now, self.cfg
            )
            if after is None or (before is not None and after.same_as(before)):
                continue
            after = self._write(conn, after)
            events.append(to_event(after, change_kind(before, after)))
        return events

    @staticmethod
    def _write(conn: Connection, state: WarState) -> WarState:
        values = {
            "page_id": state.page_id,
            "page_title": state.page_title,
            "users": list(state.users),
            "revert_count": state.revert_count,
            "started_at": state.started_at,
            "last_activity_at": state.last_activity_at,
            "status": state.status,
        }
        if state.id is None:
            new_id = conn.execute(insert(EditWarRow).values(values).returning(EditWarRow.id))
            return dataclasses.replace(state, id=new_id.scalar_one())
        conn.execute(update(EditWarRow).where(EditWarRow.id == state.id).values(values))
        return state
