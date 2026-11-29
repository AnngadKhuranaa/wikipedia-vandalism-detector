"""Rolling-window Stage 1 features: one definition, two backends.

Definition (point in time). For a target edit ``b``, an edit ``e`` is *prior*
within window ``w`` when::

    e.rev_id < b.rev_id  AND  b.ts - w <= e.ts <= b.ts

- ``page_edits_short`` / ``page_edits_long``: prior edits on ``b``'s page within
  the short / long page window.
- ``user_edits_recent``: prior edits by ``b``'s user within the user window.
- ``user_previously_reverted``: some edit ``u`` by ``b``'s user, prior within the
  lookback window, lies in the reverted range of a revert ``r`` on the same page
  that ``r.ts >= u.ts`` and ``r`` itself is before ``b`` (``r.rev_id < b.rev_id``,
  ``r.ts <= b.ts``). Only reverts in *our* data count, so this is a lower bound.

Why "before ``b``" uses ``rev_id`` rather than only ``ts``: rev ids are assigned
in save order, so they break same-second ties, exclude ``b`` itself, and make
the features ignore anything saved *after* ``b``. Re-scoring an edit later (a
replay, or building training data from history) therefore sees the same
inputs as live scoring did, apart from earlier edits that had not arrived yet.

A hidden user (``user_name`` is None) has no user features (0 / False).

Backends:
- ``fetch_rolling_counts``: one batched SQL query against ``edits`` (worker).
- ``HistoryIndex``: in-memory, for building training sets from history.
A parity test runs both on the same data.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from sqlalchemy import Connection, text

from revert_core.config import ScoringSettings
from revert_core.features import RollingCounts


class RollingKey(Protocol):
    """What identifies the edit whose rolling features are computed."""

    @property
    def rev_id(self) -> int: ...
    @property
    def ts(self) -> datetime: ...
    @property
    def page_id(self) -> int: ...
    @property
    def user_name(self) -> str | None: ...


class HistoryEdit(RollingKey, Protocol):
    """A past edit, as needed to compute rolling features of later edits."""

    @property
    def is_revert(self) -> bool: ...
    @property
    def reverted_rev_ids(self) -> list[int] | None: ...


@dataclass(frozen=True)
class RollingWindows:
    page_short: timedelta
    page_long: timedelta
    user_recent: timedelta
    user_reverted_lookback: timedelta

    @classmethod
    def from_settings(cls, s: ScoringSettings) -> RollingWindows:
        return cls(
            page_short=timedelta(minutes=s.page_edits_short_window_minutes),
            page_long=timedelta(hours=s.page_edits_long_window_hours),
            user_recent=timedelta(hours=s.user_edits_window_hours),
            user_reverted_lookback=timedelta(days=s.user_reverted_lookback_days),
        )


# ---- SQL backend (worker) -------------------------------------------------------

# reverted_rev_ids is stored sorted as [oldest] or [oldest, newest] (ingestor),
# and rev ids are page-local in order, so "u was reverted by r" is a range test.
_ROLLING_SQL = text(
    """
    SELECT b.rev_id,
      (SELECT count(*) FROM edits e
        WHERE e.page_id = b.page_id AND e.rev_id < b.rev_id
          AND e.ts BETWEEN b.ts - CAST(:page_short AS interval) AND b.ts) AS page_edits_short,
      (SELECT count(*) FROM edits e
        WHERE e.page_id = b.page_id AND e.rev_id < b.rev_id
          AND e.ts BETWEEN b.ts - CAST(:page_long AS interval) AND b.ts) AS page_edits_long,
      (SELECT count(*) FROM edits e
        WHERE e.user_name = b.user_name AND e.rev_id < b.rev_id
          AND e.ts BETWEEN b.ts - CAST(:user_recent AS interval) AND b.ts) AS user_edits_recent,
      EXISTS (
        SELECT 1 FROM edits u
        JOIN edits r
          ON r.page_id = u.page_id AND r.is_revert
         AND r.rev_id < b.rev_id AND r.ts BETWEEN u.ts AND b.ts
         AND u.rev_id BETWEEN r.reverted_rev_ids[1]
                          AND r.reverted_rev_ids[cardinality(r.reverted_rev_ids)]
        WHERE u.user_name = b.user_name AND u.rev_id < b.rev_id
          AND u.ts BETWEEN b.ts - CAST(:lookback AS interval) AND b.ts
      ) AS user_previously_reverted
    FROM unnest(CAST(:rev_ids AS bigint[]), CAST(:ts AS timestamptz[]),
                CAST(:page_ids AS bigint[]), CAST(:user_names AS text[]))
         AS b(rev_id, ts, page_id, user_name)
    """
)


def fetch_rolling_counts(
    conn: Connection, edits: Sequence[RollingKey], windows: RollingWindows
) -> dict[int, RollingCounts]:
    """Rolling counts for a batch of edits in one round trip, keyed by rev_id."""
    if not edits:
        return {}
    rows = conn.execute(
        _ROLLING_SQL,
        {
            "page_short": windows.page_short,
            "page_long": windows.page_long,
            "user_recent": windows.user_recent,
            "lookback": windows.user_reverted_lookback,
            "rev_ids": [e.rev_id for e in edits],
            "ts": [e.ts for e in edits],
            "page_ids": [e.page_id for e in edits],
            "user_names": [e.user_name for e in edits],
        },
    ).all()
    return {
        int(row.rev_id): RollingCounts(
            page_edits_short=int(row.page_edits_short),
            page_edits_long=int(row.page_edits_long),
            user_edits_recent=int(row.user_edits_recent),
            user_previously_reverted=bool(row.user_previously_reverted),
        )
        for row in rows
    }


# ---- in-memory backend (training) -------------------------------------------------


class _Series:
    """Edits of one page or one user, sorted by ts, for window counts."""

    def __init__(self, items: list[tuple[datetime, int]]) -> None:
        items.sort()
        self.ts = [t for t, _ in items]
        self.rev = [r for _, r in items]
        # Rev ids are assigned in save order, so they nearly always ascend with ts.
        # Then the rev_id filter is a bisect too: O(log n) instead of O(window)
        # (hot pages and bots have thousands of edits per window).
        self._rev_sorted = all(a < b for a, b in zip(self.rev, self.rev[1:], strict=False))

    def prior(self, key: RollingKey, window: timedelta) -> range:
        """Indices with ts in [key.ts - window, key.ts] (rev_id not yet filtered)."""
        return range(bisect_left(self.ts, key.ts - window), bisect_right(self.ts, key.ts))

    def count_prior(self, key: RollingKey, window: timedelta) -> int:
        idx = self.prior(key, window)
        if self._rev_sorted:
            return bisect_left(self.rev, key.rev_id, idx.start, idx.stop) - idx.start
        return sum(1 for i in idx if self.rev[i] < key.rev_id)


class HistoryIndex:
    """Rolling counts computed from a list of past edits, same semantics as SQL."""

    def __init__(self, history: Iterable[HistoryEdit], windows: RollingWindows) -> None:
        self.windows = windows
        page_items: dict[int, list[tuple[datetime, int]]] = defaultdict(list)
        user_items: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
        page_ts_by_rev: dict[int, dict[int, datetime]] = defaultdict(dict)
        # (page_id, revert rev_id, revert ts, oldest reverted, newest reverted)
        reverts: list[tuple[int, int, datetime, int, int]] = []
        for e in history:
            page_items[e.page_id].append((e.ts, e.rev_id))
            page_ts_by_rev[e.page_id][e.rev_id] = e.ts
            if e.user_name is not None:
                user_items[e.user_name].append((e.ts, e.rev_id))
            if e.is_revert and e.reverted_rev_ids:
                ids = e.reverted_rev_ids  # sorted, like the SQL backend assumes
                reverts.append((e.page_id, e.rev_id, e.ts, ids[0], ids[-1]))
        self._pages = {p: _Series(items) for p, items in page_items.items()}
        self._users = {u: _Series(items) for u, items in user_items.items()}

        # rev_id of a reverted edit -> (rev_id, ts) of each revert covering it.
        self._reverted_by: dict[int, list[tuple[int, datetime]]] = defaultdict(list)
        page_revs: dict[int, list[int]] = {}
        for page_id, r_rev, r_ts, lo, hi in reverts:
            on_page = page_ts_by_rev[page_id]
            revs = page_revs.get(page_id) or page_revs.setdefault(page_id, sorted(on_page))
            for rev in revs[bisect_left(revs, lo) : bisect_right(revs, hi)]:
                if r_ts >= on_page[rev]:
                    self._reverted_by[rev].append((r_rev, r_ts))

    def counts_for(self, key: RollingKey) -> RollingCounts:
        w = self.windows
        page = self._pages.get(key.page_id)
        user = self._users.get(key.user_name) if key.user_name is not None else None
        return RollingCounts(
            page_edits_short=page.count_prior(key, w.page_short) if page else 0,
            page_edits_long=page.count_prior(key, w.page_long) if page else 0,
            user_edits_recent=user.count_prior(key, w.user_recent) if user else 0,
            user_previously_reverted=self._user_reverted(user, key) if user else False,
        )

    def _user_reverted(self, user: _Series, key: RollingKey) -> bool:
        for i in user.prior(key, self.windows.user_reverted_lookback):
            if user.rev[i] >= key.rev_id:
                continue
            for r_rev, r_ts in self._reverted_by.get(user.rev[i], ()):
                if r_rev < key.rev_id and r_ts <= key.ts:
                    return True
        return False
