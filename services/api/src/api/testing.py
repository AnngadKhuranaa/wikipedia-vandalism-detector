"""Test doubles and data builders for API tests (imported by services/api/tests).

Lives in the package so test modules can import it (pytest runs with
``--import-mode=importlib``, where test directories are not importable).
Nothing in the request path imports it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, text

from api.diffs import DiffUnavailableError

# Recent enough for wall-clock windows (analytics), aligned to the hour.
T0 = (datetime.now(UTC) - timedelta(days=2)).replace(minute=0, second=0, microsecond=0)
TARGETS = {
    "ingestor": "http://ingestor/metrics",
    "worker": "http://worker/metrics",
    "labeler": "http://labeler/metrics",
}


@dataclass
class FakeDiffs:
    calls: list[tuple[int, int]] = field(default_factory=list)
    error: str | None = None

    async def diff_html(self, from_rev: int, to_rev: int) -> str:
        self.calls.append((from_rev, to_rev))
        if self.error:
            raise DiffUnavailableError(self.error)
        return f'<table class="diff"><tbody><tr><td>{from_rev}..{to_rev}</td></tr></tbody></table>'

    async def close(self) -> None:
        pass


@dataclass
class FakeMetrics:
    """URL -> exposition text, or an exception to raise."""

    bodies: dict[str, str | Exception] = field(default_factory=dict)

    async def __call__(self, url: str) -> str:
        body = self.bodies.get(url, ConnectionError("connection refused"))
        if isinstance(body, Exception):
            raise body
        return body


# ---- data -----------------------------------------------------------------------------

_rev = itertools.count(10_000)


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


@dataclass
class Data:
    engine: Engine

    def edit(self, minute: float, **over: Any) -> int:
        rev = over.pop("rev_id", None) or next(_rev)
        row: dict[str, Any] = {
            "rev_id": rev,
            "parent_rev_id": rev - 1,
            "ts": at(minute),
            "page_id": 1,
            "page_title": "Example page",
            "user_name": f"User{rev}",
            "user_is_anon": False,
            "user_is_bot": False,
            "is_minor": False,
            "comment": "copyedit",
            "old_len": 1000,
            "new_len": 1010,
            "byte_delta": 10,
            "is_revert": False,
            "reverted_rev_ids": None,
            "revert_method": None,
            "user_edit_count": 100,
        }
        row.update(over)
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    f"INSERT INTO edits ({', '.join(row)}) "  # noqa: S608 - test helper
                    f"VALUES ({', '.join(':' + k for k in row)})"
                ),
                row,
            )
        return rev

    def score(
        self,
        rev_id: int,
        score: float,
        flagged: bool | None = None,
        version: str = "rules-v0",
        scored_minute: float = 0,
    ) -> None:
        with self.engine.begin() as conn:
            ts = conn.execute(
                text("SELECT ts FROM edits WHERE rev_id = :r"), {"r": rev_id}
            ).scalar_one()
            conn.execute(
                text(
                    """
                    INSERT INTO scores (rev_id, model_version, ts, stage1_score, final_score,
                                        flagged, top_features, features, scored_at)
                    VALUES (:r, :v, :ts, :s, :s, :f, CAST(:tf AS jsonb), CAST(:feat AS jsonb),
                            :scored_at)
                    """
                ),
                {
                    "r": rev_id,
                    "v": version,
                    "ts": ts,
                    "s": score,
                    "f": score >= 0.5 if flagged is None else flagged,
                    "tf": '[{"feature": "user_is_anon", "value": 1, "contribution": 0.3}]',
                    "feat": '{"user_is_anon": 1}',
                    "scored_at": T0 + timedelta(minutes=scored_minute),
                },
            )

    def label(self, rev_id: int, label: str, reviewer_id: int | None = None) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO labels (rev_id, source, label, reviewer_id)"
                    " VALUES (:r, :s, :l, :i)"
                ),
                {
                    "r": rev_id,
                    "s": "REVIEWER" if reviewer_id else "AUTO_REVERT",
                    "l": label,
                    "i": reviewer_id,
                },
            )

    def refresh_aggregates(self) -> None:
        """The aggregates' real-time part only covers buckets after their last
        refresh; refresh explicitly so tests do not depend on policy jobs."""
        with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            for name in ("edits_hourly", "flags_hourly", "page_edits_15m"):
                conn.execute(
                    text(f"CALL refresh_continuous_aggregate('{name}', :a, :b)"),
                    {"a": T0 - timedelta(days=8), "b": datetime.now(UTC)},
                )
