"""Labeler database access: candidates, auto labels, training examples.

Idempotent by rev_id: labels use the partial unique index on AUTO_REVERT
labels, training_examples its primary key, both ``ON CONFLICT DO NOTHING``.
A batch's labels and training examples are written in one transaction, so a
crash never leaves a label without its example (or the other way round).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine, select, text
from sqlalchemy.dialects.postgresql import insert

from revert_core.features import FEATURE_VERSION
from revert_core.labels import AutoLabel
from revert_core.tables import EditRow, LabelRow, LabelSkipRow, ScoreRow, TrainingExampleRow

# Edits past the horizon without an auto label, oldest first, keyset-paginated.
# reverted_at: earliest revert in OUR data whose reverted range covers the edit
# (range test as in revert_core.rolling: rev ids are page-local in order).
_CANDIDATES_SQL = text(
    """
    SELECT e.rev_id, e.ts,
      (SELECT min(r.ts) FROM edits r
        WHERE r.page_id = e.page_id AND r.is_revert
          AND r.rev_id > e.rev_id AND r.ts >= e.ts
          AND e.rev_id BETWEEN r.reverted_rev_ids[1]
                           AND r.reverted_rev_ids[cardinality(r.reverted_rev_ids)]
      ) AS reverted_at
    FROM edits e
    WHERE e.ts <= :cutoff
      AND (e.ts, e.rev_id) > (:after_ts, :after_rev)
      AND NOT EXISTS (SELECT 1 FROM labels l
                      WHERE l.rev_id = e.rev_id AND l.source = 'AUTO_REVERT')
      AND NOT EXISTS (SELECT 1 FROM label_skips k WHERE k.rev_id = e.rev_id)
    ORDER BY e.ts, e.rev_id
    LIMIT :limit
    """
)

_BACKLOG_SQL = text(
    """
    SELECT count(*) FROM edits e
    WHERE e.ts <= :cutoff
      AND NOT EXISTS (SELECT 1 FROM labels l
                      WHERE l.rev_id = e.rev_id AND l.source = 'AUTO_REVERT')
      AND NOT EXISTS (SELECT 1 FROM label_skips k WHERE k.rev_id = e.rev_id)
    """
)

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)  # keyset start: before any edit

_EDIT_COLUMNS = (
    "rev_id",
    "ts",
    "page_id",
    "page_title",
    "user_name",
    "user_is_anon",
    "user_is_bot",
    "is_minor",
    "comment",
    "old_len",
    "new_len",
    "byte_delta",
    "parent_rev_id",
    "is_revert",
    "revert_method",
    "reverted_rev_ids",
)


@dataclass(frozen=True)
class Candidate:
    rev_id: int
    ts: datetime
    reverted_at: datetime | None


@dataclass(frozen=True)
class Decision:
    rev_id: int
    ts: datetime
    label: AutoLabel
    tags: list[str]
    reverted_at: datetime | None


@dataclass(frozen=True)
class WriteResult:
    labels: dict[int, AutoLabel]  # newly written labels (replays write nothing)
    examples: int  # new training_examples rows
    without_features: int  # labelled, but no stored features -> not copied
    skipped: int  # new label_skips rows


class LabelStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def candidates(
        self, cutoff: datetime, after: tuple[datetime, int] | None, limit: int
    ) -> list[Candidate]:
        after_ts, after_rev = after or (_EPOCH, 0)
        with self.engine.connect() as conn:
            rows = conn.execute(
                _CANDIDATES_SQL,
                {"cutoff": cutoff, "after_ts": after_ts, "after_rev": after_rev, "limit": limit},
            ).all()
        return [Candidate(int(r.rev_id), r.ts, r.reverted_at) for r in rows]

    def backlog(self, cutoff: datetime) -> int:
        with self.engine.connect() as conn:
            return int(conn.execute(_BACKLOG_SQL, {"cutoff": cutoff}).scalar_one())

    def write(
        self, decisions: Sequence[Decision], missing: Sequence[int], reason: str = "missing"
    ) -> WriteResult:
        by_rev = {d.rev_id: d for d in decisions}
        labels: dict[int, AutoLabel] = {}
        examples = without_features = skipped = 0
        with self.engine.begin() as conn:
            if missing:
                skipped = len(
                    conn.execute(
                        insert(LabelSkipRow)
                        .values([{"rev_id": r, "reason": reason} for r in missing])
                        .on_conflict_do_nothing(index_elements=["rev_id"])
                        .returning(LabelSkipRow.rev_id)
                    ).all()
                )
            if not by_rev:
                return WriteResult({}, 0, 0, skipped)

            inserted = conn.execute(
                insert(LabelRow)
                .values(
                    [
                        {"rev_id": d.rev_id, "source": "AUTO_REVERT", "label": d.label}
                        for d in by_rev.values()
                    ]
                )
                .on_conflict_do_nothing(
                    index_elements=["rev_id"], index_where=text("source = 'AUTO_REVERT'")
                )
                .returning(LabelRow.rev_id)
            ).all()
            labels = {int(r.rev_id): by_rev[int(r.rev_id)].label for r in inserted}

            rows = self._example_rows(conn, by_rev)
            without_features = len(by_rev) - len(rows)
            if rows:
                examples = len(
                    conn.execute(
                        insert(TrainingExampleRow)
                        .values(rows)
                        .on_conflict_do_nothing(index_elements=["rev_id"])
                        .returning(TrainingExampleRow.rev_id)
                    ).all()
                )
        return WriteResult(labels, examples, without_features, skipped)

    @staticmethod
    def _example_rows(conn: Any, by_rev: dict[int, Decision]) -> list[dict[str, Any]]:
        """Edit + earliest stored feature snapshot for each decision (None if unscored)."""
        ids = list(by_rev)
        lo = min(d.ts for d in by_rev.values())
        hi = max(d.ts for d in by_rev.values())
        edits = conn.execute(
            select(*(getattr(EditRow, c) for c in _EDIT_COLUMNS)).where(
                EditRow.rev_id.in_(ids), EditRow.ts.between(lo, hi)
            )
        ).all()
        # Earliest scoring = the point-in-time snapshot the live scorer used.
        scores = conn.execute(
            select(ScoreRow.rev_id, ScoreRow.features, ScoreRow.model_version)
            .where(
                ScoreRow.rev_id.in_(ids),
                ScoreRow.ts.between(lo, hi),  # lets Timescale skip chunks
                ScoreRow.features.is_not(None),
            )
            .order_by(ScoreRow.rev_id, ScoreRow.scored_at, ScoreRow.model_version)
        ).all()
        snapshot: dict[int, Any] = {}
        for s in scores:
            snapshot.setdefault(int(s.rev_id), s)
        rows: list[dict[str, Any]] = []
        for e in edits:
            score = snapshot.get(int(e.rev_id))
            if score is None:
                continue
            d = by_rev[int(e.rev_id)]
            rows.append(
                {
                    **{c: getattr(e, c) for c in _EDIT_COLUMNS},
                    "tags": d.tags,
                    "features": score.features,
                    # The worker stores no version with the snapshot; features are
                    # at most a few days old here, so it is the current version.
                    "feature_version": FEATURE_VERSION,
                    "features_model_version": score.model_version,
                    "label": d.label,
                    "reverted_at": d.reverted_at,
                }
            )
        return rows
