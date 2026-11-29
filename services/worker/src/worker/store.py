"""Idempotent batch writes to ``edits``.

Delivery from edits.raw is at-least-once (ingestor replays after a crash, the
worker re-reads uncommitted offsets after a crash or rebalance), so every write
must be safe to repeat. ``ON CONFLICT (rev_id, ts) DO NOTHING`` makes a replayed
edit a no-op: a revision is an immutable fact, so the first write is already
correct and there is nothing to update.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import Engine
from sqlalchemy.dialects.postgresql import insert

from revert_core.models import Edit
from revert_core.tables import EditRow
from worker.parsing import edit_to_row


@dataclass(frozen=True)
class WriteResult:
    inserted: int
    duplicates: int


def dedupe(edits: Sequence[Edit]) -> list[Edit]:
    """Drop repeats of the same (rev_id, ts) inside one batch, keeping the first."""
    seen: set[tuple[int, object]] = set()
    out: list[Edit] = []
    for edit in edits:
        key = (edit.rev_id, edit.ts)
        if key not in seen:
            seen.add(key)
            out.append(edit)
    return out


class EditWriter(Protocol):
    def upsert_edits(self, edits: Sequence[Edit]) -> WriteResult: ...


class EditStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def upsert_edits(self, edits: Sequence[Edit]) -> WriteResult:
        """Insert a batch in one transaction; existing rev_ids are left untouched."""
        if not edits:
            return WriteResult(0, 0)
        unique = dedupe(edits)
        stmt = (
            insert(EditRow)
            .values([edit_to_row(e) for e in unique])
            .on_conflict_do_nothing(index_elements=["rev_id", "ts"])
            .returning(EditRow.rev_id)
        )
        with self.engine.begin() as conn:
            inserted = len(conn.execute(stmt).all())
        return WriteResult(inserted=inserted, duplicates=len(edits) - inserted)
