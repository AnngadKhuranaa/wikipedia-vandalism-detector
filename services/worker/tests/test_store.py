"""Idempotent writes against a real (migrated) TimescaleDB."""

from __future__ import annotations

from collections.abc import Callable

from sqlalchemy import Engine, text

from revert_core.models import Edit
from worker.store import EditStore, dedupe

CountRows = Callable[..., int]


def test_same_event_twice_gives_one_row(
    db: Engine, make_edit: Callable[..., Edit], count_rows: CountRows
) -> None:
    store = EditStore(db)
    edit = make_edit()

    first = store.upsert_edits([edit])
    second = store.upsert_edits([edit])

    assert (first.inserted, first.duplicates) == (1, 0)
    assert (second.inserted, second.duplicates) == (0, 1)
    assert count_rows(edit.rev_id) == 1


def test_duplicates_inside_one_batch(
    db: Engine, make_edit: Callable[..., Edit], count_rows: CountRows
) -> None:
    edit = make_edit()
    result = EditStore(db).upsert_edits([edit, edit, edit])
    assert (result.inserted, result.duplicates) == (1, 2)
    assert count_rows() == 1


def test_replayed_batch_only_inserts_new(
    db: Engine, make_edit: Callable[..., Edit], count_rows: CountRows
) -> None:
    store = EditStore(db)
    a, b, c = (make_edit(rev_id=r) for r in (101, 102, 103))
    store.upsert_edits([a, b])
    result = store.upsert_edits([a, b, c])  # e.g. redelivery overlapping new data
    assert (result.inserted, result.duplicates) == (1, 2)
    assert count_rows() == 3


def test_replay_does_not_overwrite_first_write(db: Engine, make_edit: Callable[..., Edit]) -> None:
    store = EditStore(db)
    store.upsert_edits([make_edit(comment="original")])
    store.upsert_edits([make_edit(comment="replayed")])
    with db.connect() as conn:
        comment = conn.execute(text("SELECT comment FROM edits")).scalar_one()
    assert comment == "original"


def test_stored_row_matches_edit(db: Engine, make_edit: Callable[..., Edit]) -> None:
    edit = make_edit(is_revert=True, revert_method="undo", reverted_rev_ids=[5, 9], user_name=None)
    EditStore(db).upsert_edits([edit])
    with db.connect() as conn:
        row = conn.execute(text("SELECT * FROM edits")).mappings().one()
    assert row["rev_id"] == edit.rev_id
    assert row["ts"] == edit.ts
    assert row["user_name"] is None
    assert row["reverted_rev_ids"] == [5, 9]
    assert row["revert_method"] == "undo"
    assert row["ingested_at"] is not None


def test_empty_batch_is_a_noop(db: Engine) -> None:
    assert EditStore(db).upsert_edits([]).inserted == 0


def test_dedupe_keeps_first_occurrence(make_edit: Callable[..., Edit]) -> None:
    a1, b, a2 = make_edit(rev_id=1, comment="x"), make_edit(rev_id=2), make_edit(rev_id=1)
    assert dedupe([a1, b, a2]) == [a1, b]
