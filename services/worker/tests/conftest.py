"""Worker fixtures. ``db_engine`` (migrated throwaway database) is in the root conftest."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest
from aiokafka.structs import TopicPartition
from sqlalchemy import Engine, func, select, text

from revert_core.models import Edit
from revert_core.tables import EditRow

TOPIC = "edits.raw"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# ---- messages -----------------------------------------------------------------


def edit_kwargs(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "event_id": "6ee7135c-1f80-43fe-8bcb-9e54aae8948a",
        "rev_id": 1388679453,
        "parent_rev_id": 1388679116,
        "page_id": 262766,
        "page_title": "Paramount leader",
        "ts": datetime(2026, 11, 29, 11, 33, 59, tzinfo=UTC),
        "user_name": "ExampleEditor",
        "user_id": 50634332,
        "user_is_anon": False,
        "user_is_bot": False,
        "user_edit_count": 16628,
        "user_registration_ts": datetime(2025, 11, 8, 21, 21, 56, tzinfo=UTC),
        "is_minor": True,
        "comment": "/* List of paramount leaders */",
        "old_len": 41485,
        "new_len": 41750,
        "byte_delta": 265,
    }
    base.update(over)
    return base


@pytest.fixture
def make_edit() -> Callable[..., Edit]:
    def make(**over: Any) -> Edit:
        return Edit(**edit_kwargs(**over))

    return make


@dataclass
class FakeRecord:
    topic: str
    partition: int
    offset: int
    timestamp: int
    value: bytes | None


def record(edit: Edit | bytes | None, offset: int, partition: int = 0) -> FakeRecord:
    value = edit.model_dump_json().encode() if isinstance(edit, Edit) else edit
    return FakeRecord(TOPIC, partition, offset, int(datetime.now(UTC).timestamp() * 1000), value)


def batch_of(*records: FakeRecord) -> dict[TopicPartition, list[FakeRecord]]:
    out: dict[TopicPartition, list[FakeRecord]] = {}
    for r in records:
        out.setdefault(TopicPartition(r.topic, r.partition), []).append(r)
    return out


@dataclass
class FakeConsumer:
    """Replays scripted batches; records commits and seeks."""

    batches: list[dict[TopicPartition, list[FakeRecord]]] = field(default_factory=list)
    committed: dict[TopicPartition, int] = field(default_factory=dict)
    commits: int = 0
    seeks: list[tuple[TopicPartition, int]] = field(default_factory=list)
    commit_error: Exception | None = None
    highwaters: dict[TopicPartition, int] = field(default_factory=dict)
    positions: dict[TopicPartition, int] = field(default_factory=dict)
    on_empty: Callable[[], None] | None = None

    async def getmany(
        self, *partitions: Any, timeout_ms: int = 0, max_records: int | None = None
    ) -> dict[Any, list[Any]]:
        if self.batches:
            return dict(self.batches.pop(0))
        if self.on_empty:
            self.on_empty()
        return {}

    async def commit(self, offsets: dict[Any, int]) -> None:
        if self.commit_error is not None:
            raise self.commit_error
        self.commits += 1
        self.committed.update(offsets)

    def seek(self, partition: Any, offset: int) -> None:
        self.seeks.append((partition, offset))

    def assignment(self) -> set[Any]:
        return set(self.highwaters)

    def highwater(self, partition: Any) -> int | None:
        return self.highwaters.get(partition)

    async def position(self, partition: Any) -> int:
        return self.positions[partition]


# ---- database -----------------------------------------------------------------


@pytest.fixture
def db(db_engine: Engine) -> Engine:
    """A migrated database with empty ``edits`` and ``scores`` tables."""
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE edits, scores"))
    return db_engine


def count_rows(engine: Engine, rev_id: int | None = None) -> int:
    stmt = select(func.count()).select_from(EditRow)
    if rev_id is not None:
        stmt = stmt.where(EditRow.rev_id == rev_id)
    with engine.connect() as conn:
        return int(conn.execute(stmt).scalar_one())


@pytest.fixture(name="count_rows")
def count_rows_fixture(db: Engine) -> Callable[..., int]:
    return lambda rev_id=None: count_rows(db, rev_id)


@pytest.fixture(name="record")
def record_fixture() -> Callable[..., FakeRecord]:
    return record


@pytest.fixture(name="batch_of")
def batch_of_fixture() -> Callable[..., dict[TopicPartition, list[FakeRecord]]]:
    return batch_of


@pytest.fixture
def consumer() -> FakeConsumer:
    return FakeConsumer()
