"""Consumer loop: commit-after-write, redelivery idempotency, failure handling."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from aiokafka.errors import CommitFailedError
from aiokafka.structs import TopicPartition
from prometheus_client import REGISTRY
from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError

from revert_core.config import Settings, WorkerSettings
from revert_core.models import Edit
from worker.consumer import DatabaseUnavailableError, Worker
from worker.store import EditStore, WriteResult, dedupe

pytestmark = pytest.mark.anyio

TP0 = TopicPartition("edits.raw", 0)
TP1 = TopicPartition("edits.raw", 1)
MakeEdit = Callable[..., Edit]
Rec = Callable[..., Any]
Batch = Callable[..., dict[TopicPartition, list[Any]]]


def settings() -> Settings:
    return Settings(worker=WorkerSettings(retry_initial_seconds=0.001, retry_max_seconds=0.002))


class MemoryStore:
    """In-memory idempotent store; can be told to fail the first N writes."""

    def __init__(self, fail_times: int = 0) -> None:
        self.rows: dict[int, Edit] = {}
        self.calls = 0
        self.fail_times = fail_times

    def upsert_edits(self, edits: Sequence[Edit]) -> WriteResult:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise OperationalError("INSERT ...", {}, Exception("connection refused"))
        inserted = 0
        for e in dedupe(edits):
            if e.rev_id not in self.rows:
                self.rows[e.rev_id] = e
                inserted += 1
        return WriteResult(inserted, len(edits) - inserted)


# ---- idempotency end to end (real DB) ------------------------------------------


async def test_redelivered_batch_gives_one_row_per_edit(
    db: Engine,
    consumer: Any,
    make_edit: MakeEdit,
    record: Rec,
    batch_of: Batch,
    count_rows: Callable[..., int],
) -> None:
    """Crash after the DB write but before the commit -> the batch comes back."""
    batch = batch_of(*(record(make_edit(rev_id=100 + i), offset=i) for i in range(3)))
    worker = Worker(settings(), consumer, EditStore(db))

    first = await worker.process_batch(batch)
    again = await worker.process_batch(batch)

    assert (first.write.inserted, first.write.duplicates) == (3, 0)
    assert (again.write.inserted, again.write.duplicates) == (0, 3)
    assert count_rows() == 3
    assert consumer.committed == {TP0: 3}


async def test_row_rejected_by_db_is_isolated(
    db: Engine,
    consumer: Any,
    make_edit: MakeEdit,
    record: Rec,
    batch_of: Batch,
    count_rows: Callable[..., int],
) -> None:
    bad = make_edit(rev_id=2, new_len=2**40)  # valid Edit, but overflows INTEGER
    batch = batch_of(record(make_edit(rev_id=1), 0), record(bad, 1), record(make_edit(rev_id=3), 2))

    outcome = await Worker(settings(), consumer, EditStore(db)).process_batch(batch)

    assert outcome.rejected_rows == 1
    assert outcome.write.inserted == 2
    assert count_rows(1) == 1 and count_rows(2) == 0 and count_rows(3) == 1
    assert consumer.committed == {TP0: 3}  # partition is not blocked by the bad row


# ---- commit ordering and failures ----------------------------------------------


async def test_no_commit_when_db_write_fails(
    consumer: Any, make_edit: MakeEdit, record: Rec, batch_of: Batch
) -> None:
    worker = Worker(settings(), consumer, MemoryStore(fail_times=1))
    with pytest.raises(DatabaseUnavailableError):
        await worker.process_batch(batch_of(record(make_edit(), 0)))
    assert consumer.commits == 0


async def test_run_rewinds_and_retries_after_db_outage(
    consumer: Any, make_edit: MakeEdit, record: Rec, batch_of: Batch
) -> None:
    batch = batch_of(
        record(make_edit(rev_id=1), 5, partition=0),
        record(make_edit(rev_id=2), 6, partition=0),
        record(make_edit(rev_id=3), 40, partition=1),
    )
    # The second poll returns the same records, as Kafka does after the seek.
    consumer.batches = [batch, batch]
    stop = asyncio.Event()
    consumer.on_empty = stop.set
    store = MemoryStore(fail_times=1)

    await asyncio.wait_for(Worker(settings(), consumer, store).run(stop), timeout=5)

    assert sorted(consumer.seeks) == [(TP0, 5), (TP1, 40)]  # rewound to batch start
    assert consumer.commits == 1  # only after the successful retry
    assert consumer.committed == {TP0: 7, TP1: 41}
    assert sorted(store.rows) == [1, 2, 3]


async def test_unparseable_record_is_skipped_and_committed_past(
    consumer: Any, make_edit: MakeEdit, record: Rec, batch_of: Batch
) -> None:
    store = MemoryStore()
    batch = batch_of(
        record(make_edit(rev_id=1), 0), record(b"{garbage", 1), record(make_edit(rev_id=2), 2)
    )
    outcome = await Worker(settings(), consumer, store).process_batch(batch)

    assert outcome.parse_errors == 1
    assert sorted(store.rows) == [1, 2]
    assert consumer.committed == {TP0: 3}


async def test_commit_failure_after_rebalance_is_tolerated(
    consumer: Any, make_edit: MakeEdit, record: Rec, batch_of: Batch
) -> None:
    consumer.commit_error = CommitFailedError("group rebalanced")
    store = MemoryStore()
    outcome = await Worker(settings(), consumer, store).process_batch(
        batch_of(record(make_edit(), 0))
    )
    assert not outcome.committed
    assert list(store.rows) == [make_edit().rev_id]  # stored; redelivery will dedupe


async def test_shutdown_finishes_batch_in_flight(
    consumer: Any, make_edit: MakeEdit, record: Rec, batch_of: Batch
) -> None:
    stop = asyncio.Event()
    store = MemoryStore()
    consumer.batches = [batch_of(record(make_edit(), 0))]
    stop_after_poll = consumer.getmany

    async def getmany_then_signal(*a: Any, **kw: Any) -> dict[Any, list[Any]]:
        result: dict[Any, list[Any]] = await stop_after_poll(*a, **kw)
        stop.set()  # SIGTERM arrives while the batch is being processed
        return result

    consumer.getmany = getmany_then_signal
    await asyncio.wait_for(Worker(settings(), consumer, store).run(stop), timeout=5)

    assert len(store.rows) == 1
    assert consumer.committed == {TP0: 1}


# ---- offsets and lag -----------------------------------------------------------


def test_next_offsets_is_last_plus_one_per_partition(record: Rec, batch_of: Batch) -> None:
    batch = batch_of(record(None, 3), record(None, 4), record(None, 9, partition=1))
    assert Worker.next_offsets(batch) == {TP0: 5, TP1: 10}


async def test_lag_gauges(consumer: Any) -> None:
    consumer.highwaters = {TP0: 100, TP1: 50}
    consumer.positions = {TP0: 90, TP1: 50}
    await Worker(settings(), consumer, MemoryStore()).update_lag()

    assert REGISTRY.get_sample_value("worker_consumer_lag_total") == 10
    assert REGISTRY.get_sample_value("worker_consumer_lag", {"partition": "0"}) == 10
    assert REGISTRY.get_sample_value("worker_consumer_lag", {"partition": "1"}) == 0
