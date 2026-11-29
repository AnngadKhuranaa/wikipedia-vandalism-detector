"""edits.raw consumer loop (group ``scorers``): poll a batch -> write -> commit.

Delivery contract (at-least-once):
- Auto-commit is off. Offsets are committed only after the batch's DB
  transaction committed, so a crash between the two replays the batch; the
  idempotent upsert turns that replay into a no-op.
- If the DB write fails, nothing is committed and every partition in the batch
  is rewound (``seek``) to the batch's first offset before retrying. Without the
  rewind the next poll would continue past the failed records, and the next
  successful commit would silently skip them.
- A record that cannot be parsed is logged, counted and committed past (no
  poison pill blocking its partition). A row the DB rejects (e.g. a value out
  of range) is isolated by retrying the batch row by row and skipping only the
  bad row. A DB that is *unavailable* is retried with backoff and never skipped.
- A commit that fails because of a rebalance is logged and ignored: the rows are
  already stored, and the partition's new owner re-reads them harmlessly.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from aiokafka.errors import KafkaError
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError

from revert_core.backoff import Backoff
from revert_core.config import Settings
from revert_core.logging import get_logger
from revert_core.models import Edit
from worker import metrics
from worker.parsing import ParseError, parse_edit
from worker.store import EditWriter, WriteResult

log = get_logger(__name__)

# Errors that mean "the database is unreachable", as opposed to "this data is bad".
TRANSIENT_DB_ERRORS = (OperationalError, InterfaceError)


class Record(Protocol):
    """The parts of ``aiokafka.ConsumerRecord`` the worker uses."""

    @property
    def topic(self) -> str: ...
    @property
    def partition(self) -> int: ...
    @property
    def offset(self) -> int: ...
    @property
    def timestamp(self) -> int: ...  # ms since epoch (producer CreateTime)
    @property
    def value(self) -> bytes | None: ...


class Consumer(Protocol):
    """The parts of ``AIOKafkaConsumer`` the worker uses (lets tests use a fake)."""

    async def getmany(
        self, *partitions: Any, timeout_ms: int = ..., max_records: int | None = ...
    ) -> dict[Any, list[Any]]: ...
    async def commit(self, offsets: dict[Any, int]) -> None: ...
    def seek(self, partition: Any, offset: int) -> None: ...
    def assignment(self) -> set[Any]: ...
    def highwater(self, partition: Any) -> int | None: ...
    async def position(self, partition: Any) -> int: ...


class DatabaseUnavailableError(Exception):
    """The batch could not be written for a transient reason; retry it."""


@dataclass(frozen=True)
class BatchOutcome:
    records: int
    parse_errors: int
    rejected_rows: int
    write: WriteResult
    committed: bool


class Worker:
    def __init__(
        self,
        settings: Settings,
        consumer: Consumer,
        store: EditWriter,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings
        self.cfg = settings.worker
        self.consumer = consumer
        self.store = store
        self._wall_clock = wall_clock
        self.backoff = Backoff(self.cfg.retry_initial_seconds, self.cfg.retry_max_seconds)
        self._consumed = metrics.SlidingWindow(self.cfg.metrics_window_seconds)
        self._latency = metrics.SlidingWindow(self.cfg.metrics_window_seconds)
        self._lag_partitions: set[str] = set()

    # ---- main loop ----------------------------------------------------------

    async def run(self, stop: asyncio.Event) -> None:
        """Process batches until ``stop`` is set. The batch in flight always
        finishes (write + commit) before this returns."""
        log.info(
            "consuming %s as group %s",
            self.settings.kafka.topic_raw,
            self.settings.kafka.consumer_group,
        )
        while not stop.is_set():
            batch = await self.consumer.getmany(
                timeout_ms=self.cfg.poll_timeout_ms, max_records=self.cfg.batch_max_records
            )
            if batch:
                try:
                    await self.process_batch(batch)
                    self.backoff.reset()
                except DatabaseUnavailableError as exc:
                    self.rewind(batch)
                    delay = self.backoff.next_delay()
                    log.warning("database unavailable (%s); retrying batch in %.1fs", exc, delay)
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(stop.wait(), timeout=delay)
            self._update_rate_gauges()
            await self.update_lag()
        log.info("stop requested; consumer loop finished")

    # ---- one batch ----------------------------------------------------------

    async def process_batch(self, batch: dict[Any, list[Any]]) -> BatchOutcome:
        started = time.monotonic()
        records: list[Record] = [r for recs in batch.values() for r in recs]
        metrics.MESSAGES_CONSUMED.inc(len(records))
        metrics.BATCH_SIZE.observe(len(records))
        self._consumed.add(1.0, count=len(records))

        edits: list[Edit] = []
        produced_at: list[float] = []
        parse_errors = 0
        for record in records:
            try:
                edits.append(parse_edit(record.value))
                produced_at.append(record.timestamp / 1000)
            except ParseError as exc:
                parse_errors += 1
                metrics.ERRORS.labels("parse").inc()
                log.warning(
                    "skipping unparseable record %s[%d]@%d: %s",
                    record.topic,
                    record.partition,
                    record.offset,
                    exc,
                )

        # Sync SQLAlchemy in a worker thread keeps the event loop (and the
        # consumer's heartbeats) responsive during the write.
        result, rejected = await asyncio.to_thread(self._write, edits)
        metrics.EDITS_INSERTED.inc(result.inserted)
        metrics.EDITS_DUPLICATE.inc(result.duplicates)

        committed = await self._commit(self.next_offsets(batch))
        done = self._wall_clock()
        for ts in produced_at:
            latency = max(0.0, done - ts)
            metrics.PROCESSING_LATENCY.observe(latency)
            self._latency.add(latency)
        metrics.BATCH_DURATION.observe(time.monotonic() - started)
        return BatchOutcome(len(records), parse_errors, rejected, result, committed)

    def _write(self, edits: Sequence[Edit]) -> tuple[WriteResult, int]:
        """Write the batch; on a data error fall back to row-by-row to isolate it."""
        try:
            return self.store.upsert_edits(edits), 0
        except TRANSIENT_DB_ERRORS as exc:
            metrics.ERRORS.labels("db").inc()
            raise DatabaseUnavailableError(type(exc).__name__) from exc
        except DBAPIError as exc:
            metrics.ERRORS.labels("db").inc()
            log.warning("batch rejected by database (%s); retrying row by row", exc.orig)

        inserted = duplicates = rejected = 0
        for edit in edits:
            try:
                r = self.store.upsert_edits([edit])
            except TRANSIENT_DB_ERRORS as exc:
                raise DatabaseUnavailableError(type(exc).__name__) from exc
            except DBAPIError as exc:
                rejected += 1
                metrics.ERRORS.labels("db_row").inc()
                log.error("skipping edit rev_id=%d rejected by database: %s", edit.rev_id, exc.orig)
                continue
            inserted += r.inserted
            duplicates += r.duplicates
        return WriteResult(inserted, duplicates), rejected

    async def _commit(self, offsets: dict[Any, int]) -> bool:
        try:
            await self.consumer.commit(offsets)
        except KafkaError as exc:
            # Typically CommitFailedError after a rebalance. The rows are stored;
            # whoever owns the partition now will re-read and dedupe them.
            metrics.ERRORS.labels("commit").inc()
            log.warning("offset commit failed (%r); batch will be redelivered", exc)
            return False
        metrics.LAST_COMMIT_TS.set(self._wall_clock())
        return True

    # ---- offsets ------------------------------------------------------------

    @staticmethod
    def next_offsets(batch: dict[Any, list[Any]]) -> dict[Any, int]:
        """Kafka commits the *next* offset to read: last processed + 1."""
        return {tp: max(r.offset for r in recs) + 1 for tp, recs in batch.items() if recs}

    def rewind(self, batch: dict[Any, list[Any]]) -> None:
        """Seek each partition back to the first record of the failed batch."""
        for tp, recs in batch.items():
            if recs:
                self.consumer.seek(tp, min(r.offset for r in recs))

    # ---- gauges -------------------------------------------------------------

    def _update_rate_gauges(self) -> None:
        metrics.CONSUMED_PER_SECOND.set(self._consumed.rate())
        p95 = self._latency.quantile(0.95)
        metrics.LATENCY_P95.set(p95 if p95 is not None else 0.0)

    async def update_lag(self) -> None:
        """lag = high-water mark - our position, per assigned partition."""
        total = 0
        seen: set[str] = set()
        for tp in self.consumer.assignment():
            highwater = self.consumer.highwater(tp)
            if highwater is None:  # nothing fetched from this partition yet
                continue
            try:
                position = await self.consumer.position(tp)
            except KafkaError:  # partition revoked mid-rebalance
                continue
            lag = max(0, highwater - position)
            label = str(tp.partition)
            metrics.CONSUMER_LAG.labels(label).set(lag)
            seen.add(label)
            total += lag
        for stale in self._lag_partitions - seen:
            with contextlib.suppress(KeyError):
                metrics.CONSUMER_LAG.remove(stale)
        self._lag_partitions = seen
        metrics.CONSUMER_LAG_TOTAL.set(total)
