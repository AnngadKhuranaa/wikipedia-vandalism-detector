"""Timed detector runs (SPEC §6.3) and the helpers both detectors share.

Each detector (``edit_wars.EditWarDetector``, ``spikes.SpikeDetector``) has a
synchronous ``run_once()`` that does its whole run in one DB transaction and
publishes before committing. ``DetectorLoop`` calls it every
``check_interval_seconds`` in a worker thread (sync SQLAlchemy must not block
the event loop that also runs the consumer), and ``sync_publisher`` lets that
thread publish through the event loop's Kafka producer.

A failed run is logged and counted, then retried on the next tick: detectors
recompute from stored edits, so a skipped run loses nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Coroutine, Sequence
from datetime import datetime
from typing import Any, Protocol

from aiokafka.errors import KafkaError
from sqlalchemy import Connection, text
from sqlalchemy.exc import InterfaceError, OperationalError

from revert_core.logging import get_logger
from worker import metrics

log = get_logger(__name__)

WATERMARK_SQL = text("SELECT max(ts) FROM edits")


def event_now(conn: Connection, wall_now: datetime) -> datetime | None:
    """Event-time clock: newest stored edit, never ahead of the wall clock.

    None when there are no edits yet (nothing to detect).
    """
    newest: datetime | None = conn.execute(WATERMARK_SQL).scalar()
    return None if newest is None else min(newest, wall_now)


def try_lock(conn: Connection, key: int) -> bool:
    """Transaction-scoped advisory lock: with several workers in the consumer
    group, only one runs a given detector at a time; the others skip the tick."""
    return bool(conn.execute(text("SELECT pg_try_advisory_xact_lock(:k)"), {"k": key}).scalar())


class ChangeEvent(Protocol):
    @property
    def change(self) -> str: ...


class Detector(Protocol):
    name: str

    def run_once(self) -> Sequence[ChangeEvent]: ...


def sync_publisher[T](
    loop: asyncio.AbstractEventLoop,
    publish: Callable[[Sequence[T]], Coroutine[Any, Any, None]],
    timeout_seconds: float,
) -> Callable[[Sequence[T]], None]:
    """Blocking wrapper, for a worker thread, around an async publish on ``loop``.

    Raises whatever the publish raised (KafkaError) or TimeoutError, so the
    detector's transaction rolls back.
    """

    def run(events: Sequence[T]) -> None:
        asyncio.run_coroutine_threadsafe(publish(events), loop).result(timeout_seconds)

    return run


class DetectorLoop:
    def __init__(self, detector: Detector, interval_seconds: float) -> None:
        self.detector = detector
        self.interval = interval_seconds

    async def tick(self) -> str:
        """One run; returns the outcome label (also counted in metrics)."""
        name = self.detector.name
        started = time.monotonic()
        try:
            events = await asyncio.to_thread(self.detector.run_once)
        except (OperationalError, InterfaceError) as exc:
            outcome = "db_unavailable"
            log.warning("%s detector: database unavailable (%s)", name, type(exc).__name__)
        except (KafkaError, TimeoutError) as exc:
            outcome = "publish_failed"
            log.warning("%s detector: publish failed (%r); run rolled back", name, exc)
        except Exception:
            # A bug must not take the consumer down with it; keep ticking.
            outcome = "error"
            log.exception("%s detector run failed", name)
        else:
            outcome = "ok"
            for event in events:
                metrics.DETECTIONS_PUBLISHED.labels(name, event.change).inc()
            if events:
                log.info("%s detector: published %d change(s)", name, len(events))
        metrics.DETECTOR_RUNS.labels(name, outcome).inc()
        metrics.DETECTOR_DURATION.labels(name).observe(time.monotonic() - started)
        return outcome

    async def run(self, stop: asyncio.Event) -> None:
        log.info("%s detector every %.0fs", self.detector.name, self.interval)
        while not stop.is_set():
            await self.tick()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=self.interval)
