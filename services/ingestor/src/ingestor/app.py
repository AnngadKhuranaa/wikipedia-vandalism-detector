"""Ingestor run loop: EventStreams -> filter -> normalise -> edits.raw.

Delivery is at-least-once. The resume cursor only moves past an event after
that event was either filtered out or acknowledged by the broker, so a crash
can replay events but never skip one. Consumers dedupe by rev_id.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx2
from aiokafka.errors import KafkaError

from ingestor import metrics
from ingestor.cursor import CursorStore
from ingestor.events import NormalisationError, is_wanted, normalise
from ingestor.producer import EditSink
from ingestor.sse import SSEEvent, StreamHTTPError, iter_sse
from revert_core.backoff import Backoff
from revert_core.config import Settings
from revert_core.logging import get_logger

log = get_logger(__name__)


class Ingestor:
    def __init__(
        self,
        settings: Settings,
        sink: EditSink,
        cursor: CursorStore,
        client: httpx2.AsyncClient,
    ) -> None:
        self.settings = settings
        self.sink = sink
        self.cursor = cursor
        self.client = client
        wm = settings.wikimedia
        self.backoff = Backoff(wm.backoff_initial_seconds, wm.backoff_max_seconds)
        self.last_event_id: str | None = cursor.load()
        self._saved_event_id = self.last_event_id
        self._last_flush = time.monotonic()

    # ---- cursor -------------------------------------------------------------

    def flush_cursor(self, force: bool = False) -> None:
        due = time.monotonic() - self._last_flush >= (
            self.settings.ingestor.cursor_flush_interval_seconds
        )
        if self.last_event_id and self.last_event_id != self._saved_event_id and (force or due):
            self.cursor.save(self.last_event_id)
            self._saved_event_id = self.last_event_id
            self._last_flush = time.monotonic()

    # ---- per event ----------------------------------------------------------

    async def handle(self, event: SSEEvent) -> None:
        metrics.EVENTS_IN.inc()
        await self._process(event.data)
        if event.id:
            self.last_event_id = event.id
            self.flush_cursor()

    async def _process(self, data: str) -> None:
        try:
            raw: Any = json.loads(data)
        except json.JSONDecodeError:
            metrics.EVENTS_INVALID.labels("json").inc()
            return
        wm = self.settings.wikimedia
        if not isinstance(raw, dict) or not is_wanted(
            raw,
            wiki=wm.wiki,
            namespace=wm.namespace,
            change_kinds=self.settings.ingestor.change_kinds,
        ):
            metrics.EVENTS_FILTERED.inc()
            return
        try:
            edit = normalise(raw)
        except NormalisationError as exc:
            # Skip rather than block the stream on one bad event (no poison pill).
            metrics.EVENTS_INVALID.labels("schema").inc()
            log.warning("skipping malformed edit event: %s", exc)
            return
        await self.sink.send(edit)  # raises on broker failure -> cursor not advanced
        metrics.EVENTS_OUT.inc()
        metrics.LAST_EVENT_TS.set(edit.ts.timestamp())

    # ---- connection loop ----------------------------------------------------

    async def _stream_once(self) -> None:
        url = self.settings.wikimedia.eventstreams_url
        log.info("connecting to %s (resume=%s)", url, bool(self.last_event_id))
        metrics.CONNECTED.set(1)
        try:
            async for event in iter_sse(self.client, url, self.last_event_id):
                await self.handle(event)
        finally:
            metrics.CONNECTED.set(0)
            self.flush_cursor(force=True)

    async def run(self) -> None:
        """Run until cancelled."""
        await self._start_sink()
        try:
            while True:
                started = time.monotonic()
                retry_after: float | None = None
                try:
                    await self._stream_once()
                    reason = "eof"
                    log.info("stream closed by server")
                except StreamHTTPError as exc:
                    reason, retry_after = "http_error", exc.retry_after
                    log.warning("%s (retryable=%s)", exc, exc.retryable)
                except httpx2.HTTPError as exc:
                    reason = "transport_error"
                    log.warning("stream transport error: %r", exc)
                except KafkaError as exc:
                    reason = "kafka_error"
                    log.warning("broker error, will resume from cursor: %r", exc)
                if time.monotonic() - started >= self.settings.ingestor.backoff_reset_after_seconds:
                    self.backoff.reset()
                delay = self.backoff.next_delay(retry_after)
                metrics.RECONNECTS.labels(reason).inc()
                log.info("reconnecting in %.1fs", delay)
                await asyncio.sleep(delay)
        finally:
            self.flush_cursor(force=True)
            await self.sink.stop()

    async def _start_sink(self) -> None:
        while True:
            try:
                await self.sink.start()
                return
            except KafkaError as exc:
                delay = self.backoff.next_delay()
                log.warning("broker unavailable (%r); retrying in %.1fs", exc, delay)
                await asyncio.sleep(delay)
