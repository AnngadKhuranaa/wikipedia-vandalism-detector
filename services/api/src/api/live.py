"""Live fan-out for WebSocket /api/ws/live (channels flagged, edit_wars, spikes, health).

``LiveFeed`` consumes ``edits.flagged`` and ``detections.*`` with its own
consumer group (``api.ws_consumer_group``, never the worker's ``scorers``)
from the latest offset: the feed is "what happens from now on"; history comes
from the REST routes. ``LiveHub`` fans each message out to the subscribed
clients.

- Upstream delivery is at-least-once, so the hub drops a message identical to
  one it has already sent (bounded LRU of payloads).
- Every client has a bounded queue. A slow client loses its *oldest* queued
  messages (counted in ``api_ws_dropped_total``) instead of growing memory or
  slowing everyone else down: for a live view, the newest data matters most.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from aiokafka import AIOKafkaConsumer
from aiokafka.errors import KafkaError

from api import metrics
from revert_core.backoff import Backoff
from revert_core.config import Settings
from revert_core.logging import get_logger

log = get_logger(__name__)

CHANNELS = ("flagged", "edit_wars", "spikes", "health")


@dataclass(eq=False)
class Subscriber:
    channels: frozenset[str]
    queue: asyncio.Queue[dict[str, Any]]
    dropped: int = 0


@dataclass
class LiveHub:
    queue_size: int
    dedupe_size: int
    subscribers: set[Subscriber] = field(default_factory=set)
    _seen: OrderedDict[bytes, None] = field(default_factory=OrderedDict)

    def subscribe(self, channels: Iterable[str]) -> Subscriber:
        sub = Subscriber(frozenset(channels), asyncio.Queue(maxsize=self.queue_size))
        self.subscribers.add(sub)
        metrics.WS_CLIENTS.set(len(self.subscribers))
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        self.subscribers.discard(sub)
        metrics.WS_CLIENTS.set(len(self.subscribers))

    def wants(self, channel: str) -> bool:
        return any(channel in s.channels for s in self.subscribers)

    def _duplicate(self, channel: str, payload: str) -> bool:
        if not self.dedupe_size or channel == "health":
            return False
        key = hashlib.blake2b(f"{channel}\n{payload}".encode(), digest_size=16).digest()
        if key in self._seen:
            self._seen.move_to_end(key)
            return True
        self._seen[key] = None
        while len(self._seen) > self.dedupe_size:
            self._seen.popitem(last=False)
        return False

    def publish(self, channel: str, data: dict[str, Any]) -> int:
        """Queue ``data`` for every subscriber of ``channel``; returns how many."""
        if self._duplicate(channel, json.dumps(data, sort_keys=True, default=str)):
            metrics.WS_DUPLICATES.inc()
            return 0
        message = {"channel": channel, "data": data}
        delivered = 0
        for sub in self.subscribers:
            if channel not in sub.channels:
                continue
            if sub.queue.full():
                sub.queue.get_nowait()  # drop the oldest
                sub.dropped += 1
                metrics.WS_DROPPED.inc()
            sub.queue.put_nowait(message)
            delivered += 1
        return delivered


def parse_channels(raw: str | None) -> frozenset[str] | None:
    """``"flagged,spikes"`` -> channels; None for an unknown channel. Empty = all."""
    if not raw:
        return frozenset(CHANNELS)
    wanted = frozenset(c.strip() for c in raw.split(",") if c.strip())
    return wanted if wanted <= set(CHANNELS) else None


class LiveFeed:
    """Kafka topics -> hub. Reconnects with backoff while the broker is down."""

    def __init__(self, settings: Settings, hub: LiveHub) -> None:
        k = settings.kafka
        self.settings = settings
        self.hub = hub
        self.topic_channel = {
            k.topic_flagged: "flagged",
            k.topic_edit_wars: "edit_wars",
            k.topic_spikes: "spikes",
        }

    def _consumer(self) -> AIOKafkaConsumer:
        return AIOKafkaConsumer(
            *self.topic_channel,
            bootstrap_servers=self.settings.kafka.bootstrap_servers,
            group_id=self.settings.api.ws_consumer_group,
            client_id="revert-api",
            auto_offset_reset="latest",
            enable_auto_commit=True,  # nothing to redo: a missed live message is in REST
        )

    def handle(self, topic: str, value: bytes | None) -> None:
        channel = self.topic_channel.get(topic)
        if channel is None or not value:
            return
        try:
            data = json.loads(value)
        except ValueError:
            metrics.FEED_INVALID.inc()
            log.warning("skipping non-JSON message on %s", topic)
            return
        if not isinstance(data, dict):
            metrics.FEED_INVALID.inc()
            return
        metrics.FEED_MESSAGES.labels(channel).inc()
        self.hub.publish(channel, data)

    async def run(self, stop: asyncio.Event) -> None:
        w = self.settings.worker
        backoff = Backoff(w.retry_initial_seconds, w.retry_max_seconds)
        while not stop.is_set():
            consumer = self._consumer()
            try:
                await consumer.start()
                backoff.reset()
                log.info("live feed consuming %s", ", ".join(self.topic_channel))
                while not stop.is_set():
                    batch = await consumer.getmany(timeout_ms=1000, max_records=500)
                    for records in batch.values():
                        for record in records:
                            self.handle(record.topic, record.value)
            except KafkaError as exc:
                delay = backoff.next_delay()
                log.warning("live feed: broker unavailable (%r); retrying in %.1fs", exc, delay)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=delay)
            finally:
                await consumer.stop()


async def run_health_ticker(
    hub: LiveHub,
    snapshot: Callable[[], Awaitable[dict[str, Any]]],
    interval: float,
    stop: asyncio.Event,
) -> None:
    """Push a /health/system snapshot every ``interval`` while anyone listens."""
    while not stop.is_set():
        if hub.wants("health"):
            try:
                hub.publish("health", json.loads(json.dumps(await snapshot(), default=str)))
            except Exception:
                log.exception("health snapshot failed")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=interval)
