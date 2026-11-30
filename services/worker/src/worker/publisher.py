"""Producer for the worker's output topics (consumed by the API's WebSocket feed).

- ``edits.flagged``: flagged edits (consumer loop)
- ``detections.edit_wars`` / ``detections.spikes``: detector output (timers)

Every topic is keyed by page id, so one page's messages stay in order.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Protocol

from aiokafka import AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import TopicAlreadyExistsError
from pydantic import BaseModel

from revert_core.config import KafkaSettings
from revert_core.logging import get_logger
from revert_core.models import EditWarEvent, FlaggedEdit, SpikeEvent

log = get_logger(__name__)


class FlagPublisher(Protocol):
    async def publish(self, flags: Sequence[FlaggedEdit]) -> None:
        """Return only once every flag is acknowledged; raise KafkaError otherwise."""
        ...


class DetectionPublisher(Protocol):
    """Same contract as ``FlagPublisher``: return once acknowledged, else raise."""

    async def publish_edit_wars(self, events: Sequence[EditWarEvent]) -> None: ...
    async def publish_spikes(self, events: Sequence[SpikeEvent]) -> None: ...


class PageKeyed(Protocol):
    @property
    def page_id(self) -> int: ...


def message_key(message: PageKeyed) -> bytes:
    """Same key as edits.raw (page id): a page's messages stay in order."""
    return str(message.page_id).encode()


def message_value(message: BaseModel) -> bytes:
    return message.model_dump_json().encode()


class KafkaPublisher:
    def __init__(self, settings: KafkaSettings) -> None:
        self.settings = settings
        self._producer: AIOKafkaProducer | None = None

    @property
    def topics(self) -> tuple[str, ...]:
        s = self.settings
        return (s.topic_flagged, s.topic_edit_wars, s.topic_spikes)

    async def _ensure_topics(self) -> None:
        admin = AIOKafkaAdminClient(bootstrap_servers=self.settings.bootstrap_servers)
        await admin.start()
        try:
            existing = set(await admin.list_topics())
            missing = [
                NewTopic(
                    name=name,
                    num_partitions=self.settings.topic_partitions,
                    replication_factor=self.settings.topic_replication_factor,
                )
                for name in self.topics
                if name not in existing
            ]
            for topic in missing:
                try:
                    await admin.create_topics([topic])
                    log.info("created topic %s (%d partitions)", topic.name, topic.num_partitions)
                except TopicAlreadyExistsError:
                    pass
        finally:
            await admin.close()

    async def start(self) -> None:
        await self._ensure_topics()
        producer = AIOKafkaProducer(
            bootstrap_servers=self.settings.bootstrap_servers,
            client_id="revert-worker",
            acks="all",
            enable_idempotence=True,
            linger_ms=self.settings.producer_linger_ms,
            request_timeout_ms=self.settings.producer_request_timeout_ms,
        )
        await producer.start()
        self._producer = producer

    async def _send_all(
        self, topic: str, messages: Sequence[FlaggedEdit | EditWarEvent | SpikeEvent]
    ) -> None:
        if not messages:
            return
        if self._producer is None:
            raise RuntimeError("KafkaPublisher.start() was not called")
        # send() only enqueues; gather the delivery futures so every message is
        # acknowledged before the caller commits (offsets, or the detector run).
        pending = [
            await self._producer.send(topic, value=message_value(m), key=message_key(m))
            for m in messages
        ]
        await asyncio.gather(*pending)

    async def publish(self, flags: Sequence[FlaggedEdit]) -> None:
        await self._send_all(self.settings.topic_flagged, flags)

    async def publish_edit_wars(self, events: Sequence[EditWarEvent]) -> None:
        await self._send_all(self.settings.topic_edit_wars, events)

    async def publish_spikes(self, events: Sequence[SpikeEvent]) -> None:
        await self._send_all(self.settings.topic_spikes, events)

    async def stop(self) -> None:
        if self._producer is not None:
            await self._producer.stop()
            self._producer = None
