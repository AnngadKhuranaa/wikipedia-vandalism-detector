"""Producer for ``edits.flagged`` (consumed by the API's WebSocket feed)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Protocol

from aiokafka import AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import TopicAlreadyExistsError

from revert_core.config import KafkaSettings
from revert_core.logging import get_logger
from revert_core.models import FlaggedEdit

log = get_logger(__name__)


class FlagPublisher(Protocol):
    async def publish(self, flags: Sequence[FlaggedEdit]) -> None:
        """Return only once every flag is acknowledged; raise KafkaError otherwise."""
        ...


def message_key(flag: FlaggedEdit) -> bytes:
    """Same key as edits.raw (page id): a page's flags stay in order."""
    return str(flag.page_id).encode()


def message_value(flag: FlaggedEdit) -> bytes:
    return flag.model_dump_json().encode()


class KafkaFlagPublisher:
    def __init__(self, settings: KafkaSettings) -> None:
        self.settings = settings
        self._producer: AIOKafkaProducer | None = None

    async def _ensure_topic(self) -> None:
        admin = AIOKafkaAdminClient(bootstrap_servers=self.settings.bootstrap_servers)
        await admin.start()
        try:
            if self.settings.topic_flagged in await admin.list_topics():
                return
            topic = NewTopic(
                name=self.settings.topic_flagged,
                num_partitions=self.settings.topic_partitions,
                replication_factor=self.settings.topic_replication_factor,
            )
            await admin.create_topics([topic])
            log.info("created topic %s (%d partitions)", topic.name, topic.num_partitions)
        except TopicAlreadyExistsError:
            pass
        finally:
            await admin.close()

    async def start(self) -> None:
        await self._ensure_topic()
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

    async def publish(self, flags: Sequence[FlaggedEdit]) -> None:
        if not flags:
            return
        if self._producer is None:
            raise RuntimeError("KafkaFlagPublisher.start() was not called")
        topic = self.settings.topic_flagged
        # send() only enqueues; gather the delivery futures so all of the
        # batch's flags are acknowledged before the worker commits offsets.
        pending = [
            await self._producer.send(topic, value=message_value(f), key=message_key(f))
            for f in flags
        ]
        await asyncio.gather(*pending)

    async def stop(self) -> None:
        if self._producer is not None:
            await self._producer.stop()
            self._producer = None
