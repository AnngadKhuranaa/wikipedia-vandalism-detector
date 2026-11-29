"""Redpanda (Kafka API) sink for normalised edits."""

from __future__ import annotations

from typing import Protocol

from aiokafka import AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import TopicAlreadyExistsError

from revert_core.config import KafkaSettings
from revert_core.logging import get_logger
from revert_core.models import Edit

log = get_logger(__name__)


class EditSink(Protocol):
    async def start(self) -> None: ...
    async def send(self, edit: Edit) -> None:
        """Return only once the edit is durably acknowledged."""
        ...

    async def stop(self) -> None: ...


def message_key(edit: Edit) -> bytes:
    """Key by page id: all edits of a page land on one partition, in order."""
    return str(edit.page_id).encode()


def message_value(edit: Edit) -> bytes:
    return edit.model_dump_json().encode()


class KafkaEditSink:
    def __init__(self, settings: KafkaSettings) -> None:
        self.settings = settings
        self._producer: AIOKafkaProducer | None = None

    async def _ensure_topic(self) -> None:
        admin = AIOKafkaAdminClient(bootstrap_servers=self.settings.bootstrap_servers)
        await admin.start()
        try:
            if self.settings.topic_raw in await admin.list_topics():
                return
            topic = NewTopic(
                name=self.settings.topic_raw,
                num_partitions=self.settings.topic_partitions,
                replication_factor=self.settings.topic_replication_factor,
            )
            await admin.create_topics([topic])
            log.info("created topic %s (%d partitions)", topic.name, self.settings.topic_partitions)
        except TopicAlreadyExistsError:
            pass
        finally:
            await admin.close()

    async def start(self) -> None:
        await self._ensure_topic()
        producer = AIOKafkaProducer(
            bootstrap_servers=self.settings.bootstrap_servers,
            client_id="revert-ingestor",
            acks="all",
            enable_idempotence=True,  # broker drops duplicates from producer retries
            linger_ms=self.settings.producer_linger_ms,
            request_timeout_ms=self.settings.producer_request_timeout_ms,
        )
        await producer.start()
        self._producer = producer

    async def send(self, edit: Edit) -> None:
        if self._producer is None:
            raise RuntimeError("KafkaEditSink.start() was not called")
        await self._producer.send_and_wait(
            self.settings.topic_raw, value=message_value(edit), key=message_key(edit)
        )

    async def stop(self) -> None:
        if self._producer is not None:
            await self._producer.stop()  # flushes pending batches
            self._producer = None
