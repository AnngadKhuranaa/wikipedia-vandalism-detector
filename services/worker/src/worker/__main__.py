"""Entry point: `python -m worker`.

Graceful shutdown: the first SIGINT/SIGTERM asks the loop to stop after the
batch in flight is written and committed, then the consumer leaves the group
(so its partitions are reassigned immediately instead of after the session
timeout). A second signal cancels at once; that is still safe, because anything
not yet committed is simply redelivered.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal

from aiokafka import AIOKafkaConsumer
from aiokafka.errors import KafkaError
from prometheus_client import start_http_server
from sqlalchemy import Engine

from revert_core.backoff import Backoff
from revert_core.config import Settings, get_settings
from revert_core.db import get_engine
from revert_core.logging import configure_logging, get_logger
from revert_core.mediawiki import MediaWikiClient, make_http_client
from revert_core.revisions import RevisionFetcher
from worker.consumer import TRANSIENT_DB_ERRORS, Worker
from worker.detectors import DetectorLoop, sync_publisher
from worker.edit_wars import EditWarDetector
from worker.models import ActiveModelSource
from worker.publisher import KafkaPublisher
from worker.scoring import ScoreStore
from worker.spikes import SpikeDetector
from worker.store import EditStore

log = get_logger("worker")


def build_consumer(settings: Settings) -> AIOKafkaConsumer:
    k, w = settings.kafka, settings.worker
    return AIOKafkaConsumer(
        k.topic_raw,
        bootstrap_servers=k.bootstrap_servers,
        group_id=k.consumer_group,
        client_id="revert-worker",
        enable_auto_commit=False,  # we commit after the DB write
        auto_offset_reset=w.auto_offset_reset,
        session_timeout_ms=w.session_timeout_ms,
        max_poll_interval_ms=w.max_poll_interval_ms,
    )


async def start_consumer(settings: Settings, stop: asyncio.Event) -> AIOKafkaConsumer | None:
    """Start the consumer, retrying while the broker is down. None if stopped first."""
    backoff = Backoff(settings.worker.retry_initial_seconds, settings.worker.retry_max_seconds)
    while not stop.is_set():
        consumer = build_consumer(settings)
        try:
            await consumer.start()
            return consumer
        except KafkaError as exc:
            await consumer.stop()
            delay = backoff.next_delay()
            log.warning("broker unavailable (%r); retrying in %.1fs", exc, delay)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=delay)
    return None


async def start_publisher(settings: Settings, stop: asyncio.Event) -> KafkaPublisher | None:
    """Start the producer (edits.flagged + detections.*), retrying while the broker is down."""
    backoff = Backoff(settings.worker.retry_initial_seconds, settings.worker.retry_max_seconds)
    while not stop.is_set():
        publisher = KafkaPublisher(settings.kafka)
        try:
            await publisher.start()
            return publisher
        except KafkaError as exc:
            await publisher.stop()
            delay = backoff.next_delay()
            log.warning("broker unavailable for producing (%r); retrying in %.1fs", exc, delay)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=delay)
    return None


def build_diff_fetcher(settings: Settings) -> RevisionFetcher | None:
    """Stage 2 revision fetcher; None (Stage 1 only) without a Wikimedia contact email."""
    cfg = settings.stage2
    # Fewer retries than batch jobs: a batch of edits waits on this request.
    wm = settings.wikimedia.model_copy(
        update={
            "max_retries": cfg.worker_max_retries,
            "request_timeout_seconds": cfg.worker_timeout_seconds,
        }
    )
    try:
        http = make_http_client(wm)
    except ValueError as exc:
        log.warning("Stage 2 disabled (%s); two-stage models score with Stage 1 only", exc)
        return None
    return RevisionFetcher(
        MediaWikiClient(http, wm, cfg.request_interval_seconds),
        batch_size=wm.api_batch_size,
        content_cache_chars=cfg.content_cache_chars,
        diff_cache_size=cfg.diff_cache_size,
        word_diff_max_chars=cfg.word_diff_max_chars,
        line_diff_max_cells=cfg.line_diff_max_cells,
    )


def build_detectors(
    settings: Settings, engine: Engine, publisher: KafkaPublisher, loop: asyncio.AbstractEventLoop
) -> list[DetectorLoop]:
    """Edit-war and spike detectors on their timers (SPEC §6.3, §9)."""
    timeout = settings.kafka.producer_request_timeout_ms / 1000 * 2
    wars = EditWarDetector(
        engine, settings, sync_publisher(loop, publisher.publish_edit_wars, timeout)
    )
    spikes = SpikeDetector(
        engine, settings, sync_publisher(loop, publisher.publish_spikes, timeout)
    )
    return [
        DetectorLoop(wars, settings.edit_war.check_interval_seconds),
        DetectorLoop(spikes, settings.spike.check_interval_seconds),
    ]


async def _main() -> None:
    settings = get_settings()
    if settings.worker.metrics_port:
        start_http_server(settings.worker.metrics_port)
        log.info("metrics on http://localhost:%d/metrics", settings.worker.metrics_port)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()

    def on_signal() -> None:
        if stop.is_set():
            log.warning("second signal: cancelling now (uncommitted records will be redelivered)")
            if main_task is not None:
                main_task.cancel()
        else:
            log.info("shutdown requested; finishing the current batch")
            stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, on_signal)

    engine = get_engine()
    publisher = await start_publisher(settings, stop)
    if publisher is None:
        return
    consumer = await start_consumer(settings, stop)
    if consumer is None:
        await publisher.stop()
        return
    models = ActiveModelSource(engine, settings)
    try:
        models.current()  # load the active model now, not on the first batch
    except TRANSIENT_DB_ERRORS as exc:
        log.warning("database unavailable (%s); model lookup retried per batch", exc)
    log.info("scoring with %s", models.model_version)
    fetcher = build_diff_fetcher(settings)
    scorer = ScoreStore(engine, settings, models, fetcher)
    detectors = build_detectors(settings, engine, publisher, loop)
    try:
        # The consumer and the detector timers share the event loop and the
        # producer; each detector run happens in a worker thread.
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(
                Worker(settings, consumer, EditStore(engine), scorer, publisher).run(stop)
            )
            for detector in detectors:
                tasks.create_task(detector.run(stop))
    finally:
        await consumer.stop()  # leaves the group -> immediate rebalance
        await publisher.stop()  # flushes anything still pending
        if fetcher is not None:
            fetcher.close()
        engine.dispose()
        log.info("worker stopped")


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    log.info("worker starting (env=%s)", settings.env)
    with contextlib.suppress(asyncio.CancelledError):
        asyncio.run(_main())


if __name__ == "__main__":
    main()
