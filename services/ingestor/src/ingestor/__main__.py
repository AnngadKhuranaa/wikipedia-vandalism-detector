"""Entry point: `python -m ingestor`."""

from __future__ import annotations

import asyncio
import contextlib
import signal

import httpx2
from prometheus_client import start_http_server

from ingestor.app import Ingestor
from ingestor.cursor import CursorStore
from ingestor.producer import KafkaEditSink
from revert_core.config import get_settings
from revert_core.logging import configure_logging, get_logger

log = get_logger("ingestor")


async def _main() -> None:
    settings = get_settings()
    wm, ing = settings.wikimedia, settings.ingestor
    user_agent = wm.user_agent  # fails fast if the contact email is missing

    if ing.metrics_port:
        start_http_server(ing.metrics_port)
        log.info("metrics on http://localhost:%d/metrics", ing.metrics_port)

    timeout = httpx2.Timeout(wm.request_timeout_seconds, read=ing.stream_read_timeout_seconds)
    async with httpx2.AsyncClient(
        headers={"User-Agent": user_agent}, timeout=timeout, follow_redirects=True
    ) as client:
        ingestor = Ingestor(
            settings, KafkaEditSink(settings.kafka), CursorStore(ing.cursor_path), client
        )
        task = asyncio.create_task(ingestor.run())
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, task.cancel)
        with contextlib.suppress(asyncio.CancelledError):
            await task
    log.info("ingestor stopped; cursor saved")


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    log.info("ingestor starting (env=%s)", settings.env)
    asyncio.run(_main())


if __name__ == "__main__":
    main()
