"""Entry point: `python -m labeler`.

SIGINT/SIGTERM stop the service after the batch in flight is written (each
batch is its own transaction, so an interrupted run just continues next time).
"""

from __future__ import annotations

import signal
import threading
from types import FrameType

from prometheus_client import start_http_server

from labeler.app import Labeler
from labeler.store import LabelStore
from revert_core.config import get_settings
from revert_core.db import get_engine
from revert_core.logging import configure_logging, get_logger
from revert_core.mediawiki import MediaWikiClient, make_http_client

log = get_logger("labeler")


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    log.info(
        "labeler starting (env=%s): every %d min, horizon %d h",
        settings.env,
        settings.labeler.interval_minutes,
        settings.labeler.revert_horizon_hours,
    )
    if settings.labeler.metrics_port:
        start_http_server(settings.labeler.metrics_port)
        log.info("metrics on http://localhost:%d/metrics", settings.labeler.metrics_port)

    stop = threading.Event()

    def on_signal(signum: int, _frame: FrameType | None) -> None:
        log.info("shutdown requested (%s); finishing the current batch", signal.strsignal(signum))
        stop.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    engine = get_engine()
    try:
        with make_http_client(settings.wikimedia) as http:
            client = MediaWikiClient(
                http, settings.wikimedia, settings.labeler.request_interval_seconds
            )
            Labeler(settings, LabelStore(engine), client).run_forever(stop)
    finally:
        engine.dispose()
        log.info("labeler stopped")


if __name__ == "__main__":
    main()
