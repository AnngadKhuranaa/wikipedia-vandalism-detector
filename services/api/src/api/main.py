"""FastAPI application: ``uvicorn api.main:app --reload``.

REST and the WebSocket live under ``/api`` (SPEC §10); ``/healthz`` (liveness)
and ``/metrics`` (Prometheus) sit at the root for probes and scrapers.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app
from sqlalchemy import Engine

from api.deps import AppState
from api.diffs import DiffSource, MediaWikiDiffs
from api.health import Fetch, SystemHealth
from api.live import LiveFeed, LiveHub, run_health_ticker
from api.routes import analytics, auth, edits, models, system, trending, wars
from api.schedule import RetrainScheduler
from api.security import signing_key
from api.training import TrainingRunner
from revert_core.config import APP_VERSION, Settings, get_settings
from revert_core.db import get_engine
from revert_core.logging import configure_logging, get_logger

log = get_logger("api")

REPO_ROOT = Path(__file__).resolve().parents[4]


def create_app(
    settings: Settings | None = None,
    engine: Engine | None = None,
    diffs: DiffSource | None = None,
    metrics_fetch: Fetch | None = None,
    trainer: TrainingRunner | None = None,
    live_feed: bool = True,
) -> FastAPI:
    """App factory. Tests inject the engine and fakes for every outside service;
    ``live_feed=False`` skips the Kafka consumer (the hub still works)."""
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    cfg = settings.api

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db = engine or get_engine()
        runner = trainer or TrainingRunner.for_script(cfg.train_script, REPO_ROOT)
        state = AppState(
            settings=settings,
            engine=db,
            jwt_key=signing_key(cfg, settings.env),
            diffs=diffs or MediaWikiDiffs(settings.wikimedia, cfg),
            health=SystemHealth(
                db,
                cfg.metrics_targets,
                cfg.metrics_timeout_seconds,
                started_at=time.time(),
                fetch=metrics_fetch,
            ),
            hub=LiveHub(cfg.ws_client_queue_size, cfg.ws_dedupe_size),
            trainer=runner,
            scheduler=RetrainScheduler(db, runner, cfg),
        )
        app.state.revert = state
        stop = asyncio.Event()
        background = [
            asyncio.create_task(
                run_health_ticker(
                    state.hub, state.health.snapshot, cfg.ws_health_interval_seconds, stop
                )
            )
        ]
        if live_feed:
            background.append(asyncio.create_task(LiveFeed(settings, state.hub).run(stop)))
        background.append(asyncio.create_task(state.scheduler.run(stop)))
        try:
            yield
        finally:
            stop.set()
            for task in background:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(task, timeout=5)
            await state.diffs.close()
            await state.health.close()

    app = FastAPI(title="Revert API", version=APP_VERSION, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,  # bearer tokens, no cookies
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.get("/healthz", tags=["meta"])
    def healthz() -> dict[str, str]:
        """Liveness probe: the process is up. Does not check dependencies."""
        return {"status": "ok", "version": APP_VERSION}

    for module in (auth, edits, wars, trending, analytics, models, system):
        app.include_router(module.router, prefix="/api")
    app.mount("/metrics", make_asgi_app())
    return app


app = create_app()
