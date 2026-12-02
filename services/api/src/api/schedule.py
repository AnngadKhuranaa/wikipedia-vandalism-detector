"""Weekly retraining: start the training pipeline when the newest model is old.

The schedule is "the newest ``model_versions`` row is at least
``retrain_interval_days`` old", checked every ``retrain_check_minutes``. Keying
it off the table instead of a wall-clock cron means:

- it survives API restarts and needs no state of its own;
- a manual run (POST /models/train) resets the clock;
- a fresh deployment with no model trains right away.

A run that started after the newest version and produced none (it failed)
holds the next attempt back by ``retrain_retry_hours``, so a broken pipeline
is retried daily, not every check. Runs go through the same ``TrainingRunner``
as the button, so the two can never overlap.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, func, select
from sqlalchemy.exc import SQLAlchemyError

from api.training import TrainingAlreadyRunningError, TrainingRunner
from revert_core.config import ApiSettings
from revert_core.logging import get_logger
from revert_core.tables import ModelVersionRow

log = get_logger(__name__)

SCHEDULER = "scheduler"


class RetrainScheduler:
    def __init__(
        self,
        engine: Engine,
        trainer: TrainingRunner,
        cfg: ApiSettings,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.engine = engine
        self.trainer = trainer
        self.enabled = cfg.retrain_schedule_enabled
        self.interval = timedelta(days=cfg.retrain_interval_days)
        self.check_seconds = cfg.retrain_check_minutes * 60
        self.retry = timedelta(hours=cfg.retrain_retry_hours)
        self.clock = clock
        self.last_started: datetime | None = None  # last run this scheduler started

    def newest_version_at(self) -> datetime | None:
        with self.engine.connect() as conn:
            newest: datetime | None = conn.execute(
                select(func.max(ModelVersionRow.created_at))
            ).scalar_one()
        return newest

    def next_run_at(self, newest: datetime | None) -> datetime | None:
        """When the next scheduled run is due (may be in the past); None if disabled."""
        if not self.enabled:
            return None
        due = self.clock() if newest is None else newest + self.interval
        attempt = self.trainer.started_at
        if attempt is not None and (newest is None or attempt > newest):
            # Started after the newest version and made none (or is still going).
            due = max(due, attempt + self.retry)
        return due

    async def tick(self) -> bool:
        """Start a run if one is due. True if started."""
        if not self.enabled or self.trainer.status == "running":
            return False
        newest = await asyncio.to_thread(self.newest_version_at)
        due = self.next_run_at(newest)
        if due is None or self.clock() < due:
            return False
        try:
            await self.trainer.start(SCHEDULER)
        except TrainingAlreadyRunningError:
            return False
        self.last_started = self.clock()
        log.info("scheduled retraining started (newest version from %s)", newest)
        return True

    async def run(self, stop: asyncio.Event) -> None:
        if not self.enabled:
            return
        log.info(
            "retraining every %s (checked every %.0f min)", self.interval, self.check_seconds / 60
        )
        while not stop.is_set():
            try:
                await self.tick()
            except SQLAlchemyError as exc:  # database down: try again next check
                log.warning("retrain schedule check failed: %s", exc)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=self.check_seconds)

    def describe(self) -> dict[str, Any]:
        """For GET /models/train."""
        try:
            newest = self.newest_version_at() if self.enabled else None
        except SQLAlchemyError:
            newest = None
        return {
            "enabled": self.enabled,
            "interval_days": self.interval.total_seconds() / 86_400,
            "next_run_at": self.next_run_at(newest),
            "last_scheduled_at": self.last_started,
        }
