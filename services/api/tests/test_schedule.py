"""Weekly retraining schedule: due when the newest model is old, retry backoff, no overlap."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from api.main import REPO_ROOT
from api.schedule import SCHEDULER, RetrainScheduler
from api.training import TrainingRunner
from revert_core.config import ApiSettings

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
CFG = ApiSettings(retrain_interval_days=7, retrain_retry_hours=24)


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now


def add_version(engine: Engine, created: datetime) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO model_versions (version, created_at, train_rows, metrics)"
                " VALUES (:v, :c, 1, '{}')"
            ),
            {"v": f"v-{created.isoformat()}", "c": created},
        )


def quick_runner(code: str = "print('ok')") -> TrainingRunner:
    return TrainingRunner(command=[sys.executable, "-c", code], cwd=REPO_ROOT)


@pytest.mark.anyio
async def test_no_model_yet_trains_right_away(api_db: Engine) -> None:
    runner = quick_runner()
    sched = RetrainScheduler(api_db, runner, CFG, clock=Clock())
    assert sched.next_run_at(None) == NOW
    assert await sched.tick()
    assert runner.started_by == SCHEDULER and sched.last_started == NOW
    await runner.wait()


@pytest.mark.anyio
async def test_due_one_interval_after_the_newest_version(api_db: Engine) -> None:
    clock = Clock()
    runner = quick_runner()
    sched = RetrainScheduler(api_db, runner, CFG, clock=clock)
    add_version(api_db, NOW - timedelta(days=3))
    assert sched.describe()["next_run_at"] == NOW + timedelta(days=4)
    assert not await sched.tick()
    clock.now = NOW + timedelta(days=4)
    assert await sched.tick()
    await runner.wait()


@pytest.mark.anyio
async def test_failed_run_waits_for_the_retry_delay(api_db: Engine) -> None:
    clock = Clock()
    runner = quick_runner("raise SystemExit(1)")
    sched = RetrainScheduler(api_db, runner, CFG, clock=clock)
    add_version(api_db, NOW - timedelta(days=8))
    assert await sched.tick()
    await runner.wait()
    assert runner.status == "failed"
    attempt = runner.started_at
    assert attempt is not None
    # No new version: next try only after the retry delay, not at the next check.
    clock.now = attempt + timedelta(hours=1)
    assert not await sched.tick()
    assert sched.describe()["next_run_at"] == attempt + timedelta(hours=24)
    clock.now = attempt + timedelta(hours=24)
    assert await sched.tick()
    await runner.wait()


@pytest.mark.anyio
async def test_never_overlaps_a_running_job_and_can_be_disabled(api_db: Engine) -> None:
    runner = quick_runner("import time; time.sleep(0.3)")
    await runner.start("alice@revert.test")  # manual run in progress
    sched = RetrainScheduler(api_db, runner, CFG, clock=Clock())
    assert not await sched.tick()
    await runner.wait()

    off = RetrainScheduler(
        api_db, quick_runner(), CFG.model_copy(update={"retrain_schedule_enabled": False})
    )
    assert not await off.tick() and off.describe()["next_run_at"] is None


def test_training_status_reports_the_schedule(client: TestClient) -> None:
    body = client.get("/api/models/train").json()
    # The test app runs with the schedule disabled (see conftest).
    assert body["schedule"] == {
        "enabled": False,
        "interval_days": 7.0,
        "next_run_at": None,
        "last_scheduled_at": None,
    }
