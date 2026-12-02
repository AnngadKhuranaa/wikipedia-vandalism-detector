"""API test fixtures: the app wired to the test database and fakes for MediaWiki,
the services' metrics endpoints, Kafka and the training script.

``db_engine`` (migrated throwaway database) is in the root conftest.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import Engine, text

from api.main import REPO_ROOT, create_app
from api.seed import seed
from api.testing import TARGETS, Data, FakeDiffs, FakeMetrics
from api.training import TrainingRunner
from revert_core.config import ApiSettings, Settings


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def api_db(db_engine: Engine) -> Engine:
    with db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE edits, scores, labels, reviewers, edit_wars, spikes, model_versions,"
                " training_examples RESTART IDENTITY"
            )
        )
    return db_engine


@pytest.fixture
def settings() -> Settings:
    return Settings(
        api=ApiSettings(
            jwt_secret=SecretStr("test-secret-0123456789abcdef0123456789"),
            metrics_targets=TARGETS,
            cors_origins=["https://revert.example.app"],
            # Scheduler tests drive RetrainScheduler directly.
            retrain_schedule_enabled=False,
        )
    )


@pytest.fixture
def diffs() -> FakeDiffs:
    return FakeDiffs()


@pytest.fixture
def fake_metrics() -> FakeMetrics:
    return FakeMetrics()


@pytest.fixture
def trainer() -> TrainingRunner:
    return TrainingRunner(command=[sys.executable, "-c", "print('trained ok')"], cwd=REPO_ROOT)


@pytest.fixture
def app(
    api_db: Engine,
    settings: Settings,
    diffs: FakeDiffs,
    fake_metrics: FakeMetrics,
    trainer: TrainingRunner,
) -> FastAPI:
    return create_app(
        settings=settings,
        engine=api_db,
        diffs=diffs,
        metrics_fetch=fake_metrics,
        trainer=trainer,
        live_feed=False,
    )


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as c:  # runs the lifespan
        yield c


# ---- reviewers ------------------------------------------------------------------------


@pytest.fixture
def reviewers(api_db: Engine) -> dict[str, str]:
    """Two seeded accounts: email -> password."""
    created = seed(api_db, ["alice@revert.test", "bob@revert.test"], reset=False)
    return {e: p for e, p in created.items() if p is not None}


@pytest.fixture
def auth_header(client: TestClient, reviewers: dict[str, str]) -> Callable[[str], dict[str, str]]:
    def header(email: str = "alice@revert.test") -> dict[str, str]:
        r = client.post("/api/auth/login", json={"email": email, "password": reviewers[email]})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    return header


@pytest.fixture
def data(api_db: Engine) -> Data:
    return Data(api_db)
