"""Shared pytest fixtures.

DB tests run against a throwaway database (``revert_test`` next to the dev
database, or ``REVERT_TEST_DB_URL``) migrated to head with Alembic, so they
exercise the real hypertables and constraints. They are skipped if Postgres is
not reachable (start it with ``docker compose -f infra/docker-compose.yml up -d``),
unless ``REVERT_TEST_REQUIRE_DB`` is set (CI), which turns that into a failure.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.exc import OperationalError

from revert_core.config import get_settings

REPO_ROOT = Path(__file__).resolve().parent


def _test_db_url() -> str:
    if url := os.environ.get("REVERT_TEST_DB_URL"):
        return url
    return (
        make_url(get_settings().db.url)
        .set(database="revert_test")
        .render_as_string(hide_password=False)
    )


@pytest.fixture(scope="session")
def db_engine() -> Iterator[Engine]:
    url = make_url(_test_db_url())
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": url.database}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    except OperationalError as exc:
        # CI sets REVERT_TEST_REQUIRE_DB: there a missing database must fail
        # the run, not quietly skip every DB test.
        if os.environ.get("REVERT_TEST_REQUIRE_DB"):
            raise
        pytest.skip(f"TimescaleDB not reachable for DB tests: {exc.orig}")
    finally:
        admin.dispose()

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.attributes["db_url"] = url.render_as_string(hide_password=False)
    command.upgrade(cfg, "head")

    engine = create_engine(url)
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def stage1_model_text() -> str:
    """A small real LightGBM model on the Stage 1 features (anon + blanking = bad)."""
    import lightgbm as lgb
    import numpy as np

    from revert_core.features import FEATURE_NAMES

    rng = np.random.default_rng(0)
    n = 2_000
    x = np.zeros((n, len(FEATURE_NAMES)))
    col = {name: i for i, name in enumerate(FEATURE_NAMES)}
    x[:, col["user_is_anon"]] = rng.integers(0, 2, n)
    x[:, col["relative_change"]] = rng.uniform(-1, 1, n)
    x[:, col["comment_length"]] = rng.integers(0, 80, n)
    logit = -3 + 2 * x[:, col["user_is_anon"]] - 3 * x[:, col["relative_change"]]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 7, "seed": 0},
        lgb.Dataset(x, y, feature_name=list(FEATURE_NAMES)),
        num_boost_round=30,
    )
    return str(booster.model_to_string())
