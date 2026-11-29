"""Shared pytest fixtures.

DB tests run against a throwaway database (``revert_test`` next to the dev
database, or ``REVERT_TEST_DB_URL``) migrated to head with Alembic, so they
exercise the real hypertables and constraints. They are skipped if Postgres is
not reachable (start it with ``docker compose -f infra/docker-compose.yml up -d``).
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
        pytest.skip(f"TimescaleDB not reachable for DB tests: {exc.orig}")
    finally:
        admin.dispose()

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.attributes["db_url"] = url.render_as_string(hide_password=False)
    command.upgrade(cfg, "head")

    engine = create_engine(url)
    yield engine
    engine.dispose()
