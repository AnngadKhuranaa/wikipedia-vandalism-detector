"""Synthetic data shared by the Stage 2, retrain and benchmark tests.

The bootstrap has Stage 1 signal (anonymous, page-shrinking edits are the
vandalism) and the fake diffs add signal Stage 1 cannot see (profane added
text), so Stage 2 measurably helps. ``db_engine`` is in the root conftest.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text

from revert_core.config import (
    BenchmarkSettings,
    RetrainSettings,
    ScoringSettings,
    Settings,
    Stage2Settings,
    TrainingSettings,
)
from revert_core.features import FEATURE_NAMES, FEATURE_VERSION
from revert_core.revisions import FetchStats
from revert_core.textdiff import TextDiff

SYNTH_T0 = datetime(2026, 11, 1, tzinfo=UTC)


class FakeFetcher:
    """DiffSource: diffs whose added text carries signal Stage 1 cannot see."""

    def __init__(self, labels: Mapping[int, str], seed: int = 0) -> None:
        self.labels = labels
        self.rng = np.random.default_rng(seed)
        self.stats = FetchStats()
        self.calls = 0

    def diffs(self, edits: Sequence[tuple[int, int | None]]) -> dict[int, TextDiff | None]:
        self.calls += 1
        out: dict[int, TextDiff | None] = {}
        for rev, _ in edits:
            bad = self.labels[rev] == "VANDALISM"
            profane = self.rng.uniform() < (0.75 if bad else 0.05)
            added = (
                f"lol {rev % 7} you suck HAHAHA!!!!"
                if profane
                else f"Added a citation to the {rev % 11} journal article."
            )
            out[rev] = None if rev % 97 == 0 else TextDiff(added, "", 5000, 5000 + len(added))
            self.stats.requests += 1
            self.stats.revisions += 2
            self.stats.content_chars += 10_000
        return out


def write_bootstrap(path: Path, n: int = 5_000, seed: int = 1) -> dict[int, str]:
    rng = np.random.default_rng(seed)
    anon = rng.integers(0, 2, n)
    rel = rng.uniform(-1, 0.5, n)
    y = rng.uniform(size=n) < 1 / (1 + np.exp(-(-3 + 1.5 * anon - 2.5 * rel)))
    rows: list[dict[str, Any]] = []
    for i in range(n):
        f = dict.fromkeys(FEATURE_NAMES, 0.0)
        f.update(user_is_anon=float(anon[i]), relative_change=float(rel[i]), hour_of_day=i % 24)
        rows.append(
            {
                "rev_id": 50_000 + i,
                "parent_rev_id": 49_999 + i,
                "page_id": i % 300,
                "ts": SYNTH_T0 + timedelta(seconds=i * 100),
                "label": "VANDALISM" if y[i] else "OK",
                "history_hours": 48.0,
                "feature_version": FEATURE_VERSION,
                **f,
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), path)
    return {int(r["rev_id"]): str(r["label"]) for r in rows}


def synthetic_settings(tmp_path: Path, **retrain: Any) -> Settings:
    return Settings(
        _env_file=None,
        scoring=ScoringSettings(target_precision=0.6, stage2_trigger_threshold=0.05),
        training=TrainingSettings(
            mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            mlflow_artifact_location=str(tmp_path / "mlartifacts"),
            output_dir=str(tmp_path / "models"),
            min_train_positives=20,
            threshold_min_flags=10,
            max_rounds=100,
            early_stopping_rounds=10,
            min_child_samples=20,
        ),
        stage2=Stage2Settings(
            cache_dir=str(tmp_path / "stage2"),
            tfidf_min_df=2,
            c_grid=[0.3, 3.0],
            report_triggers=[0.2],
        ),
        retrain=RetrainSettings(**retrain),
        benchmark=BenchmarkSettings(
            cache_dir=str(tmp_path / "benchmark"),
            sample_size=600,
            lookback_days=30,
            bootstrap_resamples=200,
            request_interval_seconds=0,
        ),
    )


@dataclass
class Synthetic:
    """A bootstrap dataset on disk + settings writing everything under tmp_path."""

    path: Path
    labels: dict[int, str]
    settings: Settings

    def fetcher(self) -> FakeFetcher:
        return FakeFetcher(self.labels)

    def clock(self) -> Any:
        times = iter(SYNTH_T0 + timedelta(days=30, hours=i) for i in range(100))
        return lambda: next(times)


@pytest.fixture
def synth(tmp_path: Path) -> Synthetic:
    path = tmp_path / "dataset.parquet"
    labels = write_bootstrap(path)
    return Synthetic(path, labels, synthetic_settings(tmp_path))


@pytest.fixture
def tdb(db_engine: Engine) -> Engine:
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE model_versions, labels, training_examples, edits, scores"))
    return db_engine
