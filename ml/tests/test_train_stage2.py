"""ml/train_stage2.py: split reuse, vocabulary, diff cache, cost replay, full run."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, select, text

import train as tr
import train_stage2 as t2
from revert_core.config import (
    ScoringSettings,
    Settings,
    Stage2Settings,
    TrainingSettings,
)
from revert_core.features import FEATURE_NAMES, FEATURE_VERSION
from revert_core.revisions import FetchStats
from revert_core.stage2 import TwoStageModel, load_scorer
from revert_core.tables import ModelVersionRow
from revert_core.textdiff import TextDiff

T0 = datetime(2026, 11, 1, tzinfo=UTC)


# ---- units ---------------------------------------------------------------------------


def test_split_like_base_reuses_stage1_boundaries() -> None:
    ts = pd.Series(pd.date_range(T0, periods=10, freq="h"))
    df = pd.DataFrame({"ts": ts, "y": [0, 1] * 5})
    base = {
        "valid": {"from": (T0 + timedelta(hours=6)).isoformat()},
        "holdout": {"from": (T0 + timedelta(hours=8)).isoformat()},
    }
    split = t2.split_like_base(df, base, Settings(_env_file=None))
    assert (len(split.train), len(split.valid), len(split.holdout)) == (6, 2, 2)
    assert split.holdout["ts"].min() == T0 + timedelta(hours=8)


def test_vocabulary_keeps_frequent_ngrams_with_smoothed_idf() -> None:
    docs = [Counter({"ab": 2, "cd": 1}), Counter({"ab": 1}), Counter({"ab": 1, "ef": 1})]
    ngrams, idf = t2.fit_vocabulary(docs, min_df=1, max_features=2)
    assert ngrams == ["ab", "cd"]  # top 2 by document frequency, ties by n-gram
    assert idf[0] == pytest.approx(1.0)  # in every document: ln(4/4) + 1
    assert t2.fit_vocabulary(docs, min_df=2, max_features=10)[0] == ["ab"]


def test_precision_at_matched_points() -> None:
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    assert t2.precision_top_n(y, p, 2) == 1.0
    assert t2.precision_at_recall(y, p, 1.0) == pytest.approx(0.75)
    cmp = t2.compare(y, p, p, 0.65)
    assert cmp["stage1_operating_point"]["flags"] == 3
    assert cmp["stage1_operating_point"]["two_stage_precision_same_flags"] == pytest.approx(2 / 3)


def test_diff_cache_round_trip_and_resume(tmp_path: Path) -> None:
    cache = t2.DiffCache(tmp_path)
    cache.append({1: TextDiff("a", "b", 3, 2), 2: None}, {"requests": 1.0})
    cache.append({3: TextDiff("c", "", 0, 1)}, {"requests": 2.0})
    again = t2.DiffCache(tmp_path).load()
    assert again.diffs == {1: TextDiff("a", "b", 3, 2), 2: None, 3: TextDiff("c", "", 0, 1)}
    assert again.stats == {"requests": 2.0}


def test_simulated_requests_batch_per_window_and_cache_parents() -> None:
    live = pd.DataFrame(
        {
            "rev_id": [11, 12, 13, 21],
            "parent_rev_id": [10, 11, 12, None],
            "ts": [
                T0,
                T0 + timedelta(seconds=0.5),
                T0 + timedelta(seconds=5),
                T0 + timedelta(hours=1),
            ],
        }
    )
    trig = np.array([True, True, True, True])
    out = t2.simulate_requests(live, trig, 1.0, 50, cache_revisions=100)
    # Window 1: {10, 11, 12} in one request; window 2: 13 (12 cached); window 3: 21.
    assert out["requests_per_hour"] == pytest.approx(3.0)
    assert out["revisions_per_hour"] == pytest.approx(5.0)
    tiny_batches = t2.simulate_requests(live, trig, 1.0, 2, cache_revisions=100)
    assert tiny_batches["requests_per_hour"] == pytest.approx(4.0)


# ---- full run --------------------------------------------------------------------------


class FakeFetcher:
    """Diffs whose added text carries signal Stage 1 cannot see."""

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


@pytest.fixture
def tdb(db_engine: Engine) -> Engine:
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE model_versions, labels, training_examples, edits, scores"))
    return db_engine


def bootstrap(path: Path, n: int = 5_000, seed: int = 1) -> dict[int, str]:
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
                "ts": T0 + timedelta(seconds=i * 100),
                "label": "VANDALISM" if y[i] else "OK",
                "history_hours": 48.0,
                "feature_version": FEATURE_VERSION,
                **f,
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), path)
    return {int(r["rev_id"]): str(r["label"]) for r in rows}


def settings(tmp_path: Path) -> Settings:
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
    )


def test_full_run_trains_compares_records_and_promotes(tdb: Engine, tmp_path: Path) -> None:
    boot = tmp_path / "dataset.parquet"
    labels = bootstrap(boot)
    s = settings(tmp_path)
    clock = iter(T0 + timedelta(days=30 + i) for i in range(5))
    stage1 = tr.train(s, tdb, boot, now=lambda: next(clock))
    assert stage1["promotion"]["promoted"]

    fetcher = FakeFetcher(labels)
    result: dict[str, Any] = t2.train_stage2(s, tdb, boot, fetcher=fetcher, now=lambda: next(clock))

    st = result["stage2"]
    assert st["base_version"] == stage1["version"]
    # Same split as Stage 1.
    assert result["split"]["holdout"]["from"] == stage1["split"]["holdout"]["from"]
    # Text carries signal Stage 1 lacks: the two-stage ranking is better.
    assert result["holdout"]["pr_auc"] > result["baselines"]["stage1"]["pr_auc"]
    assert st["triggered_subset"]["two_stage_pr_auc"] > st["triggered_subset"]["stage1_pr_auc"]
    assert result["baselines"]["stage1"]["pr_auc"] == pytest.approx(stage1["holdout"]["pr_auc"])
    op = st["comparison"]["stage1_operating_point"]
    assert op["two_stage_precision_same_flags"] >= op["precision"]
    assert [t["trigger"] for t in st["trigger_sweep"]] == [0.05, 0.2]
    assert result["cost"]["training_fetch"]["requests"] == fetcher.stats.requests
    assert result["cost"]["training_fetch"]["unavailable_edits"] > 0
    assert result["promotion"]["promoted"]
    assert result["promotion"]["incumbent"] == stage1["version"]
    assert "profanity_hits" in result["feature_importance"]
    assert Path(result["report_path"]).read_text().startswith("# Two-stage model")

    with tdb.connect() as conn:
        row = conn.execute(
            select(ModelVersionRow.__table__).where(ModelVersionRow.is_active.is_(True))
        ).one()
    assert row.version == result["version"] and row.stage2_model is not None
    assert row.model_text is not None and row.threshold == result["holdout"]["threshold"]
    served = load_scorer(row)
    assert isinstance(served, TwoStageModel)
    assert served.trigger == 0.05 and served.base_version == stage1["version"]

    # Second run: diffs come from the disk cache (no fetcher), the two-stage
    # incumbent is re-scored with its own Stage 2 on the same holdout -> tie.
    calls = fetcher.calls
    again = t2.train_stage2(s, tdb, boot, fetcher=None, now=lambda: next(clock))
    assert fetcher.calls == calls
    assert again["baselines"]["incumbent"]["pr_auc"] == pytest.approx(result["holdout"]["pr_auc"])
    assert again["promotion"]["promoted"]
    assert again["stage2"]["base_version"] == result["version"]
    assert again["stage2"]["stage1_version"] == stage1["version"]
