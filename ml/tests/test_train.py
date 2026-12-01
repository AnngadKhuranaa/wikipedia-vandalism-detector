"""ml/train.py: dataset assembly, time split, threshold, metrics, promotion gate, full run."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, insert, select, text

import train as tr
from revert_core.config import ScoringSettings, Settings, TrainingSettings
from revert_core.features import FEATURE_NAMES, FEATURE_VERSION
from revert_core.model import Stage1Model
from revert_core.tables import LabelRow, ModelVersionRow, TrainingExampleRow

T0 = datetime(2026, 11, 1, tzinfo=UTC)


def features(**over: float) -> dict[str, float]:
    base = dict.fromkeys(FEATURE_NAMES, 0.0)
    base.update(over)
    return base


def frame(rows: list[dict[str, Any]], source: str) -> pd.DataFrame:
    return pd.DataFrame([{"source": source, **features(), **r} for r in rows], columns=tr.COLUMNS)


# ---- dataset -----------------------------------------------------------------------


def test_assemble_prefers_live_rows_and_reviewer_labels() -> None:
    boot = frame(
        [
            {"rev_id": 1, "ts": T0, "label": "OK", "comment_length": 1.0},
            {"rev_id": 2, "ts": T0 + timedelta(minutes=1), "label": "OK"},
            {"rev_id": 3, "ts": T0 + timedelta(minutes=2), "label": "VANDALISM"},
        ],
        "bootstrap",
    )
    live = frame(
        [{"rev_id": 1, "ts": T0, "label": "OK", "comment_length": 9.0}],
        "live",
    )
    df, stats = tr.assemble(boot, live, {2: "VANDALISM", 3: "VANDALISM", 99: "OK"})

    assert list(df["rev_id"]) == [1, 2, 3]  # time-ordered
    assert df.loc[0, "source"] == "live" and df.loc[0, "comment_length"] == 9.0
    assert list(df["label"]) == ["OK", "VANDALISM", "VANDALISM"]
    assert list(df["y"]) == [0, 1, 1]
    assert list(df["label_source"]) == ["AUTO_REVERT", "REVIEWER", "REVIEWER"]
    assert stats["duplicates_dropped"] == 1
    assert (stats["reviewer_applied"], stats["reviewer_flipped"]) == (2, 1)
    assert stats["reviewer_without_example"] == 1
    assert stats["by_source"] == {"bootstrap": 2, "live": 1}


def test_load_bootstrap_drops_pending_warmup_and_old_feature_versions(tmp_path: Path) -> None:
    rows = [
        # (label, history_hours, feature_version)
        ("OK", 30.0, FEATURE_VERSION),
        ("VANDALISM", 48.0, FEATURE_VERSION),
        (None, 30.0, FEATURE_VERSION),  # horizon not reached
        ("OK", 2.0, FEATURE_VERSION),  # warm-up
        ("OK", 30.0, FEATURE_VERSION - 1),  # stale features
    ]
    table = pa.Table.from_pylist(
        [
            {
                "rev_id": i,
                "ts": T0 + timedelta(hours=i),
                "label": label,
                "history_hours": hist,
                "feature_version": fv,
                **features(),
            }
            for i, (label, hist, fv) in enumerate(rows)
        ]
    )
    pq.write_table(table, tmp_path / "dataset.parquet")
    df, stats = tr.load_bootstrap(tmp_path / "dataset.parquet", min_history_hours=24)
    assert list(df["rev_id"]) == [0, 1]
    assert (stats["rows"], stats["labelled"], stats["after_warmup"]) == (5, 4, 2)


def test_missing_bootstrap_is_not_fatal(tmp_path: Path) -> None:
    df, stats = tr.load_bootstrap(tmp_path / "nope.parquet", 24)
    assert len(df) == 0 and stats["rows"] == 0


# ---- split ---------------------------------------------------------------------------


def timeline(n: int, positives_every: int = 5) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "rev_id": range(n),
            "ts": [T0 + timedelta(minutes=i) for i in range(n)],
            "y": [int(i % positives_every == 0) for i in range(n)],
        }
    )
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def test_time_split_is_ordered_and_sized() -> None:
    split = tr.time_split(timeline(100), valid_fraction=0.1, holdout_fraction=0.2)
    assert (len(split.train), len(split.valid), len(split.holdout)) == (70, 10, 20)
    assert split.train["ts"].max() < split.valid["ts"].min()
    assert split.valid["ts"].max() < split.holdout["ts"].min()


def test_time_split_keeps_equal_timestamps_together() -> None:
    df = timeline(100)
    df.loc[78:82, "ts"] = df.loc[78, "ts"]  # five edits in the same second at the cut
    split = tr.time_split(df, valid_fraction=0.1, holdout_fraction=0.2)
    assert split.valid["ts"].max() < split.holdout["ts"].min()
    assert len(split.holdout) == 22


def test_time_split_needs_enough_rows() -> None:
    with pytest.raises(SystemExit):
        tr.time_split(timeline(2), 0.1, 0.2)
    with pytest.raises(ValueError, match="< 1"):
        tr.time_split(timeline(100), 0.5, 0.5)


# ---- threshold -------------------------------------------------------------------------


def test_threshold_is_the_lowest_reaching_the_target() -> None:
    p = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    y = np.array([1, 1, 1, 0, 1, 0, 0])
    # top-3 precision 1.0, top-5 0.8, top-4 0.75
    choice = tr.choose_threshold(y, p, target=0.8, min_flags=1)
    assert (choice.threshold, choice.flags, choice.met_target) == (0.6, 5, True)
    assert choice.precision == pytest.approx(0.8) and choice.recall == pytest.approx(1.0)


def test_threshold_respects_min_flags() -> None:
    p = np.array([0.9, 0.8, 0.7, 0.6])
    y = np.array([1, 0, 0, 0])
    choice = tr.choose_threshold(y, p, target=0.9, min_flags=2)
    # Only the top-1 reaches 90 %, but that is fewer than 2 flags.
    assert not choice.met_target and choice.flags >= 2


def test_threshold_never_splits_tied_scores() -> None:
    p = np.array([0.9, 0.5, 0.5, 0.5])
    y = np.array([1, 1, 0, 0])
    choice = tr.choose_threshold(y, p, target=0.5, min_flags=1)
    assert choice.threshold == 0.5 and choice.flags == 4  # all ties or none
    assert choice.precision == pytest.approx(0.5)


def test_unreachable_target_falls_back_to_most_precise() -> None:
    p = np.array([0.9, 0.8, 0.7, 0.6])
    y = np.array([0, 1, 0, 1])
    choice = tr.choose_threshold(y, p, target=0.99, min_flags=1)
    assert not choice.met_target
    assert choice.precision == pytest.approx(0.5) and choice.flags == 4  # ties -> more recall


# ---- metrics ---------------------------------------------------------------------------


def test_precision_at_k_per_day() -> None:
    ts = pd.Series(
        pd.to_datetime([T0, T0, T0, T0 + timedelta(days=1), T0 + timedelta(days=1)], utc=True)
    )
    y = np.array([1, 0, 1, 0, 1])
    p = np.array([0.9, 0.8, 0.1, 0.7, 0.2])
    days = tr.precision_at_k_per_day(y, p, ts, k=2)
    assert [(d["day"], d["k"], d["precision"]) for d in days] == [
        ("2026-11-01", 2, 0.5),
        ("2026-11-02", 2, 0.5),
    ]


def test_calibration_of_a_calibrated_model_is_near_zero() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.3, 200_000)
    y = (rng.uniform(size=p.size) < p).astype(np.int64)
    cal = tr.calibration(y, p, bins=10)
    assert cal["ece"] < 0.005
    assert len(cal["bins"]) == 10 and sum(b["n"] for b in cal["bins"]) == p.size
    overconfident = tr.calibration(y, np.minimum(1, p * 3), bins=10)
    assert overconfident["ece"] > 0.1 and overconfident["brier"] > cal["brier"]


def test_evaluate_reports_spec_metrics() -> None:
    ts = pd.Series(pd.to_datetime([T0 + timedelta(hours=i) for i in range(6)], utc=True))
    y = np.array([1, 0, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.3, 0.05])
    m = tr.evaluate(y, p, ts, threshold=0.5, k=100, bins=2)
    assert m["pr_auc"] == pytest.approx(1.0) and m["roc_auc"] == pytest.approx(1.0)
    assert (m["precision_at_threshold"], m["recall_at_threshold"]) == (1.0, 1.0)
    assert m["precision_at_100_daily_mean"] == pytest.approx(2 / 6)
    assert {"brier", "ece", "bins"} <= set(m["calibration"])
    assert m["pr_curve"][-1]["recall"] == 1.0


def test_pr_curve_is_downsampled_and_spans_recall() -> None:
    rng = np.random.default_rng(1)
    p = rng.uniform(size=20_000)
    y = (rng.uniform(size=p.size) < p).astype(np.int64)
    curve = tr.pr_curve(y, p, points=50)
    assert 2 <= len(curve) <= 52
    recalls = [c["recall"] for c in curve]
    assert recalls == sorted(recalls)
    assert recalls[0] == 0.0 and recalls[-1] == 1.0
    assert curve[-1]["precision"] == pytest.approx(y.mean(), abs=1e-3)  # flag everything
    assert all(0 <= c["precision"] <= 1 and 0 <= c["threshold"] <= 1 for c in curve)
    assert tr.pr_curve(np.zeros(5, dtype=np.int64), np.linspace(0, 1, 5), 10) == []


def test_rule_baseline_matches_the_rule_scorer() -> None:
    df = frame(
        [
            {"rev_id": 1, "ts": T0, "label": "OK"},
            {"rev_id": 2, "ts": T0, "label": "OK", "user_is_anon": 1.0, "comment_empty": 1.0},
            {"rev_id": 3, "ts": T0, "label": "OK", "user_is_bot": 1.0, "user_is_anon": 1.0},
        ],
        "bootstrap",
    )
    df[list(FEATURE_NAMES)] = df[list(FEATURE_NAMES)].astype(float)
    s = Settings(_env_file=None)
    expected = [0.0, s.rules.anon_weight + s.rules.empty_comment_weight, 0.0]
    np.testing.assert_allclose(tr.rule_scores(df, s), expected)


# ---- promotion gate ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("candidate", "incumbent", "delta", "allowed", "promoted"),
    [
        (0.30, 0.25, 0.0, True, True),
        (0.25, 0.25, 0.0, True, True),  # ">=": a tie promotes (fresher data)
        (0.24, 0.25, 0.0, True, False),
        (0.26, 0.25, 0.02, True, False),
        (0.30, None, 0.0, True, True),  # incumbent cannot be scored
        (0.90, 0.10, 0.0, False, False),  # --no-promote
    ],
)
def test_decide_promotion(
    candidate: float, incumbent: float | None, delta: float, allowed: bool, promoted: bool
) -> None:
    decision = tr.decide_promotion(candidate, "old", incumbent, delta, allowed)
    assert decision.promoted is promoted
    assert decision.reason


def test_flat_metrics_keeps_finite_scalars() -> None:
    nested = {"a": 1, "b": {"c": 0.5, "d": [1, 2], "e": None, "f": float("nan")}, "g": True}
    assert tr.flat_metrics(nested) == {"a": 1.0, "b.c": 0.5, "g": 1.0}


# ---- full run (DB + MLflow) ----------------------------------------------------------------


@pytest.fixture
def tdb(db_engine: Engine) -> Engine:
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE model_versions, labels, training_examples"))
    return db_engine


def synthetic_bootstrap(path: Path, n: int = 6_000, seed: int = 0) -> None:
    """Six days of edits; anonymous page-shrinking edits are the vandalism."""
    rng = np.random.default_rng(seed)
    anon = rng.integers(0, 2, n)
    rel = rng.uniform(-1, 0.5, n)
    logit = -3.5 + 1.5 * anon - 2.5 * rel
    y = rng.uniform(size=n) < 1 / (1 + np.exp(-logit))
    rows = []
    for i in range(n):
        f = features(
            user_is_anon=float(anon[i]),
            relative_change=float(rel[i]),
            byte_delta=float(rel[i] * 3000),
            abs_delta=float(abs(rel[i] * 3000)),
            hour_of_day=float(i % 24),
        )
        rows.append(
            {
                "rev_id": 10_000 + i,
                "ts": T0 + timedelta(seconds=i * 86.4),
                "label": "VANDALISM" if y[i] else "OK",
                "history_hours": 48.0,
                "feature_version": FEATURE_VERSION,
                **f,  # floats: load_bootstrap casts every feature to float anyway
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), path)


def run_settings(tmp_path: Path, **training: Any) -> Settings:
    return Settings(
        _env_file=None,
        scoring=ScoringSettings(target_precision=0.6),
        training=TrainingSettings(
            mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            mlflow_artifact_location=str(tmp_path / "mlartifacts"),
            output_dir=str(tmp_path / "models"),
            min_train_positives=20,
            threshold_min_flags=10,
            max_rounds=200,
            early_stopping_rounds=20,
            min_child_samples=20,
            **training,
        ),
    )


def test_full_run_trains_records_and_promotes(tdb: Engine, tmp_path: Path) -> None:
    boot = tmp_path / "dataset.parquet"
    synthetic_bootstrap(boot)
    # One live example and a reviewer verdict that flips a bootstrap label.
    with tdb.begin() as conn:
        conn.execute(
            insert(TrainingExampleRow).values(
                rev_id=1,
                ts=T0 + timedelta(days=7),
                page_id=1,
                page_title="P",
                user_name="u",
                user_is_anon=True,
                user_is_bot=False,
                is_minor=False,
                comment="",
                old_len=100,
                new_len=1,
                byte_delta=-99,
                is_revert=False,
                tags=["mw-reverted"],
                features=features(user_is_anon=True, relative_change=-0.99),
                feature_version=FEATURE_VERSION,
                features_model_version="rules-v0",
                label="VANDALISM",
            )
        )
        conn.execute(
            insert(LabelRow).values(
                rev_id=10_000, source="REVIEWER", label="VANDALISM", reviewer_id=1
            )
        )
    settings = run_settings(tmp_path)
    clock = iter([T0 + timedelta(days=30), T0 + timedelta(days=31), T0 + timedelta(days=32)])

    first = tr.train(settings, tdb, boot, now=lambda: next(clock))
    assert first["promotion"]["promoted"]
    assert first["promotion"]["incumbent"] == "rules-v0"
    assert first["holdout"]["pr_auc"] > first["baselines"]["rules_v0"]["pr_auc"]
    assert first["data"]["by_source"] == {"live": 1, "bootstrap": 6_000}
    assert first["data"]["reviewer_applied"] == 1
    assert set(first["feature_importance"]) == set(FEATURE_NAMES)
    search = first["training"]["weight_search"]
    assert len(search) == 3
    assert (
        first["training"]["scale_pos_weight"]
        == max(search, key=lambda w: w["valid_pr_auc"])["weight"]
    )
    assert Path(first["report_path"]).read_text().startswith("# Stage 1 model")

    with tdb.connect() as conn:
        row = conn.execute(select(ModelVersionRow.__table__)).one()
    assert row.is_active and row.version == first["version"]
    assert row.mlflow_run_id == first["mlflow_run_id"]
    assert row.promotion["promoted"] and row.metrics["holdout"]["pr_auc"] > 0
    # What the worker will load scores like the evaluation said.
    served = Stage1Model.from_row(row)
    assert served.threshold == pytest.approx(first["valid"]["threshold"]["threshold"])

    # Same data again: incumbent re-scored on the same holdout -> tie -> promoted.
    second = tr.train(settings, tdb, boot, now=lambda: next(clock))
    assert second["baselines"]["incumbent"]["pr_auc"] == pytest.approx(first["holdout"]["pr_auc"])
    assert second["promotion"]["promoted"]

    # --no-promote records the version but leaves the active one alone.
    third = tr.train(settings, tdb, boot, allow_promotion=False, now=lambda: next(clock))
    assert not third["promotion"]["promoted"]
    with tdb.connect() as conn:
        active = conn.execute(
            select(ModelVersionRow.version).where(ModelVersionRow.is_active.is_(True))
        ).scalar_one()
        total = conn.execute(select(ModelVersionRow.version)).all()
    assert active == second["version"] and len(total) == 3

    import mlflow

    runs = mlflow.search_runs(experiment_names=[settings.training.mlflow_experiment])
    assert len(runs) == 3


def test_promotion_aborts_if_active_model_changed(tdb: Engine, stage1_model_text: str) -> None:
    base = {"train_rows": 1, "metrics": {}, "threshold": 0.5, "model_text": stage1_model_text}
    with tdb.begin() as conn:
        conn.execute(insert(ModelVersionRow).values(version="other", is_active=True, **base))
    decision = tr.decide_promotion(0.9, "rules-v0", 0.1, 0.0)
    final = tr.save_model_version(tdb, {"version": "new", **base}, decision, expected_active=None)
    assert not final.promoted and "changed during training" in final.reason
    with tdb.connect() as conn:
        active = conn.execute(
            select(ModelVersionRow.version).where(ModelVersionRow.is_active.is_(True))
        ).scalar_one()
    assert active == "other"


def test_platt_recovers_a_known_calibration() -> None:
    """Scores that are 2x the true log-odds minus 1 -> a ~ 0.5, b ~ 0.5."""
    rng = np.random.default_rng(0)
    true_logit = rng.normal(-3, 1.5, 100_000)
    y = (rng.uniform(size=true_logit.size) < 1 / (1 + np.exp(-true_logit))).astype(np.int64)
    a, b = tr.fit_platt(2 * true_logit - 1, y)
    assert a == pytest.approx(0.5, abs=0.02) and b == pytest.approx(0.5, abs=0.05)


def test_candidate_weights() -> None:
    y = np.array([1] * 10 + [0] * 90)  # balanced weight 9, sqrt 3
    assert tr.candidate_weights(y, None) == [1.0, 3.0, 9.0]
    assert tr.candidate_weights(y, 2.5) == [2.5]
