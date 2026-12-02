"""Train, evaluate and (maybe) promote the Stage 1 LightGBM model (SPEC §8).

    python ml/train.py                     # train; promote if it passes the gate
    python ml/train.py --no-promote        # train + record, never activate
    python ml/train.py --bootstrap PATH    # another bootstrap dataset.parquet

**Dataset.** Bootstrap rows (``ml/bootstrap_dataset.py``) + live
``training_examples`` (labeler), labelled rows only. A rev_id present in both
keeps the live row: its features are the snapshot the worker actually scored
with. Bootstrap rows inside the warm-up (``training.bootstrap_min_history_hours``)
are dropped because their rolling counts are undercounted. Reviewer labels
override auto labels: per edit the latest VANDALISM / OK reviewer verdict wins;
UNSURE does not override (the auto label remains the best evidence).

**Split.** Time-based only: ``[train | validation | holdout]``, oldest to newest.
Rows sharing a timestamp stay on one side. Validation is used for early stopping
and the threshold. The holdout is used only for reporting and the promotion gate.

**Model.** LightGBM binary, early-stopped on validation PR-AUC. Class
imbalance (~4 % positives): the positive-class weight is *measured*, not
assumed. Unless ``training.scale_pos_weight`` fixes it, one model is trained per
weight in {1, sqrt(n_neg/n_pos), n_neg/n_pos} and the best validation PR-AUC
wins. Up-weighting inflates the scores, and the analytic fix (logit - ln weight)
assumes the trees converged on the weighted loss, which early stopping
prevents. So scores are recalibrated with Platt scaling, ``sigmoid(a * raw + b)``,
fitted on the validation slice. The map is monotone: ranking and PR-AUC are
unchanged. Calibration on the holdout checks the result.

**Threshold.** Lowest validation threshold whose precision reaches
``scoring.target_precision`` while flagging at least ``training.threshold_min_flags``
edits (max recall at the target). Otherwise the most precise threshold with that
many flags, and the report says the target was not reachable.

**Metrics (holdout).** PR-AUC, ROC-AUC, precision@top-k per UTC day, precision /
recall at the threshold, Brier score, ECE and reliability bins. Each is shown for
the candidate, the rule score v0 and the active model, all on the same rows.

**Promotion gate.** The incumbent (active model, or rules-v0 if none) is
re-scored on *this* holdout. Stored metrics from an older holdout are not
comparable. The candidate is promoted if
``PR-AUC >= incumbent + training.promotion_min_pr_auc_delta``. Recording the
version and flipping ``is_active`` is one transaction under an advisory lock.
If another run changed the active model in the meantime, nothing is promoted.

Every run goes to MLflow (params, metrics, report, model in the registry,
alias ``champion`` on promotion) and to ``model_versions`` (metrics, serving
parameters, the model text the worker loads, promotion decision).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sqlalchemy import Engine, insert, select, text, update

from revert_core.config import Settings, TrainingSettings, get_settings
from revert_core.db import get_engine
from revert_core.features import FEATURE_NAMES, FEATURE_VERSION, Stage1Features
from revert_core.logging import configure_logging, get_logger
from revert_core.model import FloatArray, IncompatibleModelError, Stage1Model
from revert_core.rules import RuleScorer
from revert_core.tables import ModelVersionRow

log = get_logger("ml.train")

POSITIVE = "VANDALISM"
FEATURES = list(FEATURE_NAMES)
COLUMNS = ["rev_id", "ts", "label", "source", *FEATURES]
MODEL_KIND = "lgbm-s1"
# pg_advisory_xact_lock key serialising promotions ("REVT").
PROMOTION_LOCK_KEY = 0x52455654
# Holdout rows used for mean |SHAP| feature importance (TreeSHAP is O(rows*trees)).
IMPORTANCE_SAMPLE = 50_000

IntArray = np.ndarray[Any, np.dtype[np.int64]]


# ---- dataset -------------------------------------------------------------------


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})


def load_bootstrap(path: Path, min_history_hours: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Labelled bootstrap rows past the warm-up, in COLUMNS shape."""
    if not path.exists():
        log.warning("no bootstrap dataset at %s; training on live examples only", path)
        return _empty(), {"path": str(path), "rows": 0}
    cols = ["rev_id", "ts", "label", "history_hours", "feature_version", *FEATURES]
    df = pd.read_parquet(path, columns=cols)
    stats: dict[str, Any] = {"path": str(path), "rows": len(df)}
    df = df[df["label"].notna()]
    stats["labelled"] = len(df)
    df = df[df["feature_version"] == FEATURE_VERSION]
    stats["current_feature_version"] = len(df)
    df = df[df["history_hours"] >= min_history_hours]
    stats["after_warmup"] = len(df)
    stats["min_history_hours"] = min_history_hours
    return df.assign(source="bootstrap")[COLUMNS], stats


_TRAINING_EXAMPLES_SQL = text(
    "SELECT rev_id, ts, label, features, feature_version FROM training_examples"
)


def load_training_examples(engine: Engine) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Live labelled edits (labeler) whose feature snapshot matches this code."""
    with engine.connect() as conn:
        rows = conn.execute(_TRAINING_EXAMPLES_SQL).all()
    records = [
        {
            "rev_id": r.rev_id,
            "ts": r.ts,
            "label": r.label,
            "source": "live",
            **{n: r.features[n] for n in FEATURES},
        }
        for r in rows
        if r.feature_version == FEATURE_VERSION and all(n in r.features for n in FEATURES)
    ]
    stats = {"rows": len(rows), "current_feature_version": len(records)}
    return (pd.DataFrame.from_records(records, columns=COLUMNS) if records else _empty()), stats


# Latest decisive reviewer verdict per edit (UNSURE never overrides).
_REVIEWER_SQL = text(
    """
    SELECT DISTINCT ON (rev_id) rev_id, label FROM labels
    WHERE source = 'REVIEWER' AND label <> 'UNSURE'
    ORDER BY rev_id, created_at DESC, id DESC
    """
)


def load_reviewer_labels(engine: Engine) -> dict[int, str]:
    with engine.connect() as conn:
        return {int(r.rev_id): str(r.label) for r in conn.execute(_REVIEWER_SQL)}


def assemble(
    bootstrap: pd.DataFrame, live: pd.DataFrame, reviewer: Mapping[int, str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One time-ordered frame: live wins over bootstrap, reviewer over auto label."""
    frames = [f for f in (live, bootstrap) if len(f)]
    df = pd.concat(frames, ignore_index=True) if frames else _empty()
    before = len(df)
    df = df.drop_duplicates("rev_id", keep="first").reset_index(drop=True)
    review = df["rev_id"].map(reviewer)
    has_review = review.notna()
    flips = int((has_review & (review != df["label"])).sum())
    df["auto_label"] = df["label"]
    df["label"] = review.where(has_review, df["label"])
    df["label_source"] = np.where(has_review, "REVIEWER", "AUTO_REVERT")
    df["y"] = (df["label"] == POSITIVE).astype(np.int64)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df[FEATURES] = df[FEATURES].astype(np.float64)
    df = df.sort_values(["ts", "rev_id"], kind="stable").reset_index(drop=True)
    stats: dict[str, Any] = {
        "rows": len(df),
        "by_source": {str(k): int(v) for k, v in df["source"].value_counts().items()},
        "duplicates_dropped": before - len(df),
        "reviewer_labels": len(reviewer),
        "reviewer_applied": int(has_review.sum()),
        "reviewer_flipped": flips,
        # Reviewed edits not labelled/copied yet (the labeler waits 48 h).
        "reviewer_without_example": len(reviewer) - int(has_review.sum()),
        "positives": int(df["y"].sum()),
        "positive_rate": _ratio(int(df["y"].sum()), len(df)),
        "ts_min": df["ts"].min().isoformat() if len(df) else None,
        "ts_max": df["ts"].max().isoformat() if len(df) else None,
    }
    return df, stats


def _ratio(a: float, b: float) -> float | None:
    return round(a / b, 6) if b else None


# ---- time-based split ----------------------------------------------------------


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    holdout: pd.DataFrame

    def describe(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name in ("train", "valid", "holdout"):
            part: pd.DataFrame = getattr(self, name)
            pos = int(part["y"].sum())
            out[name] = {
                "rows": len(part),
                "positives": pos,
                "positive_rate": _ratio(pos, len(part)),
                "from": part["ts"].min().isoformat(),
                "to": part["ts"].max().isoformat(),
            }
        return out


def time_split(df: pd.DataFrame, valid_fraction: float, holdout_fraction: float) -> Split:
    """Oldest rows train, then validation, newest rows holdout. ``df`` sorted by ts."""
    if valid_fraction + holdout_fraction >= 1:
        raise ValueError("validation_fraction + holdout_fraction must be < 1")
    n = len(df)
    ts = df["ts"]

    def tail_start(fraction: float) -> int:
        i = min(max(round(n * (1 - fraction)), 1), n - 1)
        # Move back to the first row with that timestamp: ties stay together.
        return int(ts.searchsorted(ts.iloc[i], side="left"))

    h = tail_start(holdout_fraction)
    v = tail_start(holdout_fraction + valid_fraction)
    if not 0 < v < h < n:
        raise SystemExit(f"too little data for a train/validation/holdout split ({n} rows)")
    return Split(df.iloc[:v], df.iloc[v:h], df.iloc[h:])


def xy(part: pd.DataFrame) -> tuple[FloatArray, IntArray]:
    return part[FEATURES].to_numpy(np.float64), part["y"].to_numpy(np.int64)


# ---- training ------------------------------------------------------------------


def candidate_weights(y: IntArray, override: float | None) -> list[float]:
    """Positive-class weights to try: the configured one, else none / sqrt / balanced."""
    if override is not None:
        return [override]
    pos = int(y.sum())
    balanced = (len(y) - pos) / pos
    return sorted({1.0, round(math.sqrt(balanced), 3), round(balanced, 3)})


def lgb_params(cfg: TrainingSettings, weight: float) -> dict[str, Any]:
    return {
        "objective": "binary",
        "metric": "average_precision",  # = PR-AUC, the gate metric, for early stopping
        "scale_pos_weight": weight,
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "min_child_samples": cfg.min_child_samples,
        "feature_fraction": cfg.feature_fraction,
        "bagging_fraction": cfg.bagging_fraction,
        "bagging_freq": 1,
        "lambda_l2": cfg.lambda_l2,
        "seed": cfg.seed,
        "deterministic": True,
        "verbose": -1,
    }


@dataclass(frozen=True)
class FitResult:
    model_text: str  # best iteration only: exactly what is stored and served
    weight: float
    best_iteration: int
    best_valid_pr_auc: float
    params: dict[str, Any]
    # Every class weight tried: weight, trees, validation PR-AUC.
    weight_search: list[dict[str, float]]


def fit(split: Split, cfg: TrainingSettings) -> FitResult:
    """Train once per candidate class weight; keep the best on validation PR-AUC.

    Reweighting is a hypothesis, not a given: on boosted trees it often costs
    ranking quality, so it is measured on validation (the holdout stays unseen).
    """
    x_tr, y_tr = xy(split.train)
    x_va, y_va = xy(split.valid)
    train_set = lgb.Dataset(x_tr, y_tr, feature_name=FEATURES, free_raw_data=False)
    # Validation is unweighted: early stopping sees the real PR-AUC.
    valid_set = lgb.Dataset(x_va, y_va, reference=train_set, free_raw_data=False)
    best: FitResult | None = None
    search: list[dict[str, float]] = []
    for weight in candidate_weights(y_tr, cfg.scale_pos_weight):
        params = lgb_params(cfg, weight)
        booster = lgb.train(
            params,
            train_set,
            num_boost_round=cfg.max_rounds,
            valid_sets=[valid_set],
            valid_names=["valid"],
            callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
        )
        trees = booster.best_iteration or booster.current_iteration()
        score = float(booster.best_score["valid"]["average_precision"])
        search.append({"weight": weight, "trees": trees, "valid_pr_auc": score})
        log.info("weight %.3f: %d trees, validation PR-AUC %.4f", weight, trees, score)
        if best is None or score > best.best_valid_pr_auc:
            best = FitResult(
                booster.model_to_string(num_iteration=trees), weight, trees, score, params, []
            )
    if best is None:  # candidate_weights is never empty
        raise RuntimeError("no class weight to train with")
    return FitResult(
        best.model_text,
        best.weight,
        best.best_iteration,
        best.best_valid_pr_auc,
        best.params,
        search,
    )


def fit_platt(raw: FloatArray, y: IntArray) -> tuple[float, float]:
    """(a, b) of P(y=1) = sigmoid(a * raw + b), by (practically) unpenalised logistic fit."""
    lr = LogisticRegression(C=1e6, max_iter=1_000).fit(raw.reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


# ---- threshold -----------------------------------------------------------------


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    precision: float
    recall: float
    flags: int
    target_precision: float
    met_target: bool


def choose_threshold(y: IntArray, p: FloatArray, target: float, min_flags: int) -> ThresholdChoice:
    """Flag if ``p >= threshold``. Max recall subject to precision >= target."""
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    flags = np.arange(1, len(ps) + 1)
    tp = np.cumsum(ys)
    precision = tp / flags
    recall = tp / max(int(ys.sum()), 1)
    # A threshold can only sit at the last row of a run of equal scores.
    boundary = np.r_[ps[:-1] != ps[1:], True]
    candidates = boundary & (flags >= min_flags)
    if not candidates.any():  # tiny validation set
        candidates = boundary
    reaching = candidates & (precision >= target)
    if reaching.any():
        i = int(np.flatnonzero(reaching)[-1])  # most flags = lowest threshold
        met = True
    else:
        idx = np.flatnonzero(candidates)
        best = precision[idx].max()
        i = int(idx[precision[idx] == best][-1])
        met = False
    return ThresholdChoice(
        threshold=float(ps[i]),
        precision=float(precision[i]),
        recall=float(recall[i]),
        flags=int(flags[i]),
        target_precision=target,
        met_target=met,
    )


# ---- metrics -------------------------------------------------------------------


def precision_at_k_per_day(
    y: IntArray, p: FloatArray, ts: pd.Series, k: int
) -> list[dict[str, Any]]:
    """Per UTC day: of the k highest-scored edits, the fraction that were vandalism.

    That is what a patroller working the top of the queue each day sees.
    """
    frame = pd.DataFrame({"y": y, "p": p, "day": ts.dt.tz_convert(UTC).dt.date.to_numpy()})
    out = []
    for day, g in frame.groupby("day", sort=True):
        top = g.nlargest(k, "p", keep="first")
        out.append(
            {
                "day": str(day),
                "edits": len(g),
                "positives": int(g["y"].sum()),
                "k": len(top),
                "precision": float(top["y"].mean()),
            }
        )
    return out


def calibration(y: IntArray, p: FloatArray, bins: int) -> dict[str, Any]:
    """Brier score, expected calibration error and equal-count reliability bins."""
    order = np.argsort(p, kind="stable")
    table = []
    ece = 0.0
    for chunk in np.array_split(order, bins):
        if not len(chunk):
            continue
        mean_p, frac = float(p[chunk].mean()), float(y[chunk].mean())
        ece += len(chunk) / len(p) * abs(mean_p - frac)
        table.append(
            {
                "n": len(chunk),
                "p_min": round(float(p[chunk].min()), 6),
                "p_max": round(float(p[chunk].max()), 6),
                "mean_predicted": round(mean_p, 6),
                "observed_rate": round(frac, 6),
            }
        )
    return {"brier": float(np.mean((p - y) ** 2)), "ece": ece, "bins": table}


def pr_curve(y: IntArray, p: FloatArray, points: int) -> list[dict[str, float]]:
    """Precision/recall curve for the Model page, downsampled to ~``points``.

    Points are picked evenly along recall (where the curve's shape is), and
    the end points are always kept, so the stored JSON stays small however
    large the holdout is.
    """
    if not y.sum():
        return []
    precision, recall, thresholds = precision_recall_curve(y, p)
    # precision/recall have one more entry than thresholds (recall 0, precision 1).
    thresholds = np.append(thresholds, 1.0)
    keep: list[int] = []
    for target in np.linspace(0.0, 1.0, points):
        i = int(np.argmin(np.abs(recall - target)))
        if not keep or keep[-1] != i:
            keep.append(i)
    keep = sorted(set(keep) | {0, len(recall) - 1})
    return [
        {
            "recall": round(float(recall[i]), 5),
            "precision": round(float(precision[i]), 5),
            "threshold": round(float(thresholds[i]), 6),
        }
        for i in sorted(keep, key=lambda j: recall[j])
    ]


def evaluate(
    y: IntArray,
    p: FloatArray,
    ts: pd.Series,
    threshold: float,
    k: int,
    bins: int,
    curve_points: int = 100,
) -> dict[str, Any]:
    flagged = p >= threshold
    tp = int((flagged & (y == 1)).sum())
    n_flag, pos = int(flagged.sum()), int(y.sum())
    per_day = precision_at_k_per_day(y, p, ts, k)
    return {
        "rows": len(y),
        "positives": pos,
        "base_rate": _ratio(pos, len(y)),
        "pr_auc": float(average_precision_score(y, p)) if pos else None,
        "roc_auc": float(roc_auc_score(y, p)) if 0 < pos < len(y) else None,
        f"precision_at_{k}_daily_mean": float(np.mean([d["precision"] for d in per_day])),
        "precision_at_k_per_day": per_day,
        "k": k,
        "threshold": threshold,
        "flags": n_flag,
        "flag_rate": _ratio(n_flag, len(y)),
        "precision_at_threshold": _ratio(tp, n_flag),
        "recall_at_threshold": _ratio(tp, pos),
        "calibration": calibration(y, p, bins),
        "pr_curve": pr_curve(y, p, curve_points),
    }


def rule_scores(df: pd.DataFrame, settings: Settings) -> FloatArray:
    """rules-v0 on the same rows, through the same RuleScorer the worker uses."""
    scorer = RuleScorer(settings.rules, settings.scoring)
    out = np.empty(len(df), dtype=np.float64)
    for i, values in enumerate(df[FEATURES].itertuples(index=False, name=None)):
        kwargs: dict[str, Any] = dict(zip(FEATURES, values, strict=True))
        out[i] = scorer.score(Stage1Features(**kwargs)).score
    return out


def shap_importance(model: Stage1Model, x: FloatArray, seed: int) -> dict[str, float]:
    """Mean |SHAP| per feature (log-odds) on a holdout sample, largest first."""
    if len(x) > IMPORTANCE_SAMPLE:
        idx = np.random.default_rng(seed).choice(len(x), IMPORTANCE_SAMPLE, replace=False)
        x = x[idx]
    mean_abs = np.abs(model.shap_values(x)).mean(axis=0)
    ranked = sorted(zip(FEATURES, mean_abs, strict=True), key=lambda t: -t[1])
    return {name: round(float(v), 6) for name, v in ranked}


# ---- promotion gate ------------------------------------------------------------


@dataclass(frozen=True)
class Incumbent:
    version: str
    model: Stage1Model | None  # None: rules-v0, or the active model would not load
    load_error: str | None = None


def load_incumbent(engine: Engine, settings: Settings) -> Incumbent:
    with engine.connect() as conn:
        row = conn.execute(
            select(
                ModelVersionRow.version,
                ModelVersionRow.model_text,
                ModelVersionRow.threshold,
                ModelVersionRow.logit_scale,
                ModelVersionRow.logit_offset,
                ModelVersionRow.feature_version,
            ).where(ModelVersionRow.is_active.is_(True))
        ).one_or_none()
    if row is None:
        return Incumbent(settings.rules.model_version, None)
    try:
        return Incumbent(row.version, Stage1Model.from_row(row, settings.scoring.shap_top_k))
    except IncompatibleModelError as exc:
        return Incumbent(row.version, None, str(exc))


@dataclass(frozen=True)
class Promotion:
    promoted: bool
    reason: str
    incumbent: str
    incumbent_pr_auc: float | None
    candidate_pr_auc: float
    min_delta: float


def decide_promotion(
    candidate_pr_auc: float,
    incumbent: str,
    incumbent_pr_auc: float | None,
    min_delta: float,
    allowed: bool = True,
    disabled_reason: str = "promotion disabled (--no-promote)",
) -> Promotion:
    def result(promoted: bool, reason: str) -> Promotion:
        return Promotion(promoted, reason, incumbent, incumbent_pr_auc, candidate_pr_auc, min_delta)

    if not allowed:
        return result(False, disabled_reason)
    if incumbent_pr_auc is None:
        return result(True, f"incumbent {incumbent} cannot be scored on this holdout")
    bar = incumbent_pr_auc + min_delta
    if candidate_pr_auc >= bar:
        return result(
            True,
            f"holdout PR-AUC {candidate_pr_auc:.4f} >= {incumbent} {incumbent_pr_auc:.4f}"
            + (f" + {min_delta:.4f}" if min_delta else ""),
        )
    return result(
        False,
        f"holdout PR-AUC {candidate_pr_auc:.4f} < {incumbent} {incumbent_pr_auc:.4f}"
        + (f" + {min_delta:.4f}" if min_delta else ""),
    )


def save_model_version(
    engine: Engine, row: dict[str, Any], promotion: Promotion, expected_active: str | None
) -> Promotion:
    """Insert the version; if promoted, make it the only active one. One transaction.

    The advisory lock serialises concurrent training runs. If the active model
    is no longer the one we compared against, nothing is promoted.
    """
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": PROMOTION_LOCK_KEY})
        active = conn.execute(
            select(ModelVersionRow.version).where(ModelVersionRow.is_active.is_(True))
        ).scalar_one_or_none()
        if promotion.promoted and active != expected_active:
            promotion = Promotion(
                False,
                f"active model changed during training ({expected_active} -> {active})",
                promotion.incumbent,
                promotion.incumbent_pr_auc,
                promotion.candidate_pr_auc,
                promotion.min_delta,
            )
        if promotion.promoted:
            conn.execute(
                update(ModelVersionRow)
                .where(ModelVersionRow.is_active.is_(True))
                .values(is_active=False)
            )
        conn.execute(
            insert(ModelVersionRow).values(
                **row, is_active=promotion.promoted, promotion=asdict(promotion)
            )
        )
    return promotion


# ---- MLflow --------------------------------------------------------------------


def flat_metrics(metrics: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """Scalar leaves of a nested dict as MLflow metric names (lists skipped)."""
    out: dict[str, float] = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flat_metrics(value, f"{name}."))
        elif isinstance(value, bool) or (isinstance(value, int | float) and math.isfinite(value)):
            out[name] = float(value)
    return out


def setup_mlflow(cfg: TrainingSettings) -> None:
    import mlflow

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    if mlflow.get_experiment_by_name(cfg.mlflow_experiment) is None:
        artifacts = Path(cfg.mlflow_artifact_location).resolve().as_uri()
        mlflow.create_experiment(cfg.mlflow_experiment, artifact_location=artifacts)
    mlflow.set_experiment(cfg.mlflow_experiment)


# ---- run -----------------------------------------------------------------------


def model_version_name(now: datetime) -> str:
    return f"{MODEL_KIND}-{now.astimezone(UTC):%Y%m%dT%H%M%SZ}"


def train(
    settings: Settings,
    engine: Engine,
    bootstrap_path: Path,
    allow_promotion: bool = True,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    hold_reason: str | None = None,
) -> dict[str, Any]:
    """The whole run; returns the result dict the report is rendered from.

    ``hold_reason``: record the version but do not promote it, with this reason
    (ml/retrain.py: the gate is applied to the two-stage model built on it).
    """
    import mlflow
    import mlflow.lightgbm

    cfg = settings.training
    started = now()
    version = model_version_name(started)

    bootstrap, bootstrap_stats = load_bootstrap(bootstrap_path, cfg.bootstrap_min_history_hours)
    live, live_stats = load_training_examples(engine)
    reviewer = load_reviewer_labels(engine)
    df, data_stats = assemble(bootstrap, live, reviewer)
    data_stats.update(bootstrap=bootstrap_stats, live=live_stats)
    log.info("dataset: %d rows, %d positives", data_stats["rows"], data_stats["positives"])

    split = time_split(df, cfg.validation_fraction, cfg.holdout_fraction)
    for name, part in (("train", split.train), ("valid", split.valid), ("holdout", split.holdout)):
        if int(part["y"].sum()) == 0:
            raise SystemExit(f"{name} slice has no positives; need more labelled data")
    if int(split.train["y"].sum()) < cfg.min_train_positives:
        raise SystemExit(
            f"only {int(split.train['y'].sum())} positives in the training slice "
            f"(training.min_train_positives = {cfg.min_train_positives})"
        )

    fitted = fit(split, cfg)
    top_k = settings.scoring.shap_top_k
    # Evaluate the model as it will be served: rebuilt from the stored text.
    model = Stage1Model.from_text(version, fitted.model_text, 1.0, top_k=top_k)
    x_va, y_va = xy(split.valid)
    logit_scale, logit_offset = fit_platt(model.booster_scores(x_va), y_va)
    model.logit_scale, model.logit_offset = logit_scale, logit_offset
    choice = choose_threshold(
        y_va, model.predict_proba(x_va), settings.scoring.target_precision, cfg.threshold_min_flags
    )
    model.threshold = choice.threshold

    x_ho, y_ho = xy(split.holdout)
    ts_ho = split.holdout["ts"]
    k, bins, pts = cfg.precision_at_k, cfg.calibration_bins, cfg.pr_curve_points
    candidate = evaluate(y_ho, model.predict_proba(x_ho), ts_ho, choice.threshold, k, bins, pts)
    rules_v0 = evaluate(
        y_ho,
        rule_scores(split.holdout, settings),
        ts_ho,
        settings.rules.flag_threshold,
        k,
        bins,
        pts,
    )
    incumbent = load_incumbent(engine, settings)
    if incumbent.model is not None:
        incumbent_eval: dict[str, Any] | None = evaluate(
            y_ho,
            incumbent.model.predict_proba(x_ho),
            ts_ho,
            incumbent.model.threshold,
            k,
            bins,
            pts,
        )
    elif incumbent.load_error is None:  # no active model: rules-v0 is the incumbent
        incumbent_eval = rules_v0
    else:
        incumbent_eval = None
    promotion = decide_promotion(
        candidate["pr_auc"],
        incumbent.version,
        incumbent_eval["pr_auc"] if incumbent_eval else None,
        cfg.promotion_min_pr_auc_delta,
        allowed=allow_promotion and hold_reason is None,
        **({"disabled_reason": hold_reason} if hold_reason else {}),
    )
    expected_active = (
        None if incumbent.version == settings.rules.model_version else incumbent.version
    )

    metrics: dict[str, Any] = {
        "holdout": candidate,
        "valid": {"pr_auc": fitted.best_valid_pr_auc, "threshold": asdict(choice)},
        # "incumbent" is the active model's evaluation; None if no (loadable) model.
        "baselines": {
            "rules_v0": rules_v0,
            "incumbent": incumbent_eval if incumbent.model is not None else None,
        },
        "feature_importance": shap_importance(model, x_ho, cfg.seed),
        "split": split.describe(),
        "data": data_stats,
        "training": {
            "best_iteration": fitted.best_iteration,
            "scale_pos_weight": fitted.weight,
            "weight_search": fitted.weight_search,
            "logit_scale": logit_scale,
            "logit_offset": logit_offset,
            "feature_version": FEATURE_VERSION,
        },
    }

    setup_mlflow(cfg)
    with mlflow.start_run(run_name=version) as run:
        mlflow.set_tags({"revert.version": version, "revert.model_kind": MODEL_KIND})
        mlflow.log_params(
            {
                **{f"lgbm.{key}": value for key, value in fitted.params.items()},
                "best_iteration": fitted.best_iteration,
                "target_precision": settings.scoring.target_precision,
                "threshold_min_flags": cfg.threshold_min_flags,
                "holdout_fraction": cfg.holdout_fraction,
                "validation_fraction": cfg.validation_fraction,
                "bootstrap_min_history_hours": cfg.bootstrap_min_history_hours,
                "feature_version": FEATURE_VERSION,
                "features": ",".join(FEATURES),
                "train_rows": len(split.train),
            }
        )
        mlflow.log_metrics(
            flat_metrics(
                {
                    "holdout": candidate,
                    "valid": metrics["valid"],
                    "rules_v0": rules_v0,
                    "incumbent": incumbent_eval or {},
                    "importance": metrics["feature_importance"],
                }
            )
        )
        logged = mlflow.lightgbm.log_model(
            model.booster, name="model", registered_model_name=cfg.mlflow_registered_model
        )

        row = {
            "version": version,
            "train_rows": len(split.train),
            "metrics": json.loads(json.dumps(metrics, default=str)),
            "threshold": choice.threshold,
            "logit_scale": logit_scale,
            "logit_offset": logit_offset,
            "feature_version": FEATURE_VERSION,
            "feature_names": FEATURES,
            "model_text": fitted.model_text,
            "mlflow_run_id": run.info.run_id,
        }
        promotion = save_model_version(engine, row, promotion, expected_active)
        if promotion.promoted and logged.registered_model_version is not None:
            mlflow.MlflowClient().set_registered_model_alias(
                cfg.mlflow_registered_model, "champion", str(logged.registered_model_version)
            )

        result = {
            "version": version,
            "created_at": started.isoformat(),
            "mlflow_run_id": run.info.run_id,
            "mlflow_model_version": logged.registered_model_version,
            "promotion": asdict(promotion),
            **metrics,
        }
        report = render_report(result)
        out_dir = Path(cfg.output_dir) / version
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "REPORT.md").write_text(report)
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
        mlflow.log_artifact(str(out_dir / "REPORT.md"))
        mlflow.log_artifact(str(out_dir / "metrics.json"))
        mlflow.log_dict(
            {
                "threshold": choice.threshold,
                "logit_scale": logit_scale,
                "logit_offset": logit_offset,
                "features": FEATURES,
            },
            "serving.json",
        )
        mlflow.set_tags({"revert.promoted": str(promotion.promoted)})
    result["report_path"] = str(out_dir / "REPORT.md")
    return result


# ---- report --------------------------------------------------------------------


def _pct(v: float | None, digits: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{digits}f}%"


def _num(v: float | None, digits: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def render_report(r: Mapping[str, Any]) -> str:
    ho, rules, inc = r["holdout"], r["baselines"]["rules_v0"], r["baselines"]["incumbent"]
    promo, data, split, choice = r["promotion"], r["data"], r["split"], r["valid"]["threshold"]
    k = ho["k"]
    pk = f"precision_at_{k}_daily_mean"
    inc_name = promo["incumbent"]
    show_inc = inc is not None
    sources = ", ".join(f"{n:,} {source}" for source, n in data["by_source"].items())
    lines = [
        f"# Stage 1 model `{r['version']}`: evaluation report",
        "",
        f"**{'PROMOTED' if promo['promoted'] else 'NOT PROMOTED'}**: {promo['reason']}.",
        "",
        "## Data",
        "",
        f"- {data['rows']:,} labelled edits ({sources}), "
        f"{data['ts_min'][:16]} to {data['ts_max'][:16]} UTC",
        f"- positives (VANDALISM = reverted within the label horizon): {data['positives']:,} "
        f"({_pct(data['positive_rate'], 2)})",
        f"- bootstrap: {data['bootstrap'].get('rows', 0):,} rows, "
        f"{data['bootstrap'].get('labelled', 0):,} labelled, "
        f"{data['bootstrap'].get('after_warmup', 0):,} after the "
        f"{data['bootstrap'].get('min_history_hours', 0):g} h warm-up",
        f"- live training_examples: {data['live']['rows']:,}; "
        f"duplicates dropped (live kept): {data['duplicates_dropped']:,}",
        f"- reviewer labels: {data['reviewer_labels']:,} "
        f"({data['reviewer_applied']:,} applied, "
        f"{data['reviewer_flipped']:,} changed the auto label, "
        f"{data['reviewer_without_example']:,} waiting for a training example)",
        "",
        "## Time-based split",
        "",
        "| slice | from (UTC) | to (UTC) | rows | positives | rate |",
        "|---|---|---|---:|---:|---:|",
    ]
    for name in ("train", "valid", "holdout"):
        s = split[name]
        lines.append(
            f"| {name} | {s['from'][:16]} | {s['to'][:16]} | {s['rows']:,} | "
            f"{s['positives']:,} | {_pct(s['positive_rate'], 2)} |"
        )
    t = r["training"]
    lines += [
        "",
        "## Training",
        "",
        f"- LightGBM, early-stopped at {t['best_iteration']} trees "
        f"(validation PR-AUC {_num(r['valid']['pr_auc'])})",
        f"- class imbalance: positive-class weight chosen on validation PR-AUC "
        f"(kept x{t['scale_pos_weight']:g}):",
        "",
        "  | positive weight | trees | validation PR-AUC |",
        "  |---:|---:|---:|",
        *(
            f"  | x{w['weight']:g} | {w['trees']:.0f} | {w['valid_pr_auc']:.4f} |"
            for w in t["weight_search"]
        ),
        "",
        f"- calibration: Platt scaling on validation, "
        f"P = sigmoid({t['logit_scale']:.3f} * raw {t['logit_offset']:+.3f})",
        "",
        "## Threshold (chosen on validation, never on the holdout)",
        "",
        f"- target precision {_pct(choice['target_precision'], 0)}: "
        + (
            "reached"
            if choice["met_target"]
            else "**not reachable** with these features; using the most precise threshold "
            "that still flags enough edits"
        ),
        f"- threshold {choice['threshold']:.4f}: validation precision "
        f"{_pct(choice['precision'])}, recall {_pct(choice['recall'])}, "
        f"{choice['flags']:,} flags",
        "",
        f"## Holdout: newest {split['holdout']['rows']:,} edits, unseen in training",
        "",
        f"Base rate {_pct(ho['base_rate'], 2)}: a random ranking gets PR-AUC of about that much.",
        "",
        f"| metric | candidate | rules-v0 |{f' active `{inc_name}` |' if show_inc else ''}",
        f"|---|---:|---:|{'---:|' if show_inc else ''}",
    ]
    rows: list[tuple[str, str, Callable[[Any], str]]] = [
        ("PR-AUC (gate metric)", "pr_auc", _num),
        ("ROC-AUC", "roc_auc", _num),
        (f"precision@{k} per day (mean)", pk, _pct),
        ("threshold", "threshold", _num),
        ("precision at threshold", "precision_at_threshold", _pct),
        ("recall at threshold", "recall_at_threshold", _pct),
        ("flag rate", "flag_rate", lambda v: _pct(v, 2)),
    ]
    for label, key, fmt in rows:
        extra = f" {fmt(inc.get(key))} |" if show_inc else ""
        lines.append(f"| {label} | {fmt(ho.get(key))} | {fmt(rules.get(key))} |{extra}")
    cal_c, cal_r = ho["calibration"], rules["calibration"]
    extra_b = f" {_num(inc['calibration']['brier'])} |" if show_inc else ""
    extra_e = f" {_num(inc['calibration']['ece'])} |" if show_inc else ""
    lines += [
        f"| Brier score (lower is better) | {_num(cal_c['brier'])} | {_num(cal_r['brier'])} |"
        + extra_b,
        f"| ECE (lower is better) | {_num(cal_c['ece'])} | {_num(cal_r['ece'])} |" + extra_e,
        "",
        "rules-v0 is not a probability, so its Brier score and ECE are only for reference.",
        "",
        f"## Precision@{k} per day (holdout)",
        "",
        "| day (UTC) | edits | positives | candidate | rules-v0 |",
        "|---|---:|---:|---:|---:|",
    ]
    for c, b in zip(ho["precision_at_k_per_day"], rules["precision_at_k_per_day"], strict=True):
        lines.append(
            f"| {c['day']} | {c['edits']:,} | {c['positives']:,} | "
            f"{_pct(c['precision'])} | {_pct(b['precision'])} |"
        )
    lines += [
        "",
        "## Calibration (holdout, equal-count bins)",
        "",
        "| predicted range | mean predicted | observed rate | edits |",
        "|---|---:|---:|---:|",
    ]
    for b in cal_c["bins"]:
        lines.append(
            f"| {b['p_min']:.4f} to {b['p_max']:.4f} | {_pct(b['mean_predicted'], 2)} | "
            f"{_pct(b['observed_rate'], 2)} | {b['n']:,} |"
        )
    lines += [
        "",
        "## Feature importance (mean |SHAP| on the holdout, log-odds)",
        "",
        "| feature | mean abs SHAP |",
        "|---|---:|",
        *(f"| {name} | {v:.4f} |" for name, v in r["feature_importance"].items()),
        "",
        f"MLflow run `{r['mlflow_run_id']}`, registered model version {r['mlflow_model_version']}.",
        "",
    ]
    return "\n".join(lines)


# ---- CLI -----------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "--bootstrap",
        type=Path,
        default=Path(settings.bootstrap.output_dir) / "dataset.parquet",
        help="bootstrap dataset.parquet (missing = live training_examples only)",
    )
    parser.add_argument(
        "--no-promote", action="store_true", help="record the version but never activate it"
    )
    args = parser.parse_args(argv)
    configure_logging(settings.log_level, settings.log_json)
    result = train(settings, get_engine(), args.bootstrap, allow_promotion=not args.no_promote)
    print(render_report(result))
    print(f"report: {result['report_path']}")


if __name__ == "__main__":
    main()
