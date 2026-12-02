"""Benchmark a model against Wikimedia's Lift Wing revert-risk model (SPEC §8).

    python ml/benchmark.py                  # the active model
    python ml/benchmark.py --version V      # another recorded version
    python ml/benchmark.py --sample 200     # smaller sample

**Sample.** Labelled edits (bootstrap + live ``training_examples``, reviewer
labels override auto labels, as in training) that the model never saw: on or
after the start of its holdout. From those, the newest
``benchmark.lookback_days`` of labelled data, then a seeded random sample of
``benchmark.sample_size``. Random, not stratified, so the base rate (and so
precision) is the one patrollers see.

**Scores.** Ours exactly as served (``revert_core.stage2.load_scorer``): a
two-stage model gets its Stage 2 diffs, fetched in batches through the Stage 2
disk cache. Lift Wing: ``revertrisk-language-agnostic``, one revision per POST
(the API has no batching), serial, paced, backing off on 429/5xx with
Retry-After; answers are cached on disk. Edits Lift Wing cannot score (e.g.
deleted revisions) are dropped from *both* sides, so the comparison is paired.

**Metrics.** PR-AUC, ROC-AUC, precision@k, Brier score, and precision at our
flag volume. ~5 % positives means ~25 vandalism edits in 500, so the PR-AUC
difference comes with a paired bootstrap 95 % interval.

The result is stored in ``model_versions.benchmark`` (shown on the Model page),
logged to the model's MLflow run, and written to ``data/models/<v>/BENCHMARK.md``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sqlalchemy import Engine, select, update

import train as tr
import train_stage2 as t2
from revert_core.backoff import Backoff
from revert_core.config import BenchmarkSettings, Settings, get_settings
from revert_core.db import get_engine
from revert_core.logging import configure_logging, get_logger
from revert_core.mediawiki import RETRYABLE_STATUS, ApiError, retry_after
from revert_core.model import FloatArray, Stage1Model
from revert_core.revisions import DiffSource
from revert_core.stage2 import TwoStageModel, load_scorer
from revert_core.tables import ModelVersionRow

log = get_logger("ml.benchmark")

# Consecutive Lift Wing failures after which the run gives up (service down).
MAX_CONSECUTIVE_FAILURES = 5


# ---- Lift Wing ---------------------------------------------------------------------


@dataclass
class LiftWingStats:
    requests: int = 0
    cached: int = 0
    unscorable: int = 0  # 4xx for this revision (deleted, not found, ...)
    failed: int = 0  # retries exhausted
    retries: int = 0


class LiftWing:
    """Serial, paced revert-risk predictions with a disk cache and backoff."""

    def __init__(
        self,
        http: httpx2.Client,
        cfg: BenchmarkSettings,
        cache_path: Path | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.http = http
        self.cfg = cfg
        self.url = f"{cfg.liftwing_url.rstrip('/')}/{cfg.liftwing_model}:predict"
        self.cache_path = cache_path
        self.sleep = sleep
        self.clock = clock
        self.stats = LiftWingStats()
        self.model_version: str | None = None
        self._last: float | None = None
        self._cache: dict[int, float | None] = {}
        if cache_path is not None and cache_path.exists():
            for line in cache_path.read_text().splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._cache[int(rec["rev_id"])] = rec["p"]
                self.model_version = rec.get("model_version") or self.model_version

    def _pace(self) -> None:
        if self._last is not None:
            wait = self.cfg.request_interval_seconds - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()

    def predict(self, rev_id: int) -> float | None:
        """P(revert) for one revision; None if Lift Wing cannot score it.

        Raises ``ApiError`` when retries are exhausted.
        """
        if rev_id in self._cache:
            self.stats.cached += 1
            return self._cache[rev_id]
        backoff = Backoff(1.0, 60.0)
        body = {"rev_id": rev_id, "lang": self.cfg.lang}
        for attempt in range(self.cfg.max_retries + 1):
            self._pace()
            self.stats.requests += 1
            wait_hint: float | None = None
            try:
                response = self.http.post(self.url, json=body)
            except httpx2.TransportError as exc:
                reason = type(exc).__name__
            else:
                if response.status_code == 200:
                    data = response.json()
                    p = float(data["output"]["probabilities"]["true"])
                    self.model_version = str(data.get("model_version", "")) or None
                    self._remember(rev_id, p)
                    return p
                if response.status_code in RETRYABLE_STATUS:
                    reason, wait_hint = f"HTTP {response.status_code}", retry_after(response)
                else:  # this revision cannot be scored (gone, bad request)
                    self.stats.unscorable += 1
                    log.info("lift wing cannot score %d: HTTP %d", rev_id, response.status_code)
                    self._remember(rev_id, None)
                    return None
            if attempt == self.cfg.max_retries:
                self.stats.failed += 1
                raise ApiError(f"lift wing: giving up on {rev_id} after {attempt + 1}: {reason}")
            self.stats.retries += 1
            delay = backoff.next_delay(wait_hint)
            log.warning("lift wing %d: %s; retrying in %.1fs", rev_id, reason, delay)
            self.sleep(delay)
        raise ApiError("unreachable")  # pragma: no cover

    def _remember(self, rev_id: int, p: float | None) -> None:
        self._cache[rev_id] = p
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a") as fh:
                rec = {"rev_id": rev_id, "p": p, "model_version": self.model_version}
                fh.write(json.dumps(rec) + "\n")

    def predict_many(self, rev_ids: Sequence[int]) -> dict[int, float | None]:
        out: dict[int, float | None] = {}
        consecutive = 0
        for i, rev in enumerate(rev_ids):
            try:
                out[rev] = self.predict(rev)
                consecutive = 0
            except ApiError as exc:
                consecutive += 1
                out[rev] = None
                log.warning("%s", exc)
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    raise ApiError(
                        f"lift wing unavailable ({consecutive} failures in a row)"
                    ) from exc
            if (i + 1) % 100 == 0:
                log.info("lift wing: %d/%d", i + 1, len(rev_ids))
        return out


def make_liftwing(s: Settings) -> LiftWing:
    http = httpx2.Client(
        headers={"User-Agent": s.wikimedia.user_agent}, timeout=s.benchmark.timeout_seconds
    )
    model = s.benchmark.liftwing_model
    return LiftWing(http, s.benchmark, Path(s.benchmark.cache_dir) / f"{model}.jsonl")


# ---- sample + our scores ------------------------------------------------------------------


def unseen_from(metrics: Mapping[str, Any] | None) -> pd.Timestamp | None:
    """Start of the model's holdout: rows from here on were never used to fit it."""
    split = (metrics or {}).get("split") or {}
    start = (split.get("holdout") or {}).get("from")
    return pd.Timestamp(start) if start else None


def sample_rows(
    df: pd.DataFrame, since: pd.Timestamp | None, cfg: BenchmarkSettings, size: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Seeded random sample of the newest unseen labelled edits."""
    pool = df if since is None else df[df["ts"] >= since]
    if not len(pool):
        raise SystemExit("no labelled edits newer than the model's training data")
    newest = pool["ts"].max()
    pool = pool[pool["ts"] >= newest - timedelta(days=cfg.lookback_days)]
    n = min(size, len(pool))
    picked = pool.sample(n=n, random_state=cfg.seed).sort_values(["ts", "rev_id"])
    info = {
        "pool": len(pool),
        "unseen_from": since.isoformat() if since is not None else None,
        "from": picked["ts"].min().isoformat(),
        "to": picked["ts"].max().isoformat(),
        "by_source": {str(k): int(v) for k, v in picked["source"].value_counts().items()},
        "by_label_source": {
            str(k): int(v) for k, v in picked["label_source"].value_counts().items()
        },
    }
    return picked.reset_index(drop=True), info


def our_scores(
    model: Stage1Model | TwoStageModel,
    rows: pd.DataFrame,
    s: Settings,
    bootstrap_path: Path,
    engine: Engine,
    fetcher: DiffSource | None,
) -> tuple[FloatArray, dict[str, Any]]:
    """Probabilities as served; a two-stage model gets its diffs (cached, batched)."""
    x, _ = tr.xy(rows)
    if isinstance(model, Stage1Model):
        return model.predict_proba(x), {}
    meta = t2.load_edit_meta(bootstrap_path, engine)
    p1 = model.stage1.predict_proba(x)
    triggered = rows[(p1 >= model.trigger) & rows["rev_id"].isin(meta.index).to_numpy()]
    wanted = meta.loc[triggered["rev_id"]].assign(ts=triggered["ts"].to_numpy())
    cache = t2.DiffCache(Path(s.stage2.cache_dir)).load()
    before = cache.stats.get("requests", 0.0)
    t2.fetch_missing(cache, wanted, fetcher)
    r = t2.slice_rows(rows, model.stage1, model.trigger, cache.diffs)
    final, _ = model.final_proba(r.x, t2.stage2_logits(model.stage2, r), r.has)
    return final, {
        "stage2_edits": int(r.has.sum()),
        "diff_requests": int(cache.stats.get("requests", 0.0) - before),
    }


# ---- comparison --------------------------------------------------------------------------


def score_metrics(y: tr.IntArray, p: FloatArray, k: int) -> dict[str, Any]:
    pos = int(y.sum())
    top = np.argsort(-p, kind="stable")[:k]
    return {
        "pr_auc": float(average_precision_score(y, p)) if pos else None,
        "roc_auc": float(roc_auc_score(y, p)) if 0 < pos < len(y) else None,
        f"precision_at_{k}": float(y[top].mean()) if len(top) else None,
        "brier": float(np.mean((p - y) ** 2)),
    }


def paired_bootstrap(
    y: tr.IntArray, ours: FloatArray, theirs: FloatArray, resamples: int, seed: int
) -> dict[str, Any]:
    """95 % interval of PR-AUC(ours) - PR-AUC(theirs) over edits resampled with replacement."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(resamples):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            diffs.append(
                average_precision_score(y[idx], ours[idx])
                - average_precision_score(y[idx], theirs[idx])
            )
    point = float(average_precision_score(y, ours) - average_precision_score(y, theirs))
    if not diffs:
        return {"difference": point, "ci_low": None, "ci_high": None, "resamples": 0}
    arr = np.asarray(diffs)
    return {
        "difference": point,
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "share_ours_better": float((arr > 0).mean()),
        "resamples": len(arr),
    }


def compare(
    y: tr.IntArray, ours: FloatArray, theirs: FloatArray, threshold: float, cfg: BenchmarkSettings
) -> dict[str, Any]:
    k = min(cfg.precision_at_k, len(y))
    flags = int((ours >= threshold).sum())
    top_theirs = np.argsort(-theirs, kind="stable")[:flags]
    ours_m = score_metrics(y, ours, k)
    theirs_m = score_metrics(y, theirs, k)
    ours_m.update(
        threshold=threshold,
        flags=flags,
        precision_at_threshold=tr._ratio(int(y[ours >= threshold].sum()), flags),
        recall_at_threshold=tr._ratio(int(y[ours >= threshold].sum()), int(y.sum())),
    )
    theirs_m.update(
        # Lift Wing's own "prediction" cut-off, and our flag volume for a fair match.
        threshold=0.5,
        flags=int((theirs >= 0.5).sum()),
        precision_at_threshold=tr._ratio(int(y[theirs >= 0.5].sum()), int((theirs >= 0.5).sum())),
        recall_at_threshold=tr._ratio(int(y[theirs >= 0.5].sum()), int(y.sum())),
        precision_at_our_flags=float(y[top_theirs].mean()) if flags else None,
    )
    return {"k": k, "ours": ours_m, "liftwing": theirs_m}


# ---- run --------------------------------------------------------------------------------

_COLUMNS = (
    ModelVersionRow.version,
    ModelVersionRow.model_text,
    ModelVersionRow.threshold,
    ModelVersionRow.logit_scale,
    ModelVersionRow.logit_offset,
    ModelVersionRow.feature_version,
    ModelVersionRow.stage2_model,
    ModelVersionRow.metrics,
    ModelVersionRow.mlflow_run_id,
)


def benchmark(
    s: Settings,
    engine: Engine,
    bootstrap_path: Path,
    liftwing: LiftWing,
    version: str | None = None,
    fetcher: DiffSource | None = None,
    sample_size: int | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    cfg = s.benchmark
    started = time.monotonic()
    query = select(*_COLUMNS).where(
        ModelVersionRow.version == version if version else ModelVersionRow.is_active.is_(True)
    )
    with engine.connect() as conn:
        row = conn.execute(query).one_or_none()
    if row is None:
        raise SystemExit(f"model {version} not found" if version else "no active model")
    model = load_scorer(row, s.scoring.shap_top_k)

    boot, _ = tr.load_bootstrap(bootstrap_path, s.training.bootstrap_min_history_hours)
    live, _ = tr.load_training_examples(engine)
    df, _ = tr.assemble(boot, live, tr.load_reviewer_labels(engine))
    rows, sample = sample_rows(df, unseen_from(row.metrics), cfg, sample_size or cfg.sample_size)
    log.info("benchmarking %s on %d edits (%s)", row.version, len(rows), sample["by_source"])

    lw = liftwing.predict_many([int(r) for r in rows["rev_id"]])
    ours, serving = our_scores(model, rows, s, bootstrap_path, engine, fetcher)
    scored = np.array([lw[int(r)] is not None for r in rows["rev_id"]])
    y = rows["y"].to_numpy(np.int64)[scored]
    theirs = np.array([lw[int(r)] for r in rows["rev_id"][scored]], dtype=np.float64)
    ours = ours[scored]
    if not 0 < y.sum() < len(y):
        raise SystemExit("the scored sample needs both classes; increase --sample")

    result: dict[str, Any] = {
        "benchmarked_at": now().isoformat(),
        "model_version": row.version,
        "liftwing_model": cfg.liftwing_model,
        "liftwing_model_version": liftwing.model_version,
        "endpoint": liftwing.url,
        "sample": {
            **sample,
            "rows": int(scored.sum()),
            "positives": int(y.sum()),
            "base_rate": tr._ratio(int(y.sum()), len(y)),
            "not_scored_by_liftwing": int((~scored).sum()),
        },
        **compare(y, ours, theirs, float(model.threshold), cfg),
        "pr_auc_difference": paired_bootstrap(y, ours, theirs, cfg.bootstrap_resamples, cfg.seed),
        "requests": {
            "liftwing": liftwing.stats.requests,
            "liftwing_cached": liftwing.stats.cached,
            "liftwing_retries": liftwing.stats.retries,
            **serving,
            "seconds": round(time.monotonic() - started, 1),
        },
    }
    record(s, engine, row, result)
    return result


def record(s: Settings, engine: Engine, row: Any, result: dict[str, Any]) -> None:
    clean = json.loads(json.dumps(result, default=str))
    with engine.begin() as conn:
        conn.execute(
            update(ModelVersionRow)
            .where(ModelVersionRow.version == row.version)
            .values(benchmark=clean)
        )
    out_dir = Path(s.training.output_dir) / row.version
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "BENCHMARK.md").write_text(render_report(result))
    if row.mlflow_run_id:
        import mlflow

        mlflow.set_tracking_uri(s.training.mlflow_tracking_uri)
        try:
            with mlflow.start_run(run_id=row.mlflow_run_id):
                mlflow.log_metrics(
                    tr.flat_metrics(
                        {"ours": result["ours"], "liftwing": result["liftwing"]},
                        prefix="benchmark.",
                    )
                )
                mlflow.log_dict(clean, "benchmark.json")
        except Exception as exc:  # the run may live in another MLflow store
            log.warning("benchmark not logged to MLflow run %s: %s", row.mlflow_run_id, exc)


# ---- report -------------------------------------------------------------------------------


def render_report(r: Mapping[str, Any]) -> str:
    o, w, smp, d = r["ours"], r["liftwing"], r["sample"], r["pr_auc_difference"]
    k = r["k"]
    num, pct = tr._num, tr._pct
    ci = (
        f"95 % interval {d['ci_low']:+.3f} to {d['ci_high']:+.3f}; ours better in "
        f"{pct(d['share_ours_better'], 0)} of {d['resamples']:,} resamples"
        if d.get("ci_low") is not None
        else "no interval (too few positives)"
    )
    return "\n".join(
        [
            f"# Benchmark: `{r['model_version']}` vs Lift Wing `{r['liftwing_model']}`",
            "",
            f"{smp['rows']:,} labelled edits never used to fit our model "
            f"({smp['from'][:16]} to {smp['to'][:16]} UTC, {smp['positives']:,} reverted, "
            f"base rate {pct(smp['base_rate'], 2)}); {smp['not_scored_by_liftwing']} more "
            "could not be scored by Lift Wing and are left out of both columns.",
            "",
            "| metric | ours | Lift Wing |",
            "|---|---:|---:|",
            f"| PR-AUC | {num(o['pr_auc'])} | {num(w['pr_auc'])} |",
            f"| ROC-AUC | {num(o['roc_auc'])} | {num(w['roc_auc'])} |",
            f"| precision@{k} | {pct(o[f'precision_at_{k}'])} | {pct(w[f'precision_at_{k}'])} |",
            f"| Brier score | {num(o['brier'])} | {num(w['brier'])} |",
            f"| threshold | {num(o['threshold'])} | 0.5 (its prediction) |",
            f"| flags | {o['flags']:,} | {w['flags']:,} |",
            f"| precision at threshold | {pct(o['precision_at_threshold'])} | "
            f"{pct(w['precision_at_threshold'])} |",
            f"| recall at threshold | {pct(o['recall_at_threshold'])} | "
            f"{pct(w['recall_at_threshold'])} |",
            f"| precision at our flag count ({o['flags']}) | "
            f"{pct(o['precision_at_threshold'])} | {pct(w['precision_at_our_flags'])} |",
            "",
            f"PR-AUC difference (ours - Lift Wing): {d['difference']:+.3f}, {ci}.",
            "",
            f"Lift Wing model version {r['liftwing_model_version']}, {r['endpoint']}; "
            f"{r['requests']['liftwing']:,} requests ({r['requests']['liftwing_cached']:,} "
            f"cached), {r['requests']['seconds']:.0f} s.",
            "",
        ]
    )


# ---- CLI --------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    s = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "--bootstrap", type=Path, default=Path(s.bootstrap.output_dir) / "dataset.parquet"
    )
    parser.add_argument("--version", help="model version (default: the active one)")
    parser.add_argument("--sample", type=int, help=f"edits to sample ({s.benchmark.sample_size})")
    args = parser.parse_args(argv)
    configure_logging(s.log_level, s.log_json)
    result = benchmark(
        s,
        get_engine(),
        args.bootstrap,
        make_liftwing(s),
        version=args.version,
        fetcher=t2.make_fetcher(s),
        sample_size=args.sample,
    )
    print(render_report(result))


if __name__ == "__main__":
    main()
