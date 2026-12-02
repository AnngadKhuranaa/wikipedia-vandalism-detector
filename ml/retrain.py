"""Retraining pipeline: what POST /api/models/train and the weekly schedule run.

    python ml/retrain.py                # Stage 1 -> Stage 2 -> gate -> benchmark
    python ml/retrain.py --no-promote   # record versions, never activate

1. **Stage 1** (ml/train.py) on bootstrap + live examples, reviewer labels
   overriding auto labels. With ``retrain.stage2`` it is recorded but *held*:
   promoting it alone would replace a two-stage model with a weaker Stage 1-only
   one, which a weekly job must never do silently.
2. **Stage 2** (ml/train_stage2.py) on top of that Stage 1, on its split. The
   promotion gate runs here: the two-stage candidate against the incumbent,
   re-scored on the same new holdout. If this step fails nothing is promoted
   and the incumbent keeps serving; the run exits non-zero.
3. **Benchmark** (ml/benchmark.py) the model that is now active against Lift
   Wing, on edits it never saw. Optional: a Lift Wing outage is logged, not fatal.

Every version is in model_versions + MLflow with its promotion decision, which
the Model page lists.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2
from sqlalchemy import Engine

import benchmark as bm
import train as tr
import train_stage2 as t2
from revert_core.config import Settings, get_settings
from revert_core.db import get_engine
from revert_core.logging import configure_logging, get_logger
from revert_core.mediawiki import ApiError
from revert_core.revisions import DiffSource

log = get_logger("ml.retrain")

HOLD_REASON = "held: Stage 1 of a two-stage retrain; the gate is applied to the model built on it"


def retrain(
    s: Settings,
    engine: Engine,
    bootstrap_path: Path,
    allow_promotion: bool = True,
    fetcher: DiffSource | None = None,
    liftwing: bm.LiftWing | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    stage1 = tr.train(
        s,
        engine,
        bootstrap_path,
        allow_promotion=allow_promotion,
        now=now,
        hold_reason=HOLD_REASON if s.retrain.stage2 else None,
    )
    out["stage1"] = _summary(stage1)
    log.info("stage 1 %s: %s", stage1["version"], stage1["promotion"]["reason"])

    if s.retrain.stage2:
        stage2 = t2.train_stage2(
            s,
            engine,
            bootstrap_path,
            base_version=stage1["version"],
            allow_promotion=allow_promotion,
            fetcher=fetcher,
            now=now,
        )
        out["stage2"] = _summary(stage2)
        log.info("two-stage %s: %s", stage2["version"], stage2["promotion"]["reason"])

    if s.retrain.benchmark and liftwing is not None:
        try:
            result = bm.benchmark(s, engine, bootstrap_path, liftwing, fetcher=fetcher, now=now)
            out["benchmark"] = {
                "model_version": result["model_version"],
                "ours_pr_auc": result["ours"]["pr_auc"],
                "liftwing_pr_auc": result["liftwing"]["pr_auc"],
            }
        except (ApiError, httpx2.HTTPError, SystemExit, ValueError) as exc:
            log.warning("benchmark skipped: %s", exc)
            out["benchmark"] = {"error": str(exc)}
    return out


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": result["version"],
        "holdout_pr_auc": result["holdout"]["pr_auc"],
        "promotion": result["promotion"],
        "report": result.get("report_path"),
    }


def main(argv: Sequence[str] | None = None) -> None:
    s = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "--bootstrap", type=Path, default=Path(s.bootstrap.output_dir) / "dataset.parquet"
    )
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args(argv)
    configure_logging(s.log_level, s.log_json)
    needs_wikimedia = s.retrain.stage2 or s.retrain.benchmark
    if needs_wikimedia:
        s.wikimedia.user_agent  # noqa: B018 - fail fast without a contact email
    out = retrain(
        s,
        get_engine(),
        args.bootstrap,
        allow_promotion=not args.no_promote,
        fetcher=t2.make_fetcher(s) if s.retrain.stage2 else None,
        liftwing=bm.make_liftwing(s) if s.retrain.benchmark else None,
    )
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
