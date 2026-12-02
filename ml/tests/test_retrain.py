"""ml/retrain.py: Stage 1 held, gate on the two-stage model, benchmark of the active model."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from sqlalchemy import Engine, select

import benchmark as bm
import retrain as rt
from revert_core.config import BenchmarkSettings, RetrainSettings
from revert_core.tables import ModelVersionRow


def liftwing(labels: dict[int, str]) -> bm.LiftWing:
    def handler(request: httpx2.Request) -> httpx2.Response:
        rev = json.loads(request.content)["rev_id"]
        p = 0.7 if labels[rev] == "VANDALISM" else 0.3
        return httpx2.Response(
            200, json={"model_version": "3", "output": {"probabilities": {"true": p}}}
        )

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return bm.LiftWing(http, BenchmarkSettings(request_interval_seconds=0), None)


def versions(engine: Engine) -> dict[str, Any]:
    with engine.connect() as conn:
        rows = conn.execute(select(ModelVersionRow.__table__)).all()
    return {r.version: r for r in rows}


def test_pipeline_holds_stage1_promotes_two_stage_and_benchmarks(tdb: Engine, synth: Any) -> None:
    out = rt.retrain(
        synth.settings,
        tdb,
        synth.path,
        fetcher=synth.fetcher(),
        liftwing=liftwing(synth.labels),
        now=synth.clock(),
    )
    rows = versions(tdb)
    s1, s2 = rows[out["stage1"]["version"]], rows[out["stage2"]["version"]]
    # Stage 1 is recorded with the reason it was held, never activated on its own.
    assert not s1.is_active and s1.promotion["reason"] == rt.HOLD_REASON
    assert s1.stage2_model is None
    # The gate ran on the two-stage model, against the incumbent (rules-v0 here).
    assert s2.is_active and s2.promotion["promoted"]
    assert s2.promotion["incumbent"] == "rules-v0"
    assert json.loads(s2.stage2_model)["base_version"] == s1.version
    # The model now active was benchmarked.
    assert out["benchmark"]["model_version"] == s2.version
    assert s2.benchmark["liftwing"]["pr_auc"] == pytest.approx(out["benchmark"]["liftwing_pr_auc"])


def test_stage1_only_pipeline_and_benchmark_failure_is_not_fatal(tdb: Engine, synth: Any) -> None:
    s = synth.settings.model_copy(update={"retrain": RetrainSettings(stage2=False)})

    def down(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(503)

    broken = bm.LiftWing(
        httpx2.Client(transport=httpx2.MockTransport(down)),
        BenchmarkSettings(request_interval_seconds=0, max_retries=0),
        None,
        sleep=lambda _: None,
    )
    out = rt.retrain(s, tdb, synth.path, liftwing=broken, now=synth.clock())
    assert "stage2" not in out
    assert "unavailable" in out["benchmark"]["error"]
    rows = versions(tdb)
    assert rows[out["stage1"]["version"]].is_active  # its own gate promoted it


def test_no_promote_records_everything_and_activates_nothing(tdb: Engine, synth: Any) -> None:
    out = rt.retrain(
        synth.settings,
        tdb,
        synth.path,
        allow_promotion=False,
        fetcher=synth.fetcher(),
        liftwing=None,
        now=synth.clock(),
    )
    rows = versions(tdb)
    assert len(rows) == 2 and not any(r.is_active for r in rows.values())
    assert "benchmark" not in out
