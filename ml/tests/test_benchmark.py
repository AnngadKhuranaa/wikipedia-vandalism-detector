"""ml/benchmark.py: Lift Wing client, sampling, paired comparison, full run."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine, select

import benchmark as bm
import train as tr
from revert_core.config import BenchmarkSettings
from revert_core.mediawiki import ApiError
from revert_core.tables import ModelVersionRow

CFG = BenchmarkSettings(request_interval_seconds=0, max_retries=2)


def client(handler: Any, tmp_path: Path | None = None) -> bm.LiftWing:
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    cache = tmp_path / "lw.jsonl" if tmp_path else None
    return bm.LiftWing(http, CFG, cache, sleep=lambda _: None)


def answer(request: httpx2.Request, p: float = 0.8) -> httpx2.Response:
    body = json.loads(request.content)
    return httpx2.Response(
        200,
        json={
            "model_name": "revertrisk-language-agnostic",
            "model_version": "3",
            "revision_id": body["rev_id"],
            "output": {"prediction": p > 0.5, "probabilities": {"true": p, "false": 1 - p}},
        },
    )


def test_liftwing_posts_rev_id_and_lang_and_reads_probability(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        assert request.url.path.endswith("/revertrisk-language-agnostic:predict")
        return answer(request, 0.9)

    lw = client(handler, tmp_path)
    assert lw.predict(123) == pytest.approx(0.9)
    assert seen == [{"rev_id": 123, "lang": "en"}]
    assert lw.model_version == "3"
    # Cached in memory and on disk: a second client does not ask again.
    again = client(lambda r: pytest.fail("should be cached"), tmp_path)
    assert again.predict(123) == pytest.approx(0.9) and again.stats.cached == 1


def test_liftwing_retries_429_then_succeeds() -> None:
    calls = iter([httpx2.Response(429, headers={"retry-after": "0"}), None])

    def handler(request: httpx2.Request) -> httpx2.Response:
        return next(calls) or answer(request)

    lw = client(handler)
    assert lw.predict(5) == pytest.approx(0.8)
    assert lw.stats.retries == 1 and lw.stats.requests == 2


def test_liftwing_unscorable_revision_is_none_and_outage_aborts() -> None:
    lw = client(lambda r: httpx2.Response(400, json={"error": "bad revision"}))
    assert lw.predict(7) is None and lw.stats.unscorable == 1

    down = client(lambda r: httpx2.Response(503))
    with pytest.raises(ApiError, match="unavailable"):
        down.predict_many(list(range(1, 20)))
    assert down.stats.failed == bm.MAX_CONSECUTIVE_FAILURES


def test_sample_is_unseen_recent_and_seeded() -> None:
    ts = pd.date_range("2026-11-01", periods=100, freq="D", tz="UTC")
    df = pd.DataFrame(
        {"rev_id": range(100), "ts": ts, "source": "bootstrap", "label_source": "AUTO_REVERT"}
    )
    cfg = BenchmarkSettings(lookback_days=10, seed=1)
    since = ts[50]
    rows, info = bm.sample_rows(df, since, cfg, 5)
    assert len(rows) == 5 and rows["ts"].min() >= ts[-1] - timedelta(days=10)
    assert info["pool"] == 11
    again, _ = bm.sample_rows(df, since, cfg, 5)
    assert list(again["rev_id"]) == list(rows["rev_id"])
    with pytest.raises(SystemExit):
        bm.sample_rows(df, ts[-1] + timedelta(days=1), cfg, 5)


def test_paired_bootstrap_brackets_a_clear_difference() -> None:
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=400) < 0.1).astype(np.int64)
    good = y + rng.normal(0, 0.3, 400)
    bad = rng.uniform(size=400)
    out = bm.paired_bootstrap(y, good, bad, 300, seed=0)
    assert out["difference"] > 0 and out["ci_low"] > 0
    assert out["share_ours_better"] == 1.0


def test_compare_matches_flag_volume() -> None:
    y = np.array([1, 0, 1, 0, 0, 0])
    ours = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1])
    theirs = np.array([0.2, 0.9, 0.95, 0.1, 0.3, 0.4])
    out = bm.compare(y, ours, theirs, 0.65, BenchmarkSettings(precision_at_k=2))
    assert out["ours"]["flags"] == 3
    assert out["ours"]["precision_at_threshold"] == pytest.approx(2 / 3)
    assert out["liftwing"]["precision_at_our_flags"] == pytest.approx(1 / 3)
    assert out["k"] == 2


def test_full_benchmark_scores_two_stage_model_and_stores_result(
    tdb: Engine, synth: Any, tmp_path: Path
) -> None:
    import train_stage2 as t2

    s, clock = synth.settings, synth.clock()
    tr.train(s, tdb, synth.path, now=clock)
    two = t2.train_stage2(s, tdb, synth.path, fetcher=synth.fetcher(), now=clock)

    # Lift Wing that half-knows the labels; revision 50_123 cannot be scored.
    def handler(request: httpx2.Request) -> httpx2.Response:
        rev = json.loads(request.content)["rev_id"]
        if rev == 50_123:
            return httpx2.Response(404)
        p = 0.6 if synth.labels[rev] == "VANDALISM" else 0.4
        return answer(request, p + (rev % 10 - 5) / 20)

    lw = client(handler, tmp_path)
    result = bm.benchmark(s, tdb, synth.path, lw, fetcher=synth.fetcher(), now=clock)

    assert result["model_version"] == two["version"]
    smp = result["sample"]
    assert smp["unseen_from"] == two["split"]["holdout"]["from"]
    assert smp["from"] >= two["split"]["holdout"]["from"]
    assert smp["rows"] + smp["not_scored_by_liftwing"] <= s.benchmark.sample_size
    assert result["ours"]["pr_auc"] is not None and result["liftwing"]["pr_auc"] is not None
    assert result["liftwing_model_version"] == "3"
    assert result["requests"]["liftwing"] == lw.stats.requests > 0
    d = result["pr_auc_difference"]
    assert d["ci_low"] <= d["difference"] <= d["ci_high"]

    with tdb.connect() as conn:
        stored = conn.execute(
            select(ModelVersionRow.benchmark).where(ModelVersionRow.version == two["version"])
        ).scalar_one()
    assert stored["ours"]["pr_auc"] == pytest.approx(result["ours"]["pr_auc"])
    report = Path(s.training.output_dir) / two["version"] / "BENCHMARK.md"
    assert report.read_text().startswith("# Benchmark")
