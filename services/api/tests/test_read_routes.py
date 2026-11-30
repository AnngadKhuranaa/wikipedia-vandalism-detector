"""GET /edit-wars, /trending, /analytics/hourly, /models (+ training trigger)."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from api.testing import Data, at
from api.training import TrainingRunner

# ---- edit wars ------------------------------------------------------------------------


def _war(engine: Engine, page_id: int, status: str, start: float, last: float) -> int:
    with engine.begin() as conn:
        war_id: int = conn.execute(
            text(
                """
                INSERT INTO edit_wars (page_id, page_title, users, revert_count, started_at,
                                       last_activity_at, status)
                VALUES (:p, 'Contested', ARRAY['A', 'B'], 3, :s, :l, :st) RETURNING id
                """
            ),
            {"p": page_id, "s": at(start), "l": at(last), "st": status},
        ).scalar_one()
    return war_id


def test_edit_wars_list_and_filter(client: TestClient, api_db: Engine) -> None:
    cooled = _war(api_db, 1, "COOLED", 0, 10)
    active = _war(api_db, 2, "ACTIVE", 20, 30)
    assert [w["id"] for w in client.get("/api/edit-wars").json()] == [active, cooled]
    only = client.get("/api/edit-wars", params={"status": "ACTIVE"}).json()
    assert [(w["id"], w["users"]) for w in only] == [(active, ["A", "B"])]
    assert client.get("/api/edit-wars", params={"status": "HOT"}).status_code == 422


def test_edit_war_detail_timeline(client: TestClient, api_db: Engine, data: Data) -> None:
    war = _war(api_db, 7, "ACTIVE", 100, 120)
    before_window = data.edit(30, page_id=7)  # > 60 min before the war: not included
    fought = data.edit(50, page_id=7)
    revert = data.edit(100, page_id=7, is_revert=True, revert_method="undo",
                       reverted_rev_ids=[fought])  # fmt: skip
    data.edit(110, page_id=8)  # other page
    data.edit(130, page_id=7)  # after last activity

    body = client.get(f"/api/edit-wars/{war}").json()
    assert body["status"] == "ACTIVE"
    assert [(t["rev_id"], t["is_revert"]) for t in body["timeline"]] == [
        (fought, False),
        (revert, True),
    ]
    assert before_window not in [t["rev_id"] for t in body["timeline"]]
    assert client.get("/api/edit-wars/999").status_code == 404


# ---- trending -------------------------------------------------------------------------


def test_trending_spikes_top_pages_and_sparklines(
    client: TestClient, api_db: Engine, data: Data
) -> None:
    # Page 1: 2 edits/15 min for the last hour; page 2: a burst of 6 now.
    for bucket in range(4):
        for i in range(2):
            data.edit(bucket * 15 + i, page_id=1, page_title="Steady")
    for i in range(6):
        data.edit(45 + i, page_id=2, page_title="Breaking")
    data.refresh_aggregates()
    with api_db.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO spikes (page_id, page_title, window_start, edit_count,
                                    baseline_mean, z_score)
                VALUES (2, 'Breaking', :w0, 3, 0.1, 4.2), (2, 'Breaking', :w1, 6, 0.1, 5.9),
                       (3, 'Old news', :old, 9, 0.1, 9.0)
                """
            ),
            {"w0": at(30), "w1": at(45), "old": at(45) - timedelta(hours=7)},
        )

    body = client.get("/api/trending").json()
    # One card per page (its latest window); the 7 h old spike is out of range.
    assert [(s["page_id"], s["edit_count"]) for s in body["spikes"]] == [(2, 6)]
    assert [(p["page_id"], p["edit_count"]) for p in body["top_pages"]] == [(1, 8), (2, 6)]
    steady = body["top_pages"][0]["sparkline"]
    assert len(steady) == 24 and steady[-4:] == [2, 2, 2, 2] and sum(steady) == 8
    assert body["spikes"][0]["sparkline"][-1] == 6


def test_trending_empty(client: TestClient) -> None:
    body = client.get("/api/trending").json()
    assert body["spikes"] == [] and body["top_pages"] == []


# ---- analytics ------------------------------------------------------------------------


def test_analytics_hourly(client: TestClient, data: Data) -> None:
    anon = data.edit(5, user_is_anon=True)
    bot = data.edit(10, user_is_bot=True, user_is_anon=True)  # bot wins over anon
    reg = data.edit(70)
    data.score(anon, 0.9)
    data.score(bot, 0.1)
    data.score(reg, 0.2)
    data.refresh_aggregates()

    body = client.get("/api/analytics/hourly", params={"days": 3}).json()
    buckets = {b["bucket"][:13]: b for b in body["buckets"]}
    first = buckets[at(0).isoformat()[:13]]
    assert (first["edits_total"], first["edits_anon"], first["edits_bot"]) == (2, 1, 1)
    assert (first["scored"], first["flagged"], first["flag_rate"]) == (2, 1, 0.5)
    second = buckets[at(60).isoformat()[:13]]
    assert (second["edits_registered"], second["flag_rate"]) == (1, 0.0)
    hour = {h["hour"]: h for h in body["by_hour_of_day"]}
    assert len(hour) == 24 and hour[at(0).hour]["flagged"] == 1


def test_analytics_days_bounds(client: TestClient) -> None:
    assert client.get("/api/analytics/hourly", params={"days": 0}).status_code == 422
    assert client.get("/api/analytics/hourly", params={"days": 31}).status_code == 422


# ---- models ---------------------------------------------------------------------------


def _model(engine: Engine, version: str, active: bool, minutes: int) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO model_versions (version, created_at, train_rows, metrics, is_active,
                                            threshold, model_text)
                VALUES (:v, :c, 1000, '{"holdout": {"pr_auc": 0.41}}', :a, 0.5, 'tree...')
                """
            ),
            {"v": version, "c": at(minutes), "a": active},
        )


def test_models_list_and_active(client: TestClient, api_db: Engine) -> None:
    assert client.get("/api/models").json() == []
    assert client.get("/api/models/active").status_code == 404
    _model(api_db, "lgbm-old", active=False, minutes=0)
    _model(api_db, "lgbm-new", active=True, minutes=10)

    models = client.get("/api/models").json()
    assert [m["version"] for m in models] == ["lgbm-new", "lgbm-old"]
    assert "model_text" not in models[0]
    active = client.get("/api/models/active").json()
    assert active["version"] == "lgbm-new"
    assert active["metrics"]["holdout"]["pr_auc"] == 0.41


def test_train_requires_auth_runs_once_and_reports(
    client: TestClient,
    trainer: TrainingRunner,
    auth_header: Callable[[str], dict[str, str]],
) -> None:
    assert client.post("/api/models/train").status_code == 401
    h = auth_header("alice@revert.test")

    trainer.command = [*trainer.command[:2], "import time; time.sleep(0.5); print('trained ok')"]
    started = client.post("/api/models/train", headers=h)
    assert started.status_code == 202
    assert started.json()["status"] == "running"
    assert started.json()["started_by"] == "alice@revert.test"
    assert client.post("/api/models/train", headers=h).status_code == 409

    deadline = time.monotonic() + 10
    while client.get("/api/models/train").json()["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    done = client.get("/api/models/train").json()
    assert (done["status"], done["exit_code"]) == ("succeeded", 0)
    assert done["output_tail"] == ["trained ok"]
