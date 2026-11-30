"""GET /edits/live, GET /flags, GET /edits/{rev_id}, POST /edits/{rev_id}/review."""

from __future__ import annotations

from collections.abc import Callable

from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from api.testing import Data, FakeDiffs

# ---- live -----------------------------------------------------------------------------


def test_live_newest_first_with_latest_score(client: TestClient, data: Data) -> None:
    a = data.edit(0)
    b = data.edit(1, user_is_anon=True)
    data.edit(2)  # never scored: not in the live feed
    data.score(a, 0.1)
    data.score(b, 0.2, version="rules-v0", scored_minute=1)
    data.score(b, 0.9, version="lgbm-1", scored_minute=5)  # newer score wins

    body = client.get("/api/edits/live").json()
    assert [(e["rev_id"], e["model_version"], e["flagged"]) for e in body["edits"]] == [
        (b, "lgbm-1", True),
        (a, "rules-v0", False),
    ]
    assert body["as_of"] is not None


def test_live_filters_and_limit(client: TestClient, data: Data) -> None:
    revs = [data.edit(i, user_is_anon=i % 2 == 0) for i in range(6)]
    for i, r in enumerate(revs):
        data.score(r, i / 10 + 0.3)  # 0.3 .. 0.8; flagged from 0.5

    def ids(**params: float | bool) -> list[int]:
        return [e["rev_id"] for e in client.get("/api/edits/live", params=params).json()["edits"]]

    assert ids(limit=2) == [revs[5], revs[4]]
    assert ids(flagged_only=True) == [revs[5], revs[4], revs[3], revs[2]]
    assert ids(anon_only=True) == [revs[4], revs[2], revs[0]]
    assert ids(min_score=0.75) == [revs[5]]
    assert client.get("/api/edits/live", params={"min_score": 2}).status_code == 422


# ---- flags ----------------------------------------------------------------------------


def test_flags_status_filter(client: TestClient, data: Data, reviewers: dict[str, str]) -> None:
    open_, reviewed = data.edit(0), data.edit(1)
    data.edit(2)
    data.score(open_, 0.9)
    data.score(reviewed, 0.8)
    with data.engine.connect() as conn:
        alice = conn.execute(text("SELECT min(id) FROM reviewers")).scalar_one()
    data.label(reviewed, "OK", reviewer_id=alice)

    def flags(status: str) -> list[tuple[int, str | None]]:
        rows = client.get("/api/flags", params={"status": status}).json()["flags"]
        return [(f["rev_id"], f["review_label"]) for f in rows]

    assert flags("all") == [(reviewed, "OK"), (open_, None)]
    assert flags("open") == [(open_, None)]
    assert flags("reviewed") == [(reviewed, "OK")]
    assert client.get("/api/flags", params={"status": "bogus"}).status_code == 422


def test_flags_keyset_pagination_handles_equal_timestamps(client: TestClient, data: Data) -> None:
    revs = [data.edit(0) for _ in range(3)] + [data.edit(1) for _ in range(2)]
    for r in revs:
        data.score(r, 0.9)
    data.score(revs[0], 0.95, version="lgbm-1", scored_minute=3)  # same edit flagged twice

    seen: list[int] = []
    cursor = None
    while True:
        params: dict[str, str | int] = {"limit": 2}
        if cursor:
            params["cursor"] = cursor
        page = client.get("/api/flags", params=params).json()
        seen += [f["rev_id"] for f in page["flags"]]
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == [revs[4], revs[3], revs[2], revs[1], revs[0]]  # each once, in order


def test_flags_invalid_cursor(client: TestClient) -> None:
    assert client.get("/api/flags", params={"cursor": "nope"}).status_code == 422
    naive = client.get("/api/flags", params={"cursor": "2026-01-01T00:00:00~5"})
    assert naive.status_code == 422


# ---- detail ---------------------------------------------------------------------------


def test_detail_with_scores_labels_and_diff(
    client: TestClient, data: Data, diffs: FakeDiffs
) -> None:
    rev = data.edit(0, parent_rev_id=555, comment="blanked")
    data.score(rev, 0.3, version="rules-v0", scored_minute=0)
    data.score(rev, 0.9, version="lgbm-1", scored_minute=5)
    data.label(rev, "VANDALISM")

    r = client.get(f"/api/edits/{rev}")
    assert r.status_code == 200
    body = r.json()
    assert body["comment"] == "blanked"
    assert body["score"]["model_version"] == "lgbm-1"
    assert [s["model_version"] for s in body["scores"]] == ["lgbm-1", "rules-v0"]
    assert body["score"]["top_features"][0]["feature"] == "user_is_anon"
    assert body["score"]["features"] == {"user_is_anon": 1}
    assert body["effective_label"] == {"label": "VANDALISM", "source": "AUTO_REVERT"}
    assert body["diff_html"].startswith('<table class="diff">')
    assert body["diff_error"] is None
    assert body["wikipedia_diff_url"] == f"https://en.wikipedia.org/w/index.php?diff={rev}"
    assert diffs.calls == [(555, rev)]


def test_detail_diff_failure_still_returns_the_edit(
    client: TestClient, data: Data, diffs: FakeDiffs
) -> None:
    diffs.error = "HTTP 503"
    rev = data.edit(0)
    body = client.get(f"/api/edits/{rev}").json()
    assert body["diff_html"] is None
    assert body["diff_error"] == "HTTP 503"
    assert body["score"] is None and body["scores"] == []


def test_detail_page_creation_has_no_diff_request(
    client: TestClient, data: Data, diffs: FakeDiffs
) -> None:
    rev = data.edit(0, parent_rev_id=None, old_len=None)
    body = client.get(f"/api/edits/{rev}").json()
    assert body["diff_html"] is None and "page creation" in body["diff_error"]
    assert diffs.calls == []


def test_detail_unknown_edit(client: TestClient) -> None:
    assert client.get("/api/edits/123").status_code == 404


# ---- review ---------------------------------------------------------------------------


def test_review_requires_auth(client: TestClient, data: Data) -> None:
    rev = data.edit(0)
    r = client.post(f"/api/edits/{rev}/review", json={"label": "OK"})
    assert r.status_code == 401


def test_review_records_replaces_and_overrides(
    client: TestClient,
    data: Data,
    api_db: Engine,
    auth_header: Callable[[str], dict[str, str]],
) -> None:
    rev = data.edit(0)
    data.label(rev, "VANDALISM")  # auto label
    alice, bob = auth_header("alice@revert.test"), auth_header("bob@revert.test")

    r = client.post(f"/api/edits/{rev}/review", json={"label": "OK"}, headers=alice)
    assert r.status_code == 200
    assert r.json()["source"] == "REVIEWER" and r.json()["reviewer_email"] == "alice@revert.test"
    detail = client.get(f"/api/edits/{rev}").json()
    assert detail["effective_label"] == {"label": "OK", "source": "REVIEWER"}

    # Alice changes her mind: still one row for her.
    client.post(f"/api/edits/{rev}/review", json={"label": "VANDALISM"}, headers=alice)
    # Bob is unsure: UNSURE never overrides.
    client.post(f"/api/edits/{rev}/review", json={"label": "UNSURE"}, headers=bob)
    with api_db.connect() as conn:
        n = conn.execute(
            text("SELECT count(*) FROM labels WHERE rev_id = :r AND source = 'REVIEWER'"),
            {"r": rev},
        ).scalar_one()
    assert n == 2
    detail = client.get(f"/api/edits/{rev}").json()
    assert detail["effective_label"] == {"label": "VANDALISM", "source": "REVIEWER"}
    assert {lab["reviewer_email"] for lab in detail["labels"]} == {
        "alice@revert.test",
        "bob@revert.test",
        None,
    }


def test_review_validation(
    client: TestClient, data: Data, auth_header: Callable[[str], dict[str, str]]
) -> None:
    rev = data.edit(0)
    h = auth_header("alice@revert.test")
    assert (
        client.post(f"/api/edits/{rev}/review", json={"label": "MAYBE"}, headers=h).status_code
        == 422
    )
    assert client.post("/api/edits/999/review", json={"label": "OK"}, headers=h).status_code == 404
