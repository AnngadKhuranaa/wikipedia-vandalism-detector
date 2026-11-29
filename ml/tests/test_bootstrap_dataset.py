"""ml/bootstrap_dataset.py: parsing, revert inference, labels, resumable fetch, build."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pyarrow.parquet as pq
import pytest

import bootstrap_dataset as bd
from revert_core.config import BootstrapSettings, Settings, WikimediaSettings
from revert_core.features import FEATURE_VERSION
from revert_core.rolling import HistoryIndex, RollingWindows

T0 = datetime(2026, 11, 1, tzinfo=UTC)
FETCHED = T0 + timedelta(days=25)


def settings(**wm: Any) -> Settings:
    return Settings(
        _env_file=None,
        wikimedia=WikimediaSettings(contact_email="dev@revert.test", **wm),
        bootstrap=BootstrapSettings(request_interval_seconds=0, pages_per_part=1),
    )


def rc(rev: int, ts: datetime, **kw: Any) -> dict[str, Any]:
    return {
        "type": "edit",
        "ns": 0,
        "title": kw.pop("title", "Some page"),
        "pageid": kw.pop("pageid", 1),
        "revid": rev,
        "old_revid": rev - 1,
        "rcid": rev + 1000,
        "user": kw.pop("user", "Alice"),
        "userid": kw.pop("userid", 7),
        "bot": False,
        "new": False,
        "minor": False,
        "oldlen": 100,
        "newlen": 120,
        "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "comment": "fix",
        "tags": [],
        **kw,
    }


# ---- parsing --------------------------------------------------------------------


def test_parse_rc_maps_like_the_ingestor() -> None:
    row = bd.parse_rc(rc(5, T0, tags=["mw-undo"], minor=True), FETCHED)
    assert row is not None
    assert row["rev_id"] == 5 and row["page_id"] == 1 and row["ts"] == T0
    assert (row["old_len"], row["new_len"], row["byte_delta"]) == (100, 120, 20)
    assert row["parent_rev_id"] == 4 and row["is_minor"] and not row["user_is_anon"]
    assert row["tags"] == ["mw-undo"] and row["fetched_at"] == FETCHED


def test_parse_rc_temp_account_and_ip_are_anon() -> None:
    temp = bd.parse_rc(rc(5, T0, user="~2026-1-2", temp=True), FETCHED)
    ip = bd.parse_rc(rc(6, T0, user="1.2.3.4", userid=0, anon=True), FETCHED)
    assert temp is not None and temp["user_is_anon"]
    assert ip is not None and ip["user_is_anon"] and ip["user_id"] is None


def test_parse_rc_hidden_user_and_comment() -> None:
    entry = rc(5, T0, userhidden=True, commenthidden=True)
    del entry["user"], entry["userid"], entry["comment"]
    row = bd.parse_rc(entry, FETCHED)
    assert row is not None
    assert row["user_name"] is None and row["user_id"] is None and not row["user_is_anon"]
    assert row["comment"] == ""


def test_parse_rc_skips_non_edits() -> None:
    assert bd.parse_rc(rc(5, T0, type="new"), FETCHED) is None
    assert bd.parse_rc(rc(5, T0, ns=1), FETCHED) is None


def test_revert_method_from_tags() -> None:
    assert bd.revert_method(["mw-undo", "mw-reverted"]) == "undo"
    assert bd.revert_method(["mw-manual-revert", "mw-rollback"]) == "rollback"
    assert bd.revert_method(["visualeditor"]) is None


# ---- revert inference + labels ------------------------------------------------

R, V, RV = bd.IS_REVERT, bd.IS_REVERTED, bd.IS_REVERT | bd.IS_REVERTED


def test_infer_reverts_run_before_revert() -> None:
    # rev: 1 ok, 2 V, 3 V, 4 R  -> 4 reverted [2, 3]
    links = bd.infer_reverts([1, 1, 1, 1], [1, 2, 3, 4], [0, V, V, R])
    assert links.ranges == {3: (2, 3)}
    assert links.reverted_by == {1: 3, 2: 3}


def test_infer_reverts_ok_edit_breaks_run_and_pages_are_separate() -> None:
    # page 1: 10 V, 11 ok, 12 R (nothing directly before it is reverted)
    # page 2: 20 V (interleaved rows), 21 R
    links = bd.infer_reverts([1, 2, 1, 1, 2], [10, 20, 11, 12, 21], [V, V, 0, R, R])
    assert links.ranges == {4: (20, 20)}
    assert links.reverted_by == {1: 4}


def test_infer_reverts_revert_war() -> None:
    # 1 V, 2 RV (reverts 1, is itself reverted), 3 R (reverts 2); unsorted input order.
    links = bd.infer_reverts([1, 1, 1], [3, 1, 2], [R, V, RV])
    assert links.ranges == {2: (1, 1), 0: (2, 2)}
    assert links.reverted_by == {1: 2, 2: 0}


H48 = timedelta(hours=48)


@pytest.mark.parametrize(
    ("reverted", "delay", "age", "expected"),
    [
        (True, timedelta(minutes=5), timedelta(days=3), "VANDALISM"),
        (True, None, timedelta(hours=1), "VANDALISM"),  # revert not in our data
        (True, timedelta(days=3), timedelta(days=5), "OK"),  # after the horizon
        (False, None, timedelta(days=3), "OK"),
        (False, None, timedelta(hours=47), None),  # pending
    ],
)
def test_auto_label(
    reverted: bool, delay: timedelta | None, age: timedelta, expected: str | None
) -> None:
    assert bd.auto_label(reverted, delay, age, H48) == expected


# ---- API client ------------------------------------------------------------------


def make_client(
    handler: Callable[[httpx2.Request], httpx2.Response], **wm: Any
) -> tuple[bd.MediaWikiClient, list[float]]:
    slept: list[float] = []
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    s = settings(**wm)
    return bd.MediaWikiClient(http, s.wikimedia, 0.0, sleep=slept.append), slept


def test_client_retries_5xx_and_maxlag_honouring_retry_after() -> None:
    responses = iter(
        [
            httpx2.Response(503),
            httpx2.Response(200, json={"error": {"code": "maxlag"}}, headers={"Retry-After": "7"}),
            httpx2.Response(200, json={"query": {"recentchanges": []}}),
        ]
    )
    sent: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return next(responses)

    client, slept = make_client(handler)
    assert client.query({"action": "query"}) == {"query": {"recentchanges": []}}
    assert client.requests == 3 and client.retries == 2
    assert slept[-1] >= 7
    params = sent[0].url.params
    assert params["maxlag"] == "5" and params["format"] == "json"


def test_client_raises_on_non_retryable_error_and_after_max_retries() -> None:
    client, _ = make_client(lambda r: httpx2.Response(200, json={"error": {"code": "badvalue"}}))
    with pytest.raises(bd.ApiError, match="badvalue"):
        client.query({})
    client, slept = make_client(lambda r: httpx2.Response(429), max_retries=2)
    with pytest.raises(bd.ApiError, match="giving up"):
        client.query({})
    assert len(slept) == 2


def test_client_paces_requests() -> None:
    now = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    http = httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json={})))
    client = bd.MediaWikiClient(http, settings().wikimedia, 1.0, sleep=sleep, clock=lambda: now[0])
    client.query({})
    now[0] += 0.25
    client.query({})
    assert slept == [0.75]


# ---- fetch (resume) -----------------------------------------------------------

PAGES = {
    None: ([rc(1, T0), rc(2, T0 + timedelta(minutes=1))], "A"),
    "A": ([rc(3, T0 + timedelta(minutes=2))], "B"),
    "B": ([rc(4, T0 + timedelta(minutes=3)), rc(5, T0, type="log")], None),
}


def api(fail_on: str | None = None) -> Callable[[httpx2.Request], httpx2.Response]:
    def handler(request: httpx2.Request) -> httpx2.Response:
        params = request.url.params
        assert params["rcnamespace"] == "0" and params["rctype"] == "edit"
        assert params["rcdir"] == "newer" and params["rcstart"] < params["rcend"]
        token = params.get("rccontinue")
        if token == fail_on:
            raise httpx2.ConnectError("boom")
        rows, nxt = PAGES[token]
        body: dict[str, Any] = {"query": {"recentchanges": rows}}
        if nxt:
            body["continue"] = {"rccontinue": nxt, "continue": "-||"}
        return httpx2.Response(200, json=body)

    return handler


def test_fetch_resumes_after_interruption_without_duplicates(tmp_path: Path) -> None:
    s = settings(max_retries=0)
    now = lambda: FETCHED  # noqa: E731
    client, _ = make_client(api(fail_on="B"), max_retries=0)
    with pytest.raises(bd.ApiError):
        bd.fetch(client, s, tmp_path, days=30, now=now)
    state = json.loads((tmp_path / "fetch_state.json").read_text())
    assert state["continue_params"] == {"rccontinue": "B", "continue": "-||"}
    assert state["rows"] == 3 and not state["done"]
    window = (state["window_start"], state["window_end"])

    client, _ = make_client(api())
    final = bd.fetch(client, s, tmp_path, days=1, now=lambda: FETCHED + timedelta(days=1))
    assert final.done and final.rows == 4
    assert (final.window_start, final.window_end) == window  # window fixed at first run
    revs = bd.load_raw(tmp_path / "raw")["rev_id"].to_pylist()
    assert revs == [1, 2, 3, 4]

    # Already complete: no requests.
    client, _ = make_client(lambda r: pytest.fail("no request expected"))
    assert bd.fetch(client, s, tmp_path, days=30).done


# ---- build ----------------------------------------------------------------------


def write_raw(out: Path, entries: list[dict[str, Any]], fetched: datetime = FETCHED) -> None:
    (out / "raw").mkdir(parents=True)
    rows = [r for e in entries if (r := bd.parse_rc(e, fetched)) is not None]
    bd._write_part(out / "raw" / "part-00000.parquet", rows)
    bd.FetchState(
        window_start=bd.iso(T0), window_end=bd.iso(fetched), rows=len(rows), done=True
    ).save(out / "fetch_state.json")


def by_rev(out: Path) -> dict[int, dict[str, Any]]:
    return {r["rev_id"]: r for r in pq.read_table(out / "dataset.parquet").to_pylist()}


def test_build_labels_reverts_and_features(tmp_path: Path) -> None:
    def m(minutes: float) -> datetime:
        return T0 + timedelta(minutes=minutes)

    write_raw(
        tmp_path,
        [
            rc(1, m(0), user="A"),
            rc(2, m(5), user="B", tags=["mw-reverted"], oldlen=100, newlen=0),
            rc(3, m(10), user="C", tags=["mw-undo"]),
            rc(4, m(60), user="B"),  # B was reverted 50 min earlier
            rc(10, m(0), pageid=2, user="D", tags=["mw-reverted"]),
            rc(11, m(3 * 24 * 60), pageid=2, user="E", tags=["mw-rollback"]),  # 3 days later
            rc(20, FETCHED - timedelta(hours=1), pageid=3, user="F"),  # too young
        ],
    )
    report = bd.build(settings(), tmp_path)
    rows = by_rev(tmp_path)

    assert rows[2]["label"] == "VANDALISM" and rows[2]["reverted_by_rev_id"] == 3
    assert rows[2]["revert_delay_seconds"] == 300 and rows[2]["relative_change"] == -1.0
    assert rows[3]["is_revert"] and rows[3]["revert_method"] == "undo"
    assert rows[3]["reverted_rev_ids"] == [2]
    assert rows[4]["user_previously_reverted"] and not rows[2]["user_previously_reverted"]
    assert rows[4]["page_edits_short"] == 0 and rows[4]["page_edits_long"] == 3
    assert rows[10]["is_reverted"] and rows[10]["label"] == "OK"  # reverted after 48 h
    assert rows[20]["label"] is None
    assert rows[1]["label"] == "OK" and rows[1]["feature_version"] == FEATURE_VERSION

    assert report["rows"] == 7
    assert report["labels"] == {
        "VANDALISM": 1,
        "OK": 5,
        "pending": 1,
        "positive_rate": round(1 / 6, 4),
        "horizon_hours": 48,
        "reverted_after_horizon_labelled_ok": 1,
    }
    assert report["time_range"]["min_ts"] == bd.iso(T0)
    assert report["reverts"] == {
        "total": 2,
        "by_method": {"undo": 1, "rollback": 1},
        "with_inferred_range": 2,
    }
    assert "# Bootstrap dataset report" in (tmp_path / "REPORT.md").read_text()
    assert json.loads((tmp_path / "report.json").read_text())["rows"] == 7


def test_daily_trimmed_history_equals_full_history(tmp_path: Path) -> None:
    """The per-day build must give exactly what one full-history HistoryIndex gives."""
    rnd = random.Random(42)  # noqa: S311  (synthetic test data)
    entries: list[dict[str, Any]] = []
    last_on_page: dict[int, list[int]] = {}
    ts, rev = T0, 1000
    while ts < T0 + timedelta(days=20):
        ts += timedelta(seconds=rnd.randint(0, 1200))  # same-second ties included
        rev += 1
        page = rnd.randint(1, 8)
        tags: list[str] = []
        prior = last_on_page.setdefault(page, [])
        if prior and rnd.random() < 0.12:  # revert the last 1-2 edits on the page
            tags.append(rnd.choice(list(bd.REVERT_TAGS)))
            for entry in entries:
                if entry["revid"] in prior[-rnd.randint(1, 2) :]:
                    entry["tags"].append(bd.REVERTED_TAG)
        prior.append(rev)
        entries.append(rc(rev, ts, pageid=page, user=f"u{rnd.randint(1, 40)}", tags=tags))
    write_raw(tmp_path, entries)
    s = settings()
    bd.build(s, tmp_path)
    got = by_rev(tmp_path)

    table = bd.load_raw(tmp_path / "raw")
    raw = table.to_pylist()
    flags = [
        (bd.IS_REVERT if bd.revert_method(r["tags"]) else 0)
        | (bd.IS_REVERTED if bd.REVERTED_TAG in r["tags"] else 0)
        for r in raw
    ]
    links = bd.infer_reverts([r["page_id"] for r in raw], [r["rev_id"] for r in raw], flags)
    edits = [
        bd.BootstrapEdit(
            **{k: r[k] for k in ("rev_id", "ts", "page_id", "user_name")},
            **{k: r[k] for k in ("user_is_anon", "user_is_bot", "is_minor", "comment")},
            **{k: r[k] for k in ("old_len", "new_len", "byte_delta", "parent_rev_id")},
            is_revert=bool(flags[i] & bd.IS_REVERT),
            reverted_rev_ids=sorted(set(links.ranges[i])) if i in links.ranges else None,
        )
        for i, r in enumerate(raw)
    ]
    windows = RollingWindows.from_settings(s.scoring)
    full = HistoryIndex(edits, windows)
    names = ("page_edits_short", "page_edits_long", "user_edits_recent")
    old_only = 0
    for e in edits:
        want = full.counts_for(e)
        row = got[e.rev_id]
        assert tuple(row[n] for n in names) == tuple(getattr(want, n) for n in names)
        assert row["user_previously_reverted"] == want.user_previously_reverted, e.rev_id
        # Count targets whose "previously reverted" relies only on edits > 24 h old,
        # i.e. on the lookback part of the trimmed history.
        if want.user_previously_reverted:
            recent = [
                u
                for u in edits
                if u.user_name == e.user_name
                and e.ts - timedelta(hours=24) <= u.ts <= e.ts
                and u.rev_id < e.rev_id
            ]
            recent_index = HistoryIndex(
                [*recent, *(x for x in edits if x.is_revert and x.ts <= e.ts), e], windows
            )
            old_only += not recent_index.counts_for(e).user_previously_reverted
    assert len(got) == len(edits)
    assert old_only > 0
