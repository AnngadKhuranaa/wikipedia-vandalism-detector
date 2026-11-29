"""Labelling runs against the real (test) database with a mocked MediaWiki API."""

from __future__ import annotations

import threading
from datetime import timedelta
from typing import Any, cast

from prometheus_client import REGISTRY
from sqlalchemy import Engine, func, insert, select

from labeler.app import Labeler, RunResult
from labeler.store import Decision, LabelStore
from revert_core.features import FEATURE_VERSION
from revert_core.mediawiki import ApiError, MediaWikiClient
from revert_core.tables import LabelRow, LabelSkipRow, TrainingExampleRow

from .conftest import T0, FakeApi, SeedFn, edit_row, minutes, settings

NOW = T0 + timedelta(days=5)  # horizon 48 h -> cutoff T0 + 3 d


def labeler(db: Engine, api: FakeApi, **labeler_settings: Any) -> Labeler:
    return Labeler(settings(**labeler_settings), LabelStore(db), api.client(), clock=lambda: NOW)


def labels(db: Engine) -> dict[int, str]:
    with db.connect() as conn:
        rows = conn.execute(select(LabelRow.rev_id, LabelRow.label, LabelRow.source)).all()
    assert all(r.source == "AUTO_REVERT" for r in rows)
    return {r.rev_id: r.label for r in rows}


def examples(db: Engine) -> dict[int, Any]:
    with db.connect() as conn:
        return {r.rev_id: r for r in conn.execute(select(TrainingExampleRow)).all()}


def skips(db: Engine) -> set[int]:
    with db.connect() as conn:
        return set(conn.execute(select(LabelSkipRow.rev_id)).scalars())


def metric(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_labels_and_training_examples(db: Engine, api: FakeApi, seed: SeedFn) -> None:
    seed(
        [
            edit_row(100, minutes(0), user_name="A"),
            edit_row(101, minutes(5), user_name="B"),  # tagged + covered by 103
            edit_row(102, minutes(6), user_name="B"),  # only covered by 103 (no tag)
            edit_row(
                103,
                minutes(10),
                user_name="C",
                is_revert=True,
                reverted_rev_ids=[101, 102],
                revert_method="undo",
            ),
            edit_row(200, minutes(0), page_id=2),  # tagged, reverted 3 days later
            edit_row(201, minutes(3 * 24 * 60), page_id=2, is_revert=True, reverted_rev_ids=[200]),
            edit_row(300, minutes(0), page_id=3),  # page deleted -> badrevids
            edit_row(301, minutes(1), page_id=3),  # absent from the response
            edit_row(400, T0 + timedelta(days=4)),  # too young: not a candidate
        ]
    )
    seed([edit_row(302, minutes(2), page_id=3)], scored=False)
    api.tags = {
        100: [],
        101: ["mw-reverted", "visualeditor"],
        102: [],
        103: ["mw-undo"],
        200: ["mw-reverted"],
        201: ["mw-rollback"],
        301: [],
        302: [],
        400: [],
    }
    api.dropped = {301}
    vandalism_before = metric("labeler_labels_written_total", label="VANDALISM")

    result = labeler(db, api).run_once()

    assert labels(db) == {
        100: "OK",
        101: "VANDALISM",
        102: "VANDALISM",  # SPEC §8: referenced in a later revert's reverted ids
        103: "OK",
        200: "OK",  # reverted after the 48 h horizon
        201: "OK",
        302: "OK",
    }
    assert skips(db) == {300}
    assert len(api.calls) == 1 and 400 not in api.calls[0]
    assert result.batches == 1 and result.labels == {"VANDALISM": 2, "OK": 5}
    assert (result.examples, result.missing_features) == (6, 1)  # 302 was never scored
    assert (result.missing_revisions, result.unresolved, result.backlog) == (1, 1, 1)
    assert metric("labeler_labels_written_total", label="VANDALISM") - vandalism_before == 2

    ex = examples(db)
    assert set(ex) == {100, 101, 102, 103, 200, 201}
    assert ex[101].label == "VANDALISM" and ex[101].reverted_at == minutes(10)
    assert ex[101].tags == ["mw-reverted", "visualeditor"]
    assert ex[101].features == {"byte_delta": 20, "user_is_anon": False}
    assert ex[101].features_model_version == "rules-v0"
    assert ex[101].feature_version == FEATURE_VERSION
    assert ex[103].is_revert and ex[103].reverted_rev_ids == [101, 102]
    assert ex[103].revert_method == "undo" and ex[103].reverted_at is None
    assert ex[200].label == "OK" and ex[200].reverted_at == minutes(3 * 24 * 60)

    # Next run: only the unresolved revision is asked about again.
    api.calls.clear()
    api.dropped = set()
    again = labeler(db, api).run_once()
    assert api.calls == [[301]]
    assert again.labels == {"OK": 1} and again.backlog == 0
    assert labels(db)[301] == "OK"

    # Nothing left: no API calls at all.
    api.calls.clear()
    assert labeler(db, api).run_once().batches == 0 and api.calls == []


def test_write_is_idempotent(db: Engine, seed: SeedFn) -> None:
    seed([edit_row(100, minutes(0)), edit_row(101, minutes(1))])
    store = LabelStore(db)
    decisions = [
        Decision(100, minutes(0), "VANDALISM", ["mw-reverted"], minutes(3)),
        Decision(101, minutes(1), "OK", [], None),
    ]
    first = store.write(decisions, missing=[555])
    replay = store.write(decisions, missing=[555])  # e.g. crash after commit, rerun
    assert (len(first.labels), first.examples, first.skipped) == (2, 2, 1)
    assert (replay.labels, replay.examples, replay.skipped) == ({}, 0, 0)
    assert labels(db) == {100: "VANDALISM", 101: "OK"}
    assert len(examples(db)) == 2 and skips(db) == {555}


def test_reviewer_label_does_not_block_auto_label(db: Engine, api: FakeApi, seed: SeedFn) -> None:
    seed([edit_row(100, minutes(0))])
    with db.begin() as conn:
        conn.execute(
            insert(LabelRow).values(rev_id=100, source="REVIEWER", label="VANDALISM", reviewer_id=1)
        )
    api.tags = {100: []}
    labeler(db, api).run_once()
    with db.connect() as conn:
        rows = conn.execute(select(LabelRow.source, LabelRow.label).order_by(LabelRow.source))
        assert [tuple(r) for r in rows] == [("AUTO_REVERT", "OK"), ("REVIEWER", "VANDALISM")]


def test_batches_of_50_and_per_run_cap(db: Engine, api: FakeApi, seed: SeedFn) -> None:
    edits = [edit_row(1000 + i, minutes(i), page_id=10 + i) for i in range(120)]
    seed(edits)
    api.tags = {e["rev_id"]: [] for e in edits}

    capped = labeler(db, api, max_batches_per_run=2).run_once()
    assert [len(c) for c in api.calls] == [50, 50]
    assert capped.batches == 2 and capped.backlog == 20

    rest = labeler(db, api).run_once()
    assert [len(c) for c in api.calls] == [50, 50, 20]
    assert rest.backlog == 0
    # Oldest first: the second run picked up exactly the newest 20.
    assert api.calls[2] == [e["rev_id"] for e in edits[100:]]
    with db.connect() as conn:
        assert conn.execute(select(func.count()).select_from(LabelRow)).scalar_one() == 120


def test_stop_event_ends_run_between_batches(db: Engine, api: FakeApi, seed: SeedFn) -> None:
    seed([edit_row(1000 + i, minutes(i), page_id=10 + i) for i in range(60)])
    api.tags = {1000 + i: [] for i in range(60)}
    stop = threading.Event()
    lab = labeler(db, api)
    original = lab.store.write

    def write_then_stop(*a: Any, **kw: Any) -> Any:
        stop.set()
        return original(*a, **kw)

    lab.store.write = write_then_stop  # type: ignore[method-assign]
    assert lab.run_once(stop).batches == 1


class _FlakyLabeler(Labeler):
    def __init__(self, stop: threading.Event) -> None:
        super().__init__(settings(), cast(LabelStore, None), cast(MediaWikiClient, None))
        self.interval = timedelta(0)
        self.stop = stop
        self.calls = 0

    def run_once(self, stop: threading.Event | None = None) -> RunResult:
        self.calls += 1
        if self.calls == 1:
            raise ApiError("giving up after 6 attempts: HTTP 503")
        self.stop.set()
        return RunResult()


def test_run_forever_survives_a_failed_run() -> None:
    errors = metric("labeler_errors_total", stage="api")
    ok = metric("labeler_runs_total", outcome="ok")
    stop = threading.Event()
    lab = _FlakyLabeler(stop)
    lab.run_forever(stop)
    assert lab.calls == 2
    assert metric("labeler_errors_total", stage="api") - errors == 1
    assert metric("labeler_runs_total", outcome="ok") - ok == 1
    assert metric("labeler_last_success_timestamp_seconds") > 0
