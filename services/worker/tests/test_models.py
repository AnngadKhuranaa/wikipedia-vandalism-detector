"""Active model source (hot reload, fallback) and scoring with a model."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from prometheus_client import REGISTRY
from sqlalchemy import Engine, insert, text, update

from revert_core.config import Settings, WorkerSettings
from revert_core.features import FEATURE_NAMES, FEATURE_VERSION
from revert_core.model import Stage1Model
from revert_core.models import Edit
from revert_core.tables import ModelVersionRow
from worker.models import ActiveModelSource
from worker.scoring import ScoreStore, StaticSource
from worker.store import EditStore

MakeEdit = Callable[..., Edit]
POLL = 30.0


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def mdb(db: Engine) -> Engine:
    with db.begin() as conn:
        conn.execute(text("TRUNCATE model_versions"))
    return db


def add_model(
    engine: Engine, version: str, model_text: str, active: bool = True, threshold: float = 0.5
) -> None:
    with engine.begin() as conn:
        if active:
            conn.execute(
                update(ModelVersionRow)
                .where(ModelVersionRow.is_active.is_(True))
                .values(is_active=False)
            )
        conn.execute(
            insert(ModelVersionRow).values(
                version=version,
                train_rows=1,
                metrics={},
                is_active=active,
                threshold=threshold,
                logit_offset=0.0,
                feature_version=FEATURE_VERSION,
                feature_names=list(FEATURE_NAMES),
                model_text=model_text,
            )
        )


def set_active(engine: Engine, version: str | None) -> None:
    with engine.begin() as conn:
        conn.execute(update(ModelVersionRow).values(is_active=False))
        if version is not None:
            conn.execute(
                update(ModelVersionRow)
                .where(ModelVersionRow.version == version)
                .values(is_active=True)
            )


def source(engine: Engine, clock: Clock) -> ActiveModelSource:
    settings = Settings(_env_file=None, worker=WorkerSettings(model_poll_seconds=POLL))
    return ActiveModelSource(engine, settings, clock=clock)


def gauge(version: str) -> float | None:
    return REGISTRY.get_sample_value("worker_model_info", {"version": version})


def load_errors() -> float:
    return REGISTRY.get_sample_value("worker_model_load_errors_total") or 0.0


def test_no_active_model_falls_back_to_rules(mdb: Engine) -> None:
    src = source(mdb, Clock())
    assert src.current().model_version == "rules-v0"


def test_picks_up_a_promotion_after_the_poll_interval(mdb: Engine, stage1_model_text: str) -> None:
    clock = Clock()
    src = source(mdb, clock)
    assert src.current().model_version == "rules-v0"

    add_model(mdb, "m1", stage1_model_text)
    clock.now += POLL - 1
    assert src.current().model_version == "rules-v0"  # not polled yet
    clock.now += 1
    scorer = src.current()
    assert isinstance(scorer, Stage1Model) and scorer.version == "m1"
    assert gauge("m1") == 1


def test_hot_reloads_on_version_change_and_reuses_loaded_model(
    mdb: Engine, stage1_model_text: str
) -> None:
    clock = Clock()
    add_model(mdb, "m1", stage1_model_text)
    src = source(mdb, clock)
    first = src.current()
    clock.now += POLL
    assert src.current() is first  # same version: not reloaded

    add_model(mdb, "m2", stage1_model_text, threshold=0.9)
    clock.now += POLL
    second = src.current()
    assert isinstance(second, Stage1Model)
    assert (second.version, second.threshold) == ("m2", 0.9)


def test_deactivating_rolls_back_to_rules(mdb: Engine, stage1_model_text: str) -> None:
    clock = Clock()
    add_model(mdb, "m1", stage1_model_text)
    src = source(mdb, clock)
    assert src.current().model_version == "m1"
    set_active(mdb, None)
    clock.now += POLL
    assert src.current().model_version == "rules-v0"


def test_unloadable_model_keeps_the_previous_scorer(mdb: Engine, stage1_model_text: str) -> None:
    clock = Clock()
    add_model(mdb, "m1", stage1_model_text)
    src = source(mdb, clock)
    assert src.current().model_version == "m1"

    errors = load_errors()
    add_model(mdb, "broken", "not a model")
    clock.now += POLL
    assert src.current().model_version == "m1"
    assert load_errors() == errors + 1
    clock.now += POLL
    src.current()  # not retried every poll
    assert load_errors() == errors + 1


def test_outage_is_retried_on_the_next_call(mdb: Engine, stage1_model_text: str) -> None:
    clock = Clock()
    add_model(mdb, "m1", stage1_model_text)
    src = source(mdb, clock)
    calls = {"n": 0}
    real = src.refresh

    def flaky() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("db down")
        real()

    src.refresh = flaky  # type: ignore[method-assign]
    with pytest.raises(ConnectionError):
        src.current()
    assert src.current().model_version == "m1"  # polled again at once, no wait


# ---- ScoreStore with a model -----------------------------------------------------


def vandalism(make_edit: MakeEdit, rev_id: int, **over: Any) -> Edit:
    return make_edit(
        rev_id=rev_id,
        user_name="~2026-1-1",
        user_is_anon=True,
        comment="",
        old_len=5000,
        new_len=100,
        byte_delta=-4900,
        **over,
    )


def test_model_scores_are_stored_with_shap_explanations(
    db: Engine, make_edit: MakeEdit, stage1_model_text: str
) -> None:
    model = Stage1Model.from_text("m1", stage1_model_text, threshold=0.5, top_k=5)
    edits = [make_edit(rev_id=700), vandalism(make_edit, 701)]
    EditStore(db).upsert_edits(edits)
    result = ScoreStore(db, Settings(), StaticSource(model)).score_edits(edits)

    assert (result.scored, result.inserted) == (2, 2)
    assert [f.rev_id for f in result.flagged] == [701]
    [flag] = result.flagged
    assert flag.model_version == "m1" and flag.final_score == flag.stage1_score >= 0.5
    with db.connect() as conn:
        rows = {r.rev_id: r for r in conn.execute(text("SELECT * FROM scores")).mappings()}
    bad = rows[701]
    assert bad["model_version"] == "m1" and bad["flagged"]
    assert 1 <= len(bad["top_features"]) <= 5
    assert all(c["reason"] is None for c in bad["top_features"])
    sizes = [abs(c["contribution"]) for c in bad["top_features"]]
    assert sizes == sorted(sizes, reverse=True)
    assert not rows[700]["flagged"] and rows[700]["final_score"] < bad["final_score"]


def test_store_uses_one_scorer_per_batch(
    mdb: Engine, make_edit: MakeEdit, stage1_model_text: str
) -> None:
    """A promotion between batches: the next batch is written under the new version."""
    clock = Clock()
    src = source(mdb, clock)
    store = ScoreStore(mdb, Settings(), src)
    first = [vandalism(make_edit, 801)]
    EditStore(mdb).upsert_edits(first)
    assert store.score_edits(first).flagged[0].model_version == "rules-v0"

    add_model(mdb, "m1", stage1_model_text)
    clock.now += POLL
    second = [vandalism(make_edit, 802)]
    EditStore(mdb).upsert_edits(second)
    assert store.score_edits(second).flagged[0].model_version == "m1"
