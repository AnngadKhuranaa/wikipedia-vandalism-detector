"""Two-stage scoring in the worker: who gets a diff, what is stored, failure fallback, reload."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pytest
from prometheus_client import REGISTRY
from sqlalchemy import Engine, insert, text, update

from revert_core.config import Settings
from revert_core.mediawiki import ApiError
from revert_core.model import Stage1Model
from revert_core.models import Edit
from revert_core.revisions import FetchStats
from revert_core.stage2 import Combiner, Stage2Model, TextParams, TwoStageModel
from revert_core.tables import ModelVersionRow
from revert_core.text_features import STAGE2_FEATURE_NAMES
from revert_core.textdiff import TextDiff
from worker.models import ActiveModelSource
from worker.scoring import ScoreStore, StaticSource
from worker.store import EditStore

MakeEdit = Callable[..., Edit]
N_HAND = len(STAGE2_FEATURE_NAMES)
PARAMS = TextParams(2, 4, 1000, 20_000, 0.9, 4)


class FakeDiffs:
    """DiffSource: profane text for rev_ids in ``bad``, a neutral fix otherwise."""

    def __init__(self, bad: set[int], missing: set[int] | None = None) -> None:
        self.bad = bad
        self.missing = missing or set()
        self.calls: list[list[tuple[int, int | None]]] = []
        self.stats = FetchStats()
        self.fail = False

    def diffs(self, edits: Sequence[tuple[int, int | None]]) -> Mapping[int, TextDiff | None]:
        self.calls.append(list(edits))
        if self.fail:
            raise ApiError("giving up after 3 attempts: HTTP 503")
        self.stats.requests += 1
        return {
            rev: None
            if rev in self.missing
            else TextDiff("lol you suck" if rev in self.bad else "fixed typo", "", 5000, 100)
            for rev, _ in edits
        }


def two_stage(stage1_model_text: str, version: str = "ts1", trigger: float = 0.3) -> TwoStageModel:
    hand_w = [0.0] * N_HAND
    hand_w[STAGE2_FEATURE_NAMES.index("profanity_hits")] = 3.0
    s2 = Stage2Model(
        PARAMS, [" lo", "lol"], [1.0, 1.0], [1.0, 2.0], [0.0] * N_HAND, [1.0] * N_HAND, hand_w, -2.0
    )
    s1 = Stage1Model.from_text("base", stage1_model_text, 0.5)
    return TwoStageModel(version, s1, s2, Combiner(1.0, 1.0, 0.0), 0.5, trigger, "base")


def anon_blanking(make_edit: MakeEdit, rev_id: int) -> Edit:
    """High Stage 1 score (the fixture model: anon + page shrinking = bad)."""
    return make_edit(
        rev_id=rev_id,
        parent_rev_id=rev_id - 1,
        user_name="~2026-1-1",
        user_is_anon=True,
        comment="",
        old_len=5000,
        new_len=100,
        byte_delta=-4900,
    )


def stored(db: Engine) -> dict[int, Any]:
    with db.connect() as conn:
        return {r.rev_id: r for r in conn.execute(text("SELECT * FROM scores")).mappings()}


def stage2_count(outcome: str) -> float:
    return REGISTRY.get_sample_value("worker_stage2_edits_total", {"outcome": outcome}) or 0.0


def test_only_triggered_edits_are_fetched_and_scored_by_stage2(
    db: Engine, make_edit: MakeEdit, stage1_model_text: str
) -> None:
    model = two_stage(stage1_model_text)
    benign = make_edit(rev_id=900)  # registered, page grew: low Stage 1
    bad, clean = anon_blanking(make_edit, 901), anon_blanking(make_edit, 903)
    edits = [benign, bad, clean]
    EditStore(db).upsert_edits(edits)
    diffs = FakeDiffs(bad={901})
    before = stage2_count("scored")

    result = ScoreStore(db, Settings(), StaticSource(model), diffs).score_edits(edits)

    # One batched call with just the triggered edits and their parents.
    assert diffs.calls == [[(901, 900), (903, 902)]]
    assert stage2_count("scored") - before == 2
    rows = stored(db)
    assert rows[900]["stage2_score"] is None
    assert rows[900]["final_score"] == rows[900]["stage1_score"]
    assert rows[901]["stage2_score"] > rows[903]["stage2_score"]
    assert rows[901]["final_score"] > rows[903]["final_score"]
    assert rows[901]["stage1_score"] == pytest.approx(rows[903]["stage1_score"])
    features = {c["feature"] for c in rows[901]["top_features"]}
    assert "profanity_hits" in features
    # The flag message carries both stages.
    flags = {f.rev_id: f for f in result.flagged}
    assert 901 in flags and flags[901].stage2_score == rows[901]["stage2_score"]


def test_replay_does_not_fetch_again(
    db: Engine, make_edit: MakeEdit, stage1_model_text: str
) -> None:
    model = two_stage(stage1_model_text)
    edits = [anon_blanking(make_edit, 911)]
    EditStore(db).upsert_edits(edits)
    diffs = FakeDiffs(bad={911})
    store = ScoreStore(db, Settings(), StaticSource(model), diffs)
    first = store.score_edits(edits)
    again = store.score_edits(edits)
    assert len(diffs.calls) == 1
    assert again.inserted == 0 and again.flagged == first.flagged


def test_api_failure_keeps_stage1_and_does_not_block(
    db: Engine, make_edit: MakeEdit, stage1_model_text: str
) -> None:
    model = two_stage(stage1_model_text)
    edits = [anon_blanking(make_edit, 921)]
    EditStore(db).upsert_edits(edits)
    diffs = FakeDiffs(bad={921})
    diffs.fail = True
    before = stage2_count("error")
    result = ScoreStore(db, Settings(), StaticSource(model), diffs).score_edits(edits)
    assert result.inserted == 1
    assert stage2_count("error") - before == 1
    row = stored(db)[921]
    assert row["stage2_score"] is None and row["final_score"] == row["stage1_score"]
    assert row["flagged"] == (row["final_score"] >= model.threshold)


def test_missing_revision_and_no_fetcher_fall_back_to_stage1(
    db: Engine, make_edit: MakeEdit, stage1_model_text: str
) -> None:
    model = two_stage(stage1_model_text)
    edits = [anon_blanking(make_edit, 931), anon_blanking(make_edit, 933)]
    EditStore(db).upsert_edits(edits)
    ScoreStore(db, Settings(), StaticSource(model), FakeDiffs(set(), missing={931})).score_edits(
        edits[:1]
    )
    disabled = stage2_count("disabled")
    ScoreStore(db, Settings(), StaticSource(model), None).score_edits(edits[1:])
    rows = stored(db)
    assert rows[931]["stage2_score"] is None and rows[933]["stage2_score"] is None
    assert stage2_count("disabled") - disabled == 1


def test_active_two_stage_row_is_loaded_by_the_worker(
    db: Engine, make_edit: MakeEdit, stage1_model_text: str
) -> None:
    model = two_stage(stage1_model_text, version="lgbm-s2-test")
    with db.begin() as conn:
        conn.execute(text("TRUNCATE model_versions"))
        conn.execute(
            insert(ModelVersionRow).values(
                version=model.version,
                train_rows=1,
                metrics={},
                is_active=True,
                threshold=model.threshold,
                logit_scale=1.0,
                logit_offset=0.0,
                feature_version=1,
                model_text=stage1_model_text,
                stage2_model=json.dumps(model.artifact()),
            )
        )
    src = ActiveModelSource(db, Settings(_env_file=None))
    scorer = src.current()
    assert isinstance(scorer, TwoStageModel) and scorer.trigger == model.trigger

    edits = [anon_blanking(make_edit, 941)]
    EditStore(db).upsert_edits(edits)
    ScoreStore(db, Settings(), src, FakeDiffs(bad={941})).score_edits(edits)
    row = stored(db)[941]
    assert row["model_version"] == "lgbm-s2-test" and row["stage2_score"] is not None

    # A broken artifact is refused; the previous scorer stays.
    with db.begin() as conn:
        conn.execute(update(ModelVersionRow).values(is_active=False))
        conn.execute(
            insert(ModelVersionRow).values(
                version="broken",
                train_rows=1,
                metrics={},
                is_active=True,
                threshold=0.5,
                feature_version=1,
                model_text=stage1_model_text,
                stage2_model="{}",
            )
        )
    src.refresh()
    assert src.current_scorer.model_version == "lgbm-s2-test"
