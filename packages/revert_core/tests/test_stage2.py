"""Two-stage serving model: routing by trigger, combiner, additive explanations, artifact."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from revert_core.features import FEATURE_NAMES, Stage1Features
from revert_core.model import IncompatibleModelError, Stage1Model
from revert_core.stage2 import (
    NGRAM_FEATURE,
    Combiner,
    Stage2Model,
    TextParams,
    TwoStageModel,
    load_scorer,
)
from revert_core.text_features import STAGE2_FEATURE_NAMES
from revert_core.textdiff import TextDiff

PARAMS = TextParams(
    ngram_min=2,
    ngram_max=4,
    tfidf_max_chars=1000,
    max_text_chars=20_000,
    blanking_fraction=0.9,
    repeat_run_min=4,
)
N_HAND = len(STAGE2_FEATURE_NAMES)


def stage2_model() -> Stage2Model:
    """'lol' n-grams and profanity push up; everything else is neutral."""
    ngrams = [" lo", "lol", "ol ", " ok"]
    weights = [1.0, 2.0, 1.0, -1.5]
    hand_w = [0.0] * N_HAND
    hand_w[STAGE2_FEATURE_NAMES.index("profanity_hits")] = 1.5
    return Stage2Model(
        PARAMS, ngrams, [1.0] * 4, weights, [0.0] * N_HAND, [1.0] * N_HAND, hand_w, -1.0
    )


def feats(anon: bool, rel: float) -> Stage1Features:
    base: dict[str, Any] = dict.fromkeys(FEATURE_NAMES, 0)
    base.update(user_is_anon=anon, relative_change=rel, byte_delta=int(rel * 1000))
    return Stage1Features(**base)


@pytest.fixture
def model(stage1_model_text: str) -> TwoStageModel:
    s1 = Stage1Model.from_text("s1", stage1_model_text, 0.5)
    return TwoStageModel(
        "s2", s1, stage2_model(), Combiner(0.8, 1.2, -0.3), threshold=0.5, trigger=0.2,
        base_version="s1", top_k=50,
    )  # fmt: skip


BAD_DIFF = TextDiff("lol you suck", "", 1000, 1012)
OK_DIFF = TextDiff("ok", "", 1000, 1002)


def test_below_trigger_keeps_stage1_and_skips_stage2(model: TwoStageModel) -> None:
    f = feats(anon=False, rel=0.4)  # benign: low Stage 1
    p1 = float(model.stage1_proba([f])[0])
    assert p1 < model.trigger
    (v,) = model.score_with_diffs([f], [BAD_DIFF])
    assert v.stage2_score is None
    assert v.score == v.stage1_score == pytest.approx(p1, abs=1e-6)


def test_triggered_edit_gets_the_combined_score(model: TwoStageModel) -> None:
    f = feats(anon=True, rel=-0.9)
    l1 = float(model.stage1.raw_scores(np.array([f.as_vector()]))[0])
    assert 1 / (1 + math.exp(-l1)) >= model.trigger
    l2 = model.stage2.logit(BAD_DIFF)
    (bad,) = model.score_with_diffs([f], [BAD_DIFF])
    expected = 1 / (1 + math.exp(-(0.8 * l1 + 1.2 * l2 - 0.3)))
    assert bad.score == pytest.approx(expected, abs=1e-6)
    assert bad.stage2_score == pytest.approx(1 / (1 + math.exp(-l2)), abs=1e-6)
    (ok,) = model.score_with_diffs([f], [OK_DIFF])
    assert ok.score < bad.score
    assert bad.flagged == (bad.score >= model.threshold)


def test_no_diff_falls_back_to_stage1(model: TwoStageModel) -> None:
    f = feats(anon=True, rel=-0.9)
    (v,) = model.score_with_diffs([f], [None])
    assert v.stage2_score is None and v.score == v.stage1_score
    assert [x.score for x in model.score_batch([f])] == [v.score]


def test_explanations_add_up_to_the_final_logit(model: TwoStageModel) -> None:
    f = feats(anon=True, rel=-0.9)
    (v,) = model.score_with_diffs([f], [BAD_DIFF])
    x = np.array([f.as_vector()])
    # Biases: Stage 1's SHAP expected value and Stage 2's intercept, both scaled.
    contrib = model.stage1.booster.predict(x, pred_contrib=True)[0]
    s1_bias = model.stage1.logit_scale * contrib[-1] + model.stage1.logit_offset
    bias = 0.8 * s1_bias + 1.2 * model.stage2.intercept - 0.3
    total = bias + sum(c.contribution for c in v.contributions)
    assert total == pytest.approx(math.log(v.score / (1 - v.score)), abs=1e-4)
    names = {c.feature: c for c in v.contributions}
    assert "profanity_hits" in names
    reason = names[NGRAM_FEATURE].reason
    assert reason is not None and '"lol"' in reason


def test_top_k_limits_and_orders_by_magnitude(stage1_model_text: str) -> None:
    s1 = Stage1Model.from_text("s1", stage1_model_text, 0.5)
    m = TwoStageModel("s2", s1, stage2_model(), Combiner(1, 1, 0), 0.5, 0.0, top_k=3)
    (v,) = m.score_with_diffs([feats(True, -0.9)], [BAD_DIFF])
    mags = [abs(c.contribution) for c in v.contributions]
    assert len(mags) == 3 and mags == sorted(mags, reverse=True)


def test_artifact_round_trip_scores_identically(
    model: TwoStageModel, stage1_model_text: str
) -> None:
    text = json.dumps(model.artifact())
    row = SimpleNamespace(
        version="s2",
        model_text=stage1_model_text,
        threshold=0.5,
        logit_scale=1.0,
        logit_offset=0.0,
        feature_version=1,
        stage2_model=text,
    )
    loaded = load_scorer(row, top_k=50)
    assert isinstance(loaded, TwoStageModel)
    assert loaded.trigger == 0.2 and loaded.base_version == "s1"
    fs = [feats(True, -0.9), feats(False, 0.3)]
    assert loaded.score_with_diffs(fs, [BAD_DIFF, OK_DIFF]) == model.score_with_diffs(
        fs, [BAD_DIFF, OK_DIFF]
    )
    # Without an artifact the row is a plain Stage 1 model.
    row.stage2_model = None
    assert isinstance(load_scorer(row), Stage1Model)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"text_feature_version": 99}, "text feature version"),
        ({"kind": "other"}, "unknown stage 2 kind"),
        ({"hand_features": ["x"]}, "trained on"),
    ],
)
def test_incompatible_artifacts_are_refused(
    model: TwoStageModel, change: dict[str, object], message: str
) -> None:
    art = {**model.artifact(), **change}
    with pytest.raises(IncompatibleModelError, match=message):
        TwoStageModel.from_artifact("s2", model.stage1, 0.5, json.dumps(art))
    with pytest.raises(IncompatibleModelError):
        TwoStageModel.from_artifact("s2", model.stage1, 0.5, "{not json")
