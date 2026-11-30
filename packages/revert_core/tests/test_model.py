"""Stage1Model: calibrated probabilities, threshold, TreeSHAP explanations, compatibility."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pytest

from revert_core.features import FEATURE_NAMES, FEATURE_VERSION, Stage1Features
from revert_core.model import IncompatibleModelError, Stage1Model, feature_matrix, sigmoid

BASE = Stage1Features(
    byte_delta=120,
    abs_delta=120,
    relative_change=0.02,
    user_is_anon=False,
    user_is_bot=False,
    is_minor=False,
    comment_empty=False,
    comment_length=30,
    hour_of_day=12,
    page_edits_short=0,
    page_edits_long=3,
    user_edits_recent=1,
    user_previously_reverted=False,
    is_new_page=False,
)
BLANKING = replace(BASE, user_is_anon=True, relative_change=-0.95, byte_delta=-9000)


def model(text: str, threshold: float = 0.5, top_k: int = 5) -> Stage1Model:
    return Stage1Model.from_text("m1", text, threshold, top_k=top_k)


def test_feature_matrix_uses_feature_names_order() -> None:
    x = feature_matrix([BASE])
    assert x.shape == (1, len(FEATURE_NAMES))
    assert x[0, FEATURE_NAMES.index("comment_length")] == 30
    assert feature_matrix([]).shape == (0, len(FEATURE_NAMES))


def test_scores_are_probabilities_and_rank_vandalism_higher(stage1_model_text: str) -> None:
    good, bad = model(stage1_model_text).score_batch([BASE, BLANKING])
    assert 0 <= good.score < bad.score <= 1
    assert bad.flagged and not good.flagged


def test_threshold_decides_flag(stage1_model_text: str) -> None:
    [verdict] = model(stage1_model_text).score_batch([BLANKING])
    assert model(stage1_model_text, threshold=verdict.score).score_batch([BLANKING])[0].flagged
    above = min(1.0, verdict.score + 1e-3)
    assert not model(stage1_model_text, threshold=above).score_batch([BLANKING])[0].flagged


def test_platt_calibration_is_affine_in_log_odds_and_keeps_ranking(
    stage1_model_text: str,
) -> None:
    plain = model(stage1_model_text)
    scaled = Stage1Model.from_text("m1", stage1_model_text, 0.5, logit_scale=0.5, logit_offset=-2)
    x = feature_matrix([BASE, BLANKING])
    np.testing.assert_allclose(scaled.raw_scores(x), 0.5 * plain.raw_scores(x) - 2, rtol=1e-12)
    assert list(np.argsort(scaled.predict_proba(x))) == list(np.argsort(plain.predict_proba(x)))


@pytest.mark.parametrize(("scale", "offset"), [(1.0, 0.0), (0.4, -1.5)])
def test_shap_values_add_up_to_the_calibrated_logit(
    stage1_model_text: str, scale: float, offset: float
) -> None:
    """TreeSHAP additivity survives calibration: sum(phi) + scaled bias + b = logit(p)."""
    m = Stage1Model.from_text("m1", stage1_model_text, 0.5, logit_scale=scale, logit_offset=offset)
    x = feature_matrix([BASE, BLANKING])
    bias = np.asarray(m.booster.predict(x, pred_contrib=True))[:, -1]
    total = m.shap_values(x).sum(axis=1) + scale * bias + offset
    np.testing.assert_allclose(total, m.raw_scores(x), rtol=1e-9)
    assert m.shap_values(x).shape == (2, len(FEATURE_NAMES))


def test_top_features_are_signed_sorted_and_capped(stage1_model_text: str) -> None:
    [verdict] = model(stage1_model_text, top_k=3).score_batch([BLANKING])
    contributions = verdict.contributions
    assert 1 <= len(contributions) <= 3
    sizes = [abs(c.contribution) for c in contributions]
    assert sizes == sorted(sizes, reverse=True)
    by_name = {c.feature: c for c in contributions}
    # Anonymous near-blanking: both push towards vandalism, values are the inputs.
    assert by_name["relative_change"].contribution > 0
    assert by_name["relative_change"].value == pytest.approx(-0.95)
    assert all(c.reason is None for c in contributions)


def test_unused_features_are_not_listed(stage1_model_text: str) -> None:
    """The tiny model never splits on is_new_page: zero SHAP, so no explanation."""
    [verdict] = model(stage1_model_text, top_k=len(FEATURE_NAMES)).score_batch([BLANKING])
    assert "is_new_page" not in {c.feature for c in verdict.contributions}


def test_empty_batch(stage1_model_text: str) -> None:
    assert model(stage1_model_text).score_batch([]) == []


def _model_with_features(names: list[str]) -> str:
    x = np.random.default_rng(1).uniform(size=(200, len(names)))
    y = (x[:, 0] > 0.5).astype(int)
    booster = lgb.train(
        {"objective": "binary", "verbose": -1}, lgb.Dataset(x, y, feature_name=names), 5
    )
    return str(booster.model_to_string())


def test_rejects_model_trained_on_other_features() -> None:
    text = _model_with_features([*FEATURE_NAMES[:-1], "something_else"])
    with pytest.raises(IncompatibleModelError, match="trained on features"):
        model(text)


def test_rejects_other_feature_version(stage1_model_text: str) -> None:
    with pytest.raises(IncompatibleModelError, match="feature version"):
        Stage1Model.from_text("m1", stage1_model_text, 0.5, feature_version=FEATURE_VERSION + 1)


def test_rejects_garbage_text() -> None:
    with pytest.raises(IncompatibleModelError, match="unreadable"):
        Stage1Model.from_text("m1", "not a model", 0.5)


def test_from_row(stage1_model_text: str) -> None:
    row = SimpleNamespace(
        version="v9",
        model_text=stage1_model_text,
        threshold=0.3,
        logit_scale=None,
        logit_offset=None,
        feature_version=FEATURE_VERSION,
    )
    m = Stage1Model.from_row(row, top_k=2)
    assert (m.version, m.threshold, m.logit_scale, m.logit_offset, m.top_k) == (
        "v9",
        0.3,
        1.0,
        0.0,
        2,
    )
    with pytest.raises(IncompatibleModelError, match="no Stage 1 artifact"):
        Stage1Model.from_row(SimpleNamespace(**{**vars(row), "model_text": None}))


def test_sigmoid() -> None:
    with np.errstate(over="raise"):
        out = sigmoid(np.array([0.0, 2.0, 1000.0, -1000.0]))
    np.testing.assert_allclose(out, [0.5, 1 / (1 + math.exp(-2)), 1.0, 0.0], atol=1e-12)
