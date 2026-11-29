"""Rule score v0: each rule, combination, clipping, threshold, explanations."""

from __future__ import annotations

from dataclasses import replace

import pytest

from revert_core.config import RuleScoreSettings, ScoringSettings
from revert_core.features import Stage1Features
from revert_core.rules import RuleScorer

CFG = RuleScoreSettings()
SCORER = RuleScorer(CFG, ScoringSettings())

# A registered user's ordinary edit: no rule fires.
BENIGN = Stage1Features(
    byte_delta=120,
    abs_delta=120,
    relative_change=0.01,
    user_is_anon=False,
    user_is_bot=False,
    is_minor=False,
    comment_empty=False,
    comment_length=20,
    hour_of_day=12,
    page_edits_short=0,
    page_edits_long=3,
    user_edits_recent=1,
    user_previously_reverted=False,
    is_new_page=False,
)


def test_benign_edit_scores_zero() -> None:
    result = SCORER.score(BENIGN)
    assert result.score == 0.0
    assert not result.flagged
    assert result.contributions == []


@pytest.mark.parametrize(
    ("changes", "feature", "weight"),
    [
        ({"user_is_anon": True}, "user_is_anon", CFG.anon_weight),
        (
            {"user_previously_reverted": True},
            "user_previously_reverted",
            CFG.previously_reverted_weight,
        ),
        ({"comment_empty": True, "comment_length": 0}, "comment_empty", CFG.empty_comment_weight),
        ({"byte_delta": -CFG.large_removal_bytes}, "byte_delta", CFG.large_removal_weight),
        ({"relative_change": -CFG.blanking_fraction}, "relative_change", CFG.blanking_weight),
        ({"user_edits_recent": CFG.user_burst_edits}, "user_edits_recent", CFG.user_burst_weight),
        ({"page_edits_short": CFG.hot_page_edits}, "page_edits_short", CFG.hot_page_weight),
    ],
)
def test_each_rule_fires_at_its_cutoff(
    changes: dict[str, object], feature: str, weight: float
) -> None:
    result = SCORER.score(replace(BENIGN, **changes))  # type: ignore[arg-type]
    assert result.score == pytest.approx(weight)
    [c] = result.contributions
    assert (c.feature, c.contribution) == (feature, weight)
    assert c.reason


@pytest.mark.parametrize(
    "changes",
    [
        {"byte_delta": -CFG.large_removal_bytes + 1},
        {"relative_change": -CFG.blanking_fraction + 0.01},
        {"user_edits_recent": CFG.user_burst_edits - 1},
        {"page_edits_short": CFG.hot_page_edits - 1},
    ],
)
def test_rules_do_not_fire_just_below_cutoff(changes: dict[str, object]) -> None:
    assert SCORER.score(replace(BENIGN, **changes)).score == 0.0  # type: ignore[arg-type]


def test_typical_vandalism_is_flagged() -> None:
    # Anonymous, no summary, removes most of the page.
    f = replace(
        BENIGN,
        user_is_anon=True,
        comment_empty=True,
        comment_length=0,
        byte_delta=-4000,
        abs_delta=4000,
        relative_change=-0.95,
    )
    result = SCORER.score(f)
    assert result.score == pytest.approx(0.95)  # 0.30 + 0.15 + 0.20 + 0.30
    assert result.flagged
    # Largest contributions first.
    weights = [abs(c.contribution) for c in result.contributions]
    assert weights == sorted(weights, reverse=True)
    blanking = next(c for c in result.contributions if c.feature == "relative_change")
    assert blanking.value == pytest.approx(-0.95)


def test_anon_without_summary_alone_is_not_flagged() -> None:
    f = replace(BENIGN, user_is_anon=True, comment_empty=True, comment_length=0)
    result = SCORER.score(f)
    assert result.score == pytest.approx(CFG.anon_weight + CFG.empty_comment_weight)
    assert not result.flagged


def test_threshold_is_inclusive() -> None:
    scorer = RuleScorer(RuleScoreSettings(flag_threshold=CFG.anon_weight), ScoringSettings())
    assert scorer.score(replace(BENIGN, user_is_anon=True)).flagged


def test_bot_offsets_other_rules_and_score_is_clipped_at_zero() -> None:
    f = replace(BENIGN, user_is_bot=True, comment_empty=True, byte_delta=-600)
    result = SCORER.score(f)
    assert result.score == 0.0
    assert result.contributions[0].feature == "user_is_bot"
    assert result.contributions[0].contribution < 0


def test_contributions_capped_at_top_k() -> None:
    scorer = RuleScorer(CFG, ScoringSettings(shap_top_k=2))
    f = replace(
        BENIGN,
        user_is_anon=True,
        user_previously_reverted=True,
        comment_empty=True,
        byte_delta=-900,
    )
    result = scorer.score(f)
    assert [c.feature for c in result.contributions] == ["user_previously_reverted", "user_is_anon"]
    assert result.score == pytest.approx(0.35 + 0.30 + 0.15 + 0.20)  # all rules still count


def test_weights_come_from_config() -> None:
    scorer = RuleScorer(RuleScoreSettings(anon_weight=0.9), ScoringSettings())
    result = scorer.score(replace(BENIGN, user_is_anon=True))
    assert result.score == pytest.approx(0.9)
    assert result.flagged


def test_score_is_clipped_at_one() -> None:
    f = replace(
        BENIGN,
        user_is_anon=True,
        user_previously_reverted=True,
        comment_empty=True,
        byte_delta=-4000,
        relative_change=-0.95,
    )
    result = SCORER.score(f)  # 0.30 + 0.35 + 0.15 + 0.20 + 0.30 = 1.30
    assert result.score == 1.0
    assert sum(c.contribution for c in result.contributions) == pytest.approx(1.30)
