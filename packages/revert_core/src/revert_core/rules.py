"""Rule-based score v0: transparent, hand-weighted, active until a model exists.

score = clip(sum of the weights of the rules that fire, 0, 1)

Every rule reads one Stage 1 feature, so the rule score and the future ML model
consume exactly the same inputs, and the explanation format (``top_features``)
is the same: the fired rules play the role SHAP values will play later. All
weights and cut-offs come from ``RuleScoreSettings``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from revert_core.config import RuleScoreSettings, ScoringSettings
from revert_core.features import Stage1Features
from revert_core.models import FeatureContribution


@dataclass(frozen=True)
class Rule:
    name: str
    feature: str  # the Stage1Features field the rule reads (shown as "value")
    weight: float
    fires: Callable[[Stage1Features], bool]
    reason: str


@dataclass(frozen=True)
class RuleScore:
    score: float
    flagged: bool
    contributions: list[FeatureContribution]  # fired rules, largest |weight| first


def build_rules(cfg: RuleScoreSettings, scoring: ScoringSettings) -> list[Rule]:
    short_min = scoring.page_edits_short_window_minutes
    user_h = scoring.user_edits_window_hours
    removal = cfg.large_removal_bytes
    burst = cfg.user_burst_edits
    hot = cfg.hot_page_edits
    blank = cfg.blanking_fraction
    return [
        Rule(
            "anon",
            "user_is_anon",
            cfg.anon_weight,
            lambda f: f.user_is_anon,
            "Temporary account or IP editor",
        ),
        Rule(
            "previously_reverted",
            "user_previously_reverted",
            cfg.previously_reverted_weight,
            lambda f: f.user_previously_reverted,
            "Another recent edit by this user was reverted",
        ),
        Rule(
            "empty_comment",
            "comment_empty",
            cfg.empty_comment_weight,
            lambda f: f.comment_empty,
            "No edit summary",
        ),
        Rule(
            "large_removal",
            "byte_delta",
            cfg.large_removal_weight,
            lambda f: f.byte_delta <= -removal,
            f"Removed {removal}+ bytes",
        ),
        Rule(
            "blanking",
            "relative_change",
            cfg.blanking_weight,
            lambda f: f.relative_change <= -blank,
            f"Removed {blank:.0%}+ of the page",
        ),
        Rule(
            "user_burst",
            "user_edits_recent",
            cfg.user_burst_weight,
            lambda f: f.user_edits_recent >= burst,
            f"{burst}+ edits by this user in the last {user_h} h",
        ),
        Rule(
            "hot_page",
            "page_edits_short",
            cfg.hot_page_weight,
            lambda f: f.page_edits_short >= hot,
            f"{hot}+ edits on this page in the last {short_min} min",
        ),
        Rule(
            "bot",
            "user_is_bot",
            cfg.bot_weight,
            lambda f: f.user_is_bot,
            "Approved bot account",
        ),
    ]


class RuleScorer:
    def __init__(self, cfg: RuleScoreSettings, scoring: ScoringSettings) -> None:
        self.cfg = cfg
        self.model_version = cfg.model_version
        self.top_k = scoring.shap_top_k
        self.rules = build_rules(cfg, scoring)

    def score(self, features: Stage1Features) -> RuleScore:
        fired = [r for r in self.rules if r.fires(features)]
        # Rounded so float noise (0.30 + 0.35 + 0.15 = 0.7999...) does not leak out.
        total = round(min(1.0, max(0.0, sum(r.weight for r in fired))), 6)
        fired.sort(key=lambda r: abs(r.weight), reverse=True)
        contributions = [
            FeatureContribution(
                feature=r.feature,
                value=float(getattr(features, r.feature)),
                contribution=r.weight,
                reason=r.reason,
            )
            for r in fired[: self.top_k]
        ]
        return RuleScore(
            score=total, flagged=total >= self.cfg.flag_threshold, contributions=contributions
        )
