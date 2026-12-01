"""Stage 2 + final combiner as served (SPEC §8). Shared by the worker and ml/train_stage2.py.

- **Stage 2** (``Stage2Model``): one logistic regression over the TF-IDF char
  n-grams of the added text plus the standardised hand-crafted diff features
  (``revert_core.text_features``). Stored as plain JSON (vocabulary, idf,
  weights), so serving needs neither scikit-learn nor pickle.
- **Combiner**: ``final_logit = a1 * stage1_logit + a2 * stage2_logit + b``,
  fitted on the validation slice, where both inputs are out-of-sample.
  Stage 1's logit is its calibrated log-odds, so the combiner output is a
  calibrated probability too, and one threshold applies to every edit.
- **Two-stage scoring** (``TwoStageModel``): edits with Stage 1 probability
  >= ``trigger`` and an available diff get the combined score; all others keep
  their Stage 1 probability (below the trigger, or the diff could not be had).
- **Explanations** stay additive in log-odds: Stage 1 SHAP values scaled by
  ``a1``, Stage 2 terms (``weight * standardised value``) scaled by ``a2``. The
  n-gram terms are summed into one ``added_text_ngrams`` entry whose ``reason``
  names the n-grams that pushed hardest.

Needs the ``ml`` extra (numpy, lightgbm via ``revert_core.model``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from revert_core.features import FEATURE_NAMES, Stage1Features
from revert_core.model import (
    FloatArray,
    IncompatibleModelError,
    Stage1Model,
    feature_matrix,
    sigmoid,
)
from revert_core.models import FeatureContribution
from revert_core.text_features import (
    STAGE2_FEATURE_NAMES,
    TEXT_FEATURE_VERSION,
    Stage2Features,
    char_ngrams,
    extract_stage2,
    tfidf_terms,
)
from revert_core.textdiff import TextDiff

BoolArray = np.ndarray[Any, np.dtype[np.bool_]]
Floats = Sequence[float] | FloatArray

STAGE2_KIND = "stage2-linear"
NGRAM_FEATURE = "added_text_ngrams"
# Count-like features enter the linear model as log1p (heavy tails).
_LOG_FEATURES = frozenset(
    {
        "added_chars", "removed_chars", "added_words", "profanity_hits", "repeat_runs",
        "max_repeat", "external_links_added", "refs_removed",
    }
)  # fmt: skip


def hand_inputs(f: Stage2Features) -> list[float]:
    """Model inputs before standardisation (log1p on counts)."""
    return [
        math.log1p(max(v, 0.0)) if name in _LOG_FEATURES else v
        for name, v in zip(STAGE2_FEATURE_NAMES, f.as_vector(), strict=True)
    ]


@dataclass(frozen=True)
class TextParams:
    """How text becomes features; stored with the model so serving matches training."""

    ngram_min: int
    ngram_max: int
    tfidf_max_chars: int
    max_text_chars: int
    blanking_fraction: float
    repeat_run_min: int


@dataclass(frozen=True)
class Stage2Terms:
    """One edit's Stage 2 logit, split into additive parts."""

    features: Stage2Features
    hand: FloatArray  # weight * standardised value, per hand feature
    ngrams: list[tuple[str, float]]  # (n-gram, weight * tfidf), nonzero only
    intercept: float

    @property
    def ngram_total(self) -> float:
        return float(sum(c for _, c in self.ngrams))

    @property
    def logit(self) -> float:
        return self.intercept + float(self.hand.sum()) + self.ngram_total


class Stage2Model:
    def __init__(
        self,
        params: TextParams,
        ngrams: Sequence[str],
        idf: Floats,
        ngram_weights: Floats,
        hand_mean: Floats,
        hand_scale: Floats,
        hand_weights: Floats,
        intercept: float,
    ) -> None:
        if not len(ngrams) == len(idf) == len(ngram_weights):
            raise IncompatibleModelError("stage 2: vocabulary, idf and weights differ in length")
        n_hand = len(STAGE2_FEATURE_NAMES)
        if not len(hand_mean) == len(hand_scale) == len(hand_weights) == n_hand:
            raise IncompatibleModelError("stage 2: hand-crafted feature count changed")
        self.params = params
        self.ngrams = list(ngrams)
        self.vocab = {ng: j for j, ng in enumerate(self.ngrams)}
        self.idf = [float(v) for v in idf]
        self.ngram_weights = np.asarray(ngram_weights, dtype=np.float64)
        self.hand_mean = np.asarray(hand_mean, dtype=np.float64)
        self.hand_scale = np.asarray(hand_scale, dtype=np.float64)
        self.hand_weights = np.asarray(hand_weights, dtype=np.float64)
        self.intercept = float(intercept)

    # ---- features -------------------------------------------------------------------

    def features(self, diff: TextDiff) -> Stage2Features:
        p = self.params
        return extract_stage2(diff, p.max_text_chars, p.blanking_fraction, p.repeat_run_min)

    def tfidf(self, text: str) -> list[tuple[int, float]]:
        p = self.params
        counts = char_ngrams(text, p.ngram_min, p.ngram_max, p.tfidf_max_chars)
        return tfidf_terms(counts, self.vocab, self.idf)

    def standardise(self, raw: FloatArray) -> FloatArray:
        out: FloatArray = (raw - self.hand_mean) / self.hand_scale
        return out

    # ---- scoring --------------------------------------------------------------------

    def terms(self, diff: TextDiff) -> Stage2Terms:
        feats = self.features(diff)
        z = self.standardise(np.asarray(hand_inputs(feats), dtype=np.float64))
        ngrams = [
            (self.ngrams[j], float(self.ngram_weights[j] * v))
            for j, v in self.tfidf(diff.added)
            if self.ngram_weights[j] != 0.0
        ]
        return Stage2Terms(feats, self.hand_weights * z, ngrams, self.intercept)

    def logit(self, diff: TextDiff) -> float:
        return self.terms(diff).logit

    # ---- (de)serialisation ----------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.params.__dict__,
            "ngrams": self.ngrams,
            "idf": [_short(v) for v in self.idf],
            "ngram_weights": [_short(v) for v in self.ngram_weights],
            "hand_features": list(STAGE2_FEATURE_NAMES),
            "hand_mean": [float(v) for v in self.hand_mean],
            "hand_scale": [float(v) for v in self.hand_scale],
            "hand_weights": [float(v) for v in self.hand_weights],
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Stage2Model:
        if tuple(d["hand_features"]) != STAGE2_FEATURE_NAMES:
            raise IncompatibleModelError(
                f"stage 2 was trained on {d['hand_features']}, "
                f"this code computes {list(STAGE2_FEATURE_NAMES)}"
            )
        return cls(
            TextParams(**d["text"]),
            d["ngrams"],
            d["idf"],
            d["ngram_weights"],
            d["hand_mean"],
            d["hand_scale"],
            d["hand_weights"],
            d["intercept"],
        )


def _short(v: float) -> float:
    """7 significant digits: keeps the stored JSON small, far below model noise."""
    return float(f"{float(v):.7g}")


@dataclass(frozen=True)
class Combiner:
    """final_logit = stage1 * stage1_logit + stage2 * stage2_logit + intercept."""

    stage1: float
    stage2: float
    intercept: float

    def logit(self, l1: FloatArray, l2: FloatArray) -> FloatArray:
        out: FloatArray = self.stage1 * l1 + self.stage2 * l2 + self.intercept
        return out


@dataclass(frozen=True)
class TwoStageScore:
    score: float  # final probability
    flagged: bool
    contributions: list[FeatureContribution]
    stage1_score: float
    stage2_score: float | None  # None: Stage 2 did not run for this edit


class TwoStageModel:
    """Stage 1 everywhere; Stage 2 + combiner where Stage 1 >= trigger and a diff exists."""

    def __init__(
        self,
        version: str,
        stage1: Stage1Model,
        stage2: Stage2Model,
        combiner: Combiner,
        threshold: float,
        trigger: float,
        base_version: str = "",
        top_k: int = 5,
    ) -> None:
        self.version = version
        self.stage1 = stage1
        self.stage2 = stage2
        self.combiner = combiner
        self.threshold = threshold
        self.trigger = trigger
        self.base_version = base_version
        self.top_k = top_k

    @property
    def model_version(self) -> str:
        return self.version

    @property
    def stage2_trigger(self) -> float:
        return self.trigger

    # ---- arrays (training / evaluation) ---------------------------------------------

    def final_proba(
        self, x: FloatArray, l2: FloatArray, has_stage2: BoolArray
    ) -> tuple[FloatArray, FloatArray]:
        """(final probability, stage 1 probability) for rows with precomputed Stage 2 logits.

        ``has_stage2`` marks rows that got a Stage 2 logit (triggered + diff).
        """
        l1 = self.stage1.raw_scores(x)
        p1 = sigmoid(l1)
        final = np.where(
            has_stage2 & (p1 >= self.trigger), sigmoid(self.combiner.logit(l1, l2)), p1
        )
        return final, p1

    # ---- edits (live scoring) ---------------------------------------------------------

    def needs_stage2(self, stage1_proba: FloatArray) -> list[bool]:
        return [bool(p >= self.trigger) for p in stage1_proba]

    def stage1_proba(self, features: Sequence[Stage1Features]) -> FloatArray:
        return self.stage1.predict_proba(feature_matrix(features))

    def score_batch(self, features: Sequence[Stage1Features]) -> list[TwoStageScore]:
        """Stage 1 only (no diffs available)."""
        return self.score_with_diffs(features, [None] * len(features))

    def score_with_diffs(
        self, features: Sequence[Stage1Features], diffs: Sequence[TextDiff | None]
    ) -> list[TwoStageScore]:
        if not features:
            return []
        x = feature_matrix(features)
        l1 = self.stage1.raw_scores(x)
        shap1 = self.stage1.shap_values(x)
        out: list[TwoStageScore] = []
        for row, logit1, phi, diff in zip(x, l1, shap1, diffs, strict=True):
            p1 = float(sigmoid(np.asarray(logit1)))
            stage1_items = [
                (FEATURE_NAMES[j], float(row[j]), float(phi[j]), None) for j in range(len(row))
            ]
            if diff is None or p1 < self.trigger:
                out.append(self._verdict(p1, p1, None, stage1_items))
                continue
            terms = self.stage2.terms(diff)
            l2 = terms.logit
            final = float(sigmoid(self.combiner.logit(np.asarray(float(logit1)), np.asarray(l2))))
            a1, a2 = self.combiner.stage1, self.combiner.stage2
            items: list[tuple[str, float, float, str | None]] = [
                (n, v, a1 * c, r) for n, v, c, r in stage1_items
            ]
            items += [
                (name, value, a2 * float(c), None)
                for name, value, c in zip(
                    STAGE2_FEATURE_NAMES, terms.features.as_vector(), terms.hand, strict=True
                )
            ]
            if terms.ngrams:
                items.append(
                    (
                        NGRAM_FEATURE,
                        float(len(terms.ngrams)),
                        a2 * terms.ngram_total,
                        _ngram_reason(terms.ngrams, terms.ngram_total),
                    )
                )
            out.append(self._verdict(final, p1, float(sigmoid(np.asarray(l2))), items))
        return out

    def _verdict(
        self,
        final: float,
        p1: float,
        p2: float | None,
        items: Sequence[tuple[str, float, float, str | None]],
    ) -> TwoStageScore:
        # Stable sort: ties keep input order (Stage 1 features first).
        ranked = sorted((it for it in items if it[2] != 0.0), key=lambda it: -abs(it[2]))[
            : self.top_k
        ]
        contributions = [
            FeatureContribution(feature=n, value=v, contribution=round(c, 6), reason=r)
            for n, v, c, r in ranked
        ]
        score = round(final, 6)
        return TwoStageScore(
            score=score,
            flagged=score >= self.threshold,
            contributions=contributions,
            stage1_score=round(p1, 6),
            stage2_score=None if p2 is None else round(p2, 6),
        )

    # ---- (de)serialisation ----------------------------------------------------------

    def artifact(self) -> dict[str, Any]:
        """The ``model_versions.stage2_model`` JSON (Stage 1 lives in its own columns)."""
        return {
            "kind": STAGE2_KIND,
            "text_feature_version": TEXT_FEATURE_VERSION,
            "base_version": self.base_version,
            "trigger": self.trigger,
            "combiner": self.combiner.__dict__,
            **self.stage2.to_dict(),
        }

    @classmethod
    def from_artifact(
        cls, version: str, stage1: Stage1Model, threshold: float, text: str, top_k: int = 5
    ) -> TwoStageModel:
        try:
            d = json.loads(text)
        except json.JSONDecodeError as exc:
            raise IncompatibleModelError(f"model {version}: unreadable stage 2 JSON") from exc
        if d.get("kind") != STAGE2_KIND:
            raise IncompatibleModelError(f"model {version}: unknown stage 2 kind {d.get('kind')}")
        if d.get("text_feature_version") != TEXT_FEATURE_VERSION:
            raise IncompatibleModelError(
                f"model {version} uses text feature version {d.get('text_feature_version')}, "
                f"this code computes version {TEXT_FEATURE_VERSION}"
            )
        try:
            stage2 = Stage2Model.from_dict(d)
            combiner = Combiner(**d["combiner"])
            trigger = float(d["trigger"])
        except (KeyError, TypeError) as exc:
            raise IncompatibleModelError(f"model {version}: bad stage 2 artifact ({exc})") from exc
        return cls(
            version, stage1, stage2, combiner, threshold, trigger, d.get("base_version", ""), top_k
        )


def _ngram_reason(ngrams: Sequence[tuple[str, float]], total: float) -> str:
    """The n-grams pushing hardest in the direction of the total, e.g. 'n-grams "fuck", "lol "'."""
    sign = 1.0 if total >= 0 else -1.0
    top = sorted((ng for ng in ngrams if ng[1] * sign > 0), key=lambda t: -abs(t[1]))
    seen: list[str] = []
    for ng, _ in top:
        shown = ng.strip()
        if shown and shown not in seen and not any(shown in s for s in seen):
            seen.append(shown)
        if len(seen) == 3:
            break
    return "n-grams " + ", ".join(f'"{s}"' for s in seen) if seen else "added text"


def load_scorer(row: Any, top_k: int = 5) -> Stage1Model | TwoStageModel:
    """The served model for a ``model_versions`` row: two-stage if it has a Stage 2 artifact.

    The row's ``threshold`` is the flag threshold of what is served (the final
    score's for a two-stage row).
    """
    stage1 = Stage1Model.from_row(row, top_k=top_k)
    text = getattr(row, "stage2_model", None)
    if text is None:
        return stage1
    return TwoStageModel.from_artifact(row.version, stage1, row.threshold, text, top_k)
