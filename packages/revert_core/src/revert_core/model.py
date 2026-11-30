"""Stage 1 LightGBM model as served: probabilities, flag decision, SHAP explanations.

Shared by the worker (live scoring) and ml/train.py (promotion gate: the
incumbent is re-scored on the new holdout through exactly this code), so a
model behaves the same in evaluation and in production.

- **Score.** ``p = sigmoid(logit_scale * raw + logit_offset)``. Training
  up-weights positives (class imbalance), which inflates the raw scores; the
  two Platt-scaling parameters, fitted on the validation slice, map them back
  to calibrated probabilities, so the threshold means "estimated P(vandalism)".
  The map is monotone: ranking (PR-AUC) is unchanged.
- **Explain.** LightGBM's ``pred_contrib`` is TreeSHAP (Lundberg et al.), the
  same algorithm as ``shap.TreeExplainer``, computed natively, so the worker
  does not depend on the ``shap`` package. Values are scaled by ``logit_scale``,
  so they are in calibrated log-odds and still add up: contributions + bias =
  the logit of ``p``. Positive pushes towards vandalism.

Needs the ``ml`` extra (``revert-core[ml]``: lightgbm, numpy).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from revert_core.features import FEATURE_NAMES, FEATURE_VERSION, Stage1Features
from revert_core.models import FeatureContribution

FloatArray = npt.NDArray[np.float64]


class IncompatibleModelError(ValueError):
    """The stored model cannot be served by this code (features changed, bad text)."""


@dataclass(frozen=True)
class ModelScore:
    """Per-edit verdict; same shape as ``revert_core.rules.RuleScore``."""

    score: float
    flagged: bool
    contributions: list[FeatureContribution]  # top-k by |SHAP|, largest first


def feature_matrix(features: Sequence[Stage1Features]) -> FloatArray:
    """Rows in ``FEATURE_NAMES`` order: the column order the model was trained on."""
    if not features:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.asarray([f.as_vector() for f in features], dtype=np.float64)


def sigmoid(x: FloatArray) -> FloatArray:
    """Logistic function; the tanh form cannot overflow for large |x|."""
    out: FloatArray = 0.5 * (1.0 + np.tanh(0.5 * x))
    return out


class Stage1Model:
    def __init__(
        self,
        version: str,
        booster: lgb.Booster,
        threshold: float,
        logit_scale: float = 1.0,
        logit_offset: float = 0.0,
        top_k: int = 5,
    ) -> None:
        if tuple(booster.feature_name()) != FEATURE_NAMES:
            raise IncompatibleModelError(
                f"model {version} was trained on features {booster.feature_name()}, "
                f"this code computes {list(FEATURE_NAMES)}"
            )
        self.version = version
        self.booster = booster
        self.threshold = threshold
        self.logit_scale = logit_scale
        self.logit_offset = logit_offset
        self.top_k = top_k

    @property
    def model_version(self) -> str:
        return self.version

    @classmethod
    def from_text(
        cls,
        version: str,
        model_text: str,
        threshold: float,
        logit_scale: float = 1.0,
        logit_offset: float = 0.0,
        feature_version: int = FEATURE_VERSION,
        top_k: int = 5,
    ) -> Stage1Model:
        if feature_version != FEATURE_VERSION:
            raise IncompatibleModelError(
                f"model {version} uses feature version {feature_version}, "
                f"this code computes version {FEATURE_VERSION}"
            )
        try:
            booster = lgb.Booster(model_str=model_text)
        except lgb.basic.LightGBMError as exc:
            raise IncompatibleModelError(f"model {version}: unreadable model text: {exc}") from exc
        return cls(version, booster, threshold, logit_scale, logit_offset, top_k)

    @classmethod
    def from_row(cls, row: Any, top_k: int = 5) -> Stage1Model:
        """From a ``model_versions`` row (ORM object or result row)."""
        if row.model_text is None or row.threshold is None or row.feature_version is None:
            raise IncompatibleModelError(f"model {row.version} has no Stage 1 artifact")
        return cls.from_text(
            row.version,
            row.model_text,
            row.threshold,
            1.0 if row.logit_scale is None else row.logit_scale,
            row.logit_offset or 0.0,
            row.feature_version,
            top_k,
        )

    # ---- arrays (training / evaluation) ---------------------------------------

    def booster_scores(self, x: FloatArray) -> FloatArray:
        """The trees' own (uncalibrated) log-odds."""
        raw: FloatArray = np.asarray(self.booster.predict(x, raw_score=True), dtype=np.float64)
        return raw

    def raw_scores(self, x: FloatArray) -> FloatArray:
        """Calibrated log-odds."""
        return self.logit_scale * self.booster_scores(x) + self.logit_offset

    def predict_proba(self, x: FloatArray) -> FloatArray:
        return sigmoid(self.raw_scores(x))

    def shap_values(self, x: FloatArray) -> FloatArray:
        """(n, n_features) TreeSHAP values in calibrated log-odds (bias column dropped)."""
        contrib = np.asarray(self.booster.predict(x, pred_contrib=True), dtype=np.float64)
        out: FloatArray = self.logit_scale * contrib[:, :-1]
        return out

    # ---- edits (live scoring) ---------------------------------------------------

    def score_batch(self, features: Sequence[Stage1Features]) -> list[ModelScore]:
        if not features:
            return []
        x = feature_matrix(features)
        probs = self.predict_proba(x)
        shap = self.shap_values(x)
        out: list[ModelScore] = []
        for row, p, phi in zip(x, probs, shap, strict=True):
            # Stable sort: ties keep FEATURE_NAMES order, so output is deterministic.
            top = np.argsort(-np.abs(phi), kind="stable")[: self.top_k]
            contributions = [
                FeatureContribution(
                    feature=FEATURE_NAMES[j],
                    value=float(row[j]),
                    contribution=round(float(phi[j]), 6),
                )
                for j in top
                if phi[j] != 0.0  # a feature the trees never split on explains nothing
            ]
            score = round(float(p), 6)
            out.append(ModelScore(score, score >= self.threshold, contributions))
        return out
