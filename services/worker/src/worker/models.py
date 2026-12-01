"""Active model lookup with hot reload; rule score v0 when no model is usable.

Before each batch, ``current()`` returns the scorer to use. At most every
``worker.model_poll_seconds`` it asks the database which ``model_versions`` row
is active (a tiny indexed query) and, only if the version changed, loads that
row's model. So a promotion by ml/train.py (or ml/train_stage2.py) reaches every
worker within one poll interval, without a restart and without a filesystem
shared with training. A row with a ``stage2_model`` is served as a two-stage
model (``revert_core.stage2.load_scorer``).

Failure handling:
- No active row -> rule score v0 (also how a model is rolled back: deactivate it).
- Active model cannot be loaded (bad text, features changed) -> keep scoring
  with what we had (previous model or rules), log + count the error, and do not
  retry that version on every poll.
- Database unreachable -> the error propagates; the consumer treats it like any
  outage (rewind, back off, retry the batch), and the next attempt polls again.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable

from sqlalchemy import Engine, select

from revert_core.config import Settings
from revert_core.logging import get_logger
from revert_core.model import IncompatibleModelError, Stage1Model
from revert_core.stage2 import TwoStageModel, load_scorer
from revert_core.tables import ModelVersionRow
from worker import metrics
from worker.scoring import BatchScorer, RuleBatchScorer

log = get_logger(__name__)

_ARTIFACT_COLUMNS = (
    ModelVersionRow.version,
    ModelVersionRow.model_text,
    ModelVersionRow.threshold,
    ModelVersionRow.logit_scale,
    ModelVersionRow.logit_offset,
    ModelVersionRow.feature_version,
    ModelVersionRow.stage2_model,
)


class ActiveModelSource:
    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        fallback: BatchScorer | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.engine = engine
        self.poll_seconds = settings.worker.model_poll_seconds
        self.top_k = settings.scoring.shap_top_k
        self.fallback = fallback or RuleBatchScorer.from_settings(settings)
        self._clock = clock
        self._model: Stage1Model | TwoStageModel | None = None
        self._failed: set[str] = set()  # versions that would not load
        self._checked_at: float | None = None
        self._serving: str | None = None
        self._set_serving(self.fallback.model_version)

    @property
    def model_version(self) -> str:
        return self.current_scorer.model_version

    @property
    def current_scorer(self) -> BatchScorer:
        return self._model if self._model is not None else self.fallback

    def current(self) -> BatchScorer:
        now = self._clock()
        if self._checked_at is None or now - self._checked_at >= self.poll_seconds:
            self.refresh()
            self._checked_at = now  # only after a successful check (outage -> retry)
        return self.current_scorer

    def refresh(self) -> None:
        """Look up the active version now and switch to it if it changed."""
        with self.engine.connect() as conn:
            active = conn.execute(
                select(ModelVersionRow.version).where(ModelVersionRow.is_active.is_(True))
            ).scalar_one_or_none()
            if active is None:
                if self._model is not None:
                    log.warning("no active model any more (%s); rule score v0", self._model.version)
                    self._model = None
                    self._set_serving(self.fallback.model_version)
                return
            if (self._model is not None and active == self._model.version) or (
                active in self._failed
            ):
                return
            row = conn.execute(
                select(*_ARTIFACT_COLUMNS).where(ModelVersionRow.version == active)
            ).one()
        try:
            model = load_scorer(row, top_k=self.top_k)
        except IncompatibleModelError as exc:
            self._failed.add(active)
            metrics.MODEL_LOAD_ERRORS.inc()
            log.error(
                "cannot load active model %s (%s); still scoring with %s",
                active,
                exc,
                self.current_scorer.model_version,
            )
            return
        previous = self.current_scorer.model_version
        self._model = model
        metrics.MODEL_RELOADS.inc()
        self._set_serving(model.version)
        log.info(
            "scoring with model %s (threshold %.4f%s; was %s)",
            model.version,
            model.threshold,
            f", Stage 2 from {model.trigger}" if isinstance(model, TwoStageModel) else "",
            previous,
        )

    def _set_serving(self, version: str) -> None:
        if self._serving is not None and self._serving != version:
            with contextlib.suppress(KeyError):
                metrics.MODEL_INFO.remove(self._serving)
        metrics.MODEL_INFO.labels(version).set(1)
        self._serving = version
