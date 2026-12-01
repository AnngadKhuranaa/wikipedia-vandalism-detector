"""Score stored edits: rolling counts -> Stage 1 features -> score -> ``scores``.

The scorer is pluggable (``ScorerSource``): the active LightGBM model when one
is promoted (``worker.models.ActiveModelSource``, hot-reloaded), otherwise the
rule score v0. Both produce the same row shape, so nothing downstream changes.

Runs after the batch's edits are committed, so the rolling query sees the
batch itself (an edit's earlier same-batch neighbours count as prior activity).

Idempotency: ``ON CONFLICT (rev_id, model_version, ts) DO NOTHING``, then the
flags to publish are read back *from the table*. On a replay the stored score
wins and is what gets re-published, even if recomputing would now give a
slightly different answer (e.g. an earlier edit arrived late in between). What
is published therefore always matches what the API serves.

The key includes ``model_version``: a batch replayed after a promotion is
scored again under the new version (new rows, flags published under that
version), while the old version's rows stay as the record of what it said.

Two-stage models (``revert_core.stage2.TwoStageModel``): edits whose Stage 1
probability reaches the model's trigger get their diff (``DiffSource``, batched
revision fetches) and the combined score. The fetch happens *between* two short
transactions (features, then the insert), never inside one. Edits already scored
under this version are not fetched again (a replay keeps the stored row anyway).
If the API fails, those edits keep their Stage 1 score: Stage 2 improves
scores, it must never stall the pipeline.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from sqlalchemy import Connection, Engine, select
from sqlalchemy.dialects.postgresql import insert

from revert_core.config import Settings
from revert_core.features import RollingCounts, Stage1Features, extract_stage1
from revert_core.logging import get_logger
from revert_core.mediawiki import ApiError
from revert_core.models import Edit, FeatureContribution, FlaggedEdit
from revert_core.revisions import DiffSource
from revert_core.rolling import RollingWindows, fetch_rolling_counts
from revert_core.rules import RuleScore, RuleScorer
from revert_core.stage2 import TwoStageModel
from revert_core.tables import ScoreRow
from revert_core.textdiff import TextDiff
from worker import metrics
from worker.store import dedupe

log = get_logger(__name__)


@dataclass(frozen=True)
class ScoreResult:
    scored: int = 0  # edits scored in this call
    inserted: int = 0  # new rows in scores (the rest were already scored)
    flagged: list[FlaggedEdit] = field(default_factory=list)  # stored flags, to publish


class EditScorer(Protocol):
    def score_edits(self, edits: Sequence[Edit]) -> ScoreResult: ...


class Verdict(Protocol):
    """One edit's score: ``RuleScore`` and ``ModelScore`` both qualify."""

    @property
    def score(self) -> float: ...
    @property
    def flagged(self) -> bool: ...
    @property
    def contributions(self) -> Sequence[FeatureContribution]: ...


class BatchScorer(Protocol):
    """Turns feature vectors into verdicts: ``Stage1Model``, ``TwoStageModel`` (Stage 1
    only; ``ScoreStore`` adds the diffs) or ``RuleBatchScorer``."""

    @property
    def model_version(self) -> str: ...
    def score_batch(self, features: Sequence[Stage1Features]) -> Sequence[Verdict]: ...


class ScorerSource(Protocol):
    """Which scorer to use for the next batch (``worker.models.ActiveModelSource``)."""

    def current(self) -> BatchScorer: ...


class RuleBatchScorer:
    """The rule score v0 as a ``BatchScorer``: the fallback while no model is active."""

    def __init__(self, scorer: RuleScorer) -> None:
        self.scorer = scorer

    @classmethod
    def from_settings(cls, settings: Settings) -> RuleBatchScorer:
        return cls(RuleScorer(settings.rules, settings.scoring))

    @property
    def model_version(self) -> str:
        return self.scorer.model_version

    def score_batch(self, features: Sequence[Stage1Features]) -> list[RuleScore]:
        return [self.scorer.score(f) for f in features]


@dataclass(frozen=True)
class StaticSource:
    scorer: BatchScorer

    def current(self) -> BatchScorer:
        return self.scorer


def flagged_message(edit: Edit, row: Any) -> FlaggedEdit:
    return FlaggedEdit(
        rev_id=edit.rev_id,
        page_id=edit.page_id,
        page_title=edit.page_title,
        ts=edit.ts,
        user_name=edit.user_name,
        user_is_anon=edit.user_is_anon,
        byte_delta=edit.byte_delta,
        comment=edit.comment,
        model_version=row.model_version,
        stage1_score=row.stage1_score,
        stage2_score=row.stage2_score,
        final_score=row.final_score,
        top_features=[FeatureContribution.model_validate(c) for c in row.top_features or []],
    )


@dataclass(frozen=True)
class _Scored:
    verdict: Verdict
    stage1: float
    stage2: float | None


class ScoreStore:
    """Scores stored edits with whatever ``source.current()`` returns (model or rules)."""

    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        source: ScorerSource,
        diffs: DiffSource | None = None,
    ) -> None:
        self.engine = engine
        self.windows = RollingWindows.from_settings(settings.scoring)
        self.source = source
        self.diffs = diffs

    def score_edits(self, edits: Sequence[Edit]) -> ScoreResult:
        unique = dedupe(edits)
        if not unique:
            return ScoreResult()
        # One scorer for the whole batch, picked before the transaction: a hot
        # reload never splits a batch across two model versions.
        scorer = self.source.current()
        version = scorer.model_version
        with self.engine.begin() as conn:
            counts = fetch_rolling_counts(conn, unique, self.windows)
            features = [extract_stage1(e, counts.get(e.rev_id, RollingCounts())) for e in unique]
            done = (
                _already_scored(conn, unique, version)
                if isinstance(scorer, TwoStageModel)
                else set()
            )
        if isinstance(scorer, TwoStageModel):
            scored = self._two_stage(scorer, unique, features, done)
        else:
            scored = [_Scored(v, v.score, None) for v in scorer.score_batch(features)]
        rows: list[dict[str, Any]] = [
            {
                "rev_id": edit.rev_id,
                "model_version": version,
                "ts": edit.ts,
                "stage1_score": s.stage1,
                "stage2_score": s.stage2,
                "final_score": s.verdict.score,
                "flagged": s.verdict.flagged,
                "top_features": [c.model_dump() for c in s.verdict.contributions],
                "features": feats.as_dict(),
            }
            for edit, feats, s in zip(unique, features, scored, strict=True)
        ]
        with self.engine.begin() as conn:
            inserted = conn.execute(
                insert(ScoreRow)
                .values(rows)
                .on_conflict_do_nothing(index_elements=["rev_id", "model_version", "ts"])
                .returning(ScoreRow.rev_id)
            ).all()
            stored_flags = conn.execute(
                select(ScoreRow).where(
                    ScoreRow.rev_id.in_([e.rev_id for e in unique]),
                    ScoreRow.model_version == version,
                    # Bounds on the partition column let Timescale skip chunks.
                    ScoreRow.ts.between(min(e.ts for e in unique), max(e.ts for e in unique)),
                    ScoreRow.flagged.is_(True),
                )
            ).all()
            by_key = {(e.rev_id, e.ts): e for e in unique}
            flagged = [
                flagged_message(by_key[(row.rev_id, row.ts)], row)
                for row in stored_flags
                if (row.rev_id, row.ts) in by_key
            ]
        flagged.sort(key=lambda f: f.rev_id)
        return ScoreResult(scored=len(unique), inserted=len(inserted), flagged=flagged)

    def _two_stage(
        self,
        model: TwoStageModel,
        edits: Sequence[Edit],
        features: Sequence[Stage1Features],
        done: set[int],
    ) -> list[_Scored]:
        p1 = model.stage1_proba(features)
        need = [
            i for i, e in enumerate(edits) if p1[i] >= model.stage2_trigger and e.rev_id not in done
        ]
        diffs: list[TextDiff | None] = [None] * len(edits)
        if need:
            got = self._fetch([edits[i] for i in need])
            for i in need:
                diffs[i] = got.get(edits[i].rev_id)
            if got:
                ok = sum(d is not None for d in (diffs[i] for i in need))
                metrics.STAGE2_EDITS.labels("scored").inc(ok)
                metrics.STAGE2_EDITS.labels("unavailable").inc(len(need) - ok)
        verdicts = model.score_with_diffs(features, diffs)
        return [_Scored(v, v.stage1_score, v.stage2_score) for v in verdicts]

    def _fetch(self, edits: Sequence[Edit]) -> Mapping[int, TextDiff | None]:
        """Diffs of these edits; empty if Stage 2 cannot run (they keep Stage 1)."""
        if self.diffs is None:
            metrics.STAGE2_EDITS.labels("disabled").inc(len(edits))
            return {}
        before = asdict(self.diffs.stats)
        started = time.monotonic()
        try:
            return self.diffs.diffs([(e.rev_id, e.parent_rev_id) for e in edits])
        except ApiError as exc:
            metrics.STAGE2_EDITS.labels("error").inc(len(edits))
            log.warning(
                "stage 2 diffs unavailable for %d edits (%s); Stage 1 only", len(edits), exc
            )
            return {}
        finally:
            metrics.STAGE2_FETCH_SECONDS.observe(time.monotonic() - started)
            after = asdict(self.diffs.stats)
            metrics.STAGE2_API_REQUESTS.inc(after["requests"] - before["requests"])
            metrics.STAGE2_REVISIONS_FETCHED.inc(after["revisions"] - before["revisions"])
            metrics.STAGE2_CONTENT_CACHE_HITS.inc(
                after["content_cache_hits"] - before["content_cache_hits"]
            )


def _already_scored(conn: Connection, edits: Sequence[Edit], version: str) -> set[int]:
    rows = conn.execute(
        select(ScoreRow.rev_id).where(
            ScoreRow.rev_id.in_([e.rev_id for e in edits]),
            ScoreRow.model_version == version,
            ScoreRow.ts.between(min(e.ts for e in edits), max(e.ts for e in edits)),
        )
    ).scalars()
    return set(rows)


class RuleScoreStore(ScoreStore):
    """Always scores with the rule score v0."""

    def __init__(self, engine: Engine, settings: Settings) -> None:
        super().__init__(engine, settings, StaticSource(RuleBatchScorer.from_settings(settings)))
