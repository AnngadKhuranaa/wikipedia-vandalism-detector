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
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert

from revert_core.config import Settings
from revert_core.features import RollingCounts, Stage1Features, extract_stage1
from revert_core.models import Edit, FeatureContribution, FlaggedEdit
from revert_core.rolling import RollingWindows, fetch_rolling_counts
from revert_core.rules import RuleScore, RuleScorer
from revert_core.tables import ScoreRow
from worker.store import dedupe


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
    """Turns feature vectors into verdicts; ``Stage1Model`` or ``RuleBatchScorer``."""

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


class ScoreStore:
    """Scores stored edits with whatever ``source.current()`` returns (model or rules)."""

    def __init__(self, engine: Engine, settings: Settings, source: ScorerSource) -> None:
        self.engine = engine
        self.windows = RollingWindows.from_settings(settings.scoring)
        self.source = source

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
            verdicts = scorer.score_batch(features)
            rows: list[dict[str, Any]] = [
                {
                    "rev_id": edit.rev_id,
                    "model_version": version,
                    "ts": edit.ts,
                    "stage1_score": verdict.score,
                    "stage2_score": None,
                    "final_score": verdict.score,
                    "flagged": verdict.flagged,
                    "top_features": [c.model_dump() for c in verdict.contributions],
                    "features": feats.as_dict(),
                }
                for edit, feats, verdict in zip(unique, features, verdicts, strict=True)
            ]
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


class RuleScoreStore(ScoreStore):
    """Always scores with the rule score v0."""

    def __init__(self, engine: Engine, settings: Settings) -> None:
        super().__init__(engine, settings, StaticSource(RuleBatchScorer.from_settings(settings)))
