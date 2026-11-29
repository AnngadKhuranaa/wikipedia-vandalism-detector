"""Score stored edits: rolling counts -> Stage 1 features -> score -> ``scores``.

Runs after the batch's edits are committed, so the rolling query sees the
batch itself (an edit's earlier same-batch neighbours count as prior activity).

Idempotency: ``ON CONFLICT (rev_id, model_version, ts) DO NOTHING``, then the
flags to publish are read back *from the table*. On a replay the stored score
wins and is what gets re-published, even if recomputing would now give a
slightly different answer (e.g. an earlier edit arrived late in between). What
is published therefore always matches what the API serves.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert

from revert_core.config import Settings
from revert_core.features import RollingCounts, extract_stage1
from revert_core.models import Edit, FeatureContribution, FlaggedEdit
from revert_core.rolling import RollingWindows, fetch_rolling_counts
from revert_core.rules import RuleScorer
from revert_core.tables import ScoreRow
from worker.store import dedupe


@dataclass(frozen=True)
class ScoreResult:
    scored: int = 0  # edits scored in this call
    inserted: int = 0  # new rows in scores (the rest were already scored)
    flagged: list[FlaggedEdit] = field(default_factory=list)  # stored flags, to publish


class EditScorer(Protocol):
    def score_edits(self, edits: Sequence[Edit]) -> ScoreResult: ...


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


class RuleScoreStore:
    """Scores with the rule score v0 (until an ML model is active)."""

    def __init__(self, engine: Engine, settings: Settings) -> None:
        self.engine = engine
        self.windows = RollingWindows.from_settings(settings.scoring)
        self.scorer = RuleScorer(settings.rules, settings.scoring)

    @property
    def model_version(self) -> str:
        return self.scorer.model_version

    def score_edits(self, edits: Sequence[Edit]) -> ScoreResult:
        unique = dedupe(edits)
        if not unique:
            return ScoreResult()
        version = self.model_version
        with self.engine.begin() as conn:
            counts = fetch_rolling_counts(conn, unique, self.windows)
            rows: list[dict[str, Any]] = []
            for edit in unique:
                features = extract_stage1(edit, counts.get(edit.rev_id, RollingCounts()))
                result = self.scorer.score(features)
                rows.append(
                    {
                        "rev_id": edit.rev_id,
                        "model_version": version,
                        "ts": edit.ts,
                        "stage1_score": result.score,
                        "stage2_score": None,
                        "final_score": result.score,
                        "flagged": result.flagged,
                        "top_features": [c.model_dump() for c in result.contributions],
                        "features": features.as_dict(),
                    }
                )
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
