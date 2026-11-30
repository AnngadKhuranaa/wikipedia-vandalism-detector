"""Shared message models exchanged between services over Redpanda."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

RevertMethod = Literal["rollback", "undo", "manual"]


class Edit(BaseModel):
    """One enwiki article edit, as produced to ``edits.raw`` (key = page_id).

    Mirrors the ``edits`` table (SPEC §7) plus a few cheap extras from the stream
    that Stage 1 features need. Built from ``mediawiki.page_change.v1``; see
    docs/STREAMS.md for the field mapping.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    event_id: str = Field(description="EventStreams meta.id (uuid); not the SSE resume id")

    rev_id: int = Field(gt=0)
    parent_rev_id: int | None = None
    page_id: int = Field(gt=0)
    page_title: str = Field(description="Human form, spaces not underscores")
    ts: AwareDatetime = Field(description="Revision timestamp (UTC)")

    user_name: str | None = Field(default=None, description="None if hidden by admins")
    user_id: int | None = None
    user_is_anon: bool = Field(description="Temporary account or IP editor")
    user_is_bot: bool
    user_edit_count: int | None = None
    user_registration_ts: datetime | None = None

    is_minor: bool
    comment: str = ""
    old_len: int | None = Field(default=None, ge=0)
    new_len: int = Field(ge=0)
    byte_delta: int

    is_revert: bool = False
    revert_method: RevertMethod | None = None
    # Endpoints of the reverted range (oldest, newest), deduplicated. When they
    # differ, revisions in between are NOT included; the labeler resolves those.
    reverted_rev_ids: list[int] | None = None


class FeatureContribution(BaseModel):
    """One entry of ``scores.top_features``: why an edit got its score.

    Same shape for every scorer: the rule score fills ``reason`` with the rule
    that fired; the ML model (SHAP) leaves it empty. ``contribution`` is signed:
    positive pushes towards vandalism.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature: str
    value: float
    contribution: float
    reason: str | None = None


class FlaggedEdit(BaseModel):
    """A flagged edit, as produced to ``edits.flagged`` (key = page_id).

    Delivery is at-least-once: a replayed batch publishes its flags again, so
    consumers must dedupe by ``(rev_id, model_version)``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    rev_id: int
    page_id: int
    page_title: str
    ts: AwareDatetime
    user_name: str | None
    user_is_anon: bool
    byte_delta: int
    comment: str
    model_version: str
    stage1_score: float
    stage2_score: float | None = None
    final_score: float
    top_features: list[FeatureContribution]


EditWarStatus = Literal["ACTIVE", "COOLED"]


class EditWarEvent(BaseModel):
    """A new or changed edit war, as produced to ``detections.edit_wars`` (key = page_id).

    Each message is a full snapshot of the ``edit_wars`` row, so consumers just
    upsert by ``id``. Delivery is at-least-once (a run whose commit failed after
    publishing is redone), which is harmless for snapshots.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    change: Literal["new", "updated", "cooled"]
    id: int
    page_id: int
    page_title: str
    users: list[str]
    revert_count: int
    started_at: AwareDatetime
    last_activity_at: AwareDatetime
    status: EditWarStatus


class SpikeEvent(BaseModel):
    """A new or grown spike, as produced to ``detections.spikes`` (key = page_id).

    Full snapshot of the ``spikes`` row; consumers upsert by ``id`` (or by
    ``(page_id, window_start)``). At-least-once, like ``EditWarEvent``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    change: Literal["new", "updated"]
    id: int
    page_id: int
    page_title: str
    window_start: AwareDatetime
    edit_count: int
    baseline_mean: float
    z_score: float
    detected_at: AwareDatetime
