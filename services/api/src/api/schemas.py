"""Request and response bodies (also the OpenAPI schema the dashboard is typed from)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LabelValue = Literal["VANDALISM", "OK", "UNSURE"]
LabelSource = Literal["AUTO_REVERT", "REVIEWER"]


class Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---- auth ---------------------------------------------------------------------------


class LoginIn(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=1024)


class TokenOut(Out):
    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - OAuth2 token type, not a secret
    expires_at: datetime


class ReviewerOut(Out):
    id: int
    email: str


# ---- edits --------------------------------------------------------------------------


class ScoredEdit(Out):
    rev_id: int
    ts: datetime
    page_id: int
    page_title: str
    user_name: str | None
    user_is_anon: bool
    user_is_bot: bool
    is_minor: bool
    comment: str
    byte_delta: int
    is_revert: bool
    model_version: str
    stage1_score: float
    stage2_score: float | None
    final_score: float
    flagged: bool


class LiveOut(Out):
    edits: list[ScoredEdit]
    as_of: datetime


class FlagItem(ScoredEdit):
    review_label: LabelValue | None  # latest reviewer verdict, None = not reviewed


class FlagsOut(Out):
    flags: list[FlagItem]
    next_cursor: str | None  # pass as ?cursor= for the next page; None = last page


class ScoreOut(Out):
    model_version: str
    stage1_score: float
    stage2_score: float | None
    final_score: float
    flagged: bool
    top_features: list[dict[str, Any]] | None
    features: dict[str, Any] | None
    scored_at: datetime


class LabelOut(Out):
    id: int
    source: LabelSource
    label: LabelValue
    reviewer_id: int | None
    reviewer_email: str | None
    created_at: datetime


class EffectiveLabel(Out):
    """Reviewer beats auto label; UNSURE never overrides (same rule as training)."""

    label: LabelValue | None
    source: LabelSource | None


class EditDetail(Out):
    rev_id: int
    parent_rev_id: int | None
    ts: datetime
    page_id: int
    page_title: str
    user_name: str | None
    user_is_anon: bool
    user_is_bot: bool
    user_edit_count: int | None
    is_minor: bool
    comment: str
    old_len: int | None
    new_len: int
    byte_delta: int
    is_revert: bool
    revert_method: str | None
    reverted_rev_ids: list[int] | None
    wikipedia_diff_url: str
    score: ScoreOut | None  # latest
    scores: list[ScoreOut]  # every model version that scored it, newest first
    labels: list[LabelOut]
    effective_label: EffectiveLabel
    diff_html: str | None  # sanitised <table class="diff">
    diff_error: str | None


class ReviewIn(BaseModel):
    label: LabelValue


# ---- detectors ----------------------------------------------------------------------


class EditWarOut(Out):
    id: int
    page_id: int
    page_title: str
    users: list[str]
    revert_count: int
    started_at: datetime
    last_activity_at: datetime
    status: Literal["ACTIVE", "COOLED"]


class TimelineEdit(Out):
    rev_id: int
    ts: datetime
    user_name: str | None
    comment: str
    byte_delta: int
    is_revert: bool
    revert_method: str | None
    reverted_rev_ids: list[int] | None


class EditWarDetail(EditWarOut):
    timeline: list[TimelineEdit]


class SpikeOut(Out):
    id: int
    page_id: int
    page_title: str
    window_start: datetime
    edit_count: int
    baseline_mean: float
    z_score: float
    detected_at: datetime
    sparkline: list[int]


class TopPage(Out):
    page_id: int
    page_title: str
    edit_count: int
    sparkline: list[int]


class TrendingOut(Out):
    as_of: datetime
    sparkline_start: datetime  # first bucket of every sparkline (15-minute buckets)
    spikes: list[SpikeOut]
    top_pages: list[TopPage]


# ---- analytics / models --------------------------------------------------------------


class HourlyBucket(Out):
    bucket: datetime
    edits_total: int
    edits_bot: int
    edits_anon: int
    edits_registered: int
    reverts: int
    scored: int
    flagged: int
    flag_rate: float | None


class HourOfDay(Out):
    hour: int
    scored: int
    flagged: int
    flag_rate: float | None


class HourlyOut(Out):
    days: int
    buckets: list[HourlyBucket]
    by_hour_of_day: list[HourOfDay]


class ModelOut(Out):
    version: str
    created_at: datetime
    train_rows: int
    metrics: dict[str, Any]
    is_active: bool
    benchmark: dict[str, Any] | None
    threshold: float | None
    feature_version: int | None
    feature_names: list[str] | None
    mlflow_run_id: str | None
    promotion: dict[str, Any] | None


class ScheduleOut(Out):
    enabled: bool
    interval_days: float
    # When the next scheduled run is due (in the past = at the next check).
    next_run_at: datetime | None
    last_scheduled_at: datetime | None


class TrainingOut(Out):
    status: Literal["idle", "running", "succeeded", "failed"]
    started_at: datetime | None
    finished_at: datetime | None
    started_by: str | None
    exit_code: int | None
    output_tail: list[str]
    schedule: ScheduleOut | None = None
