"""ORM table definitions for TimescaleDB (SPEC §7).

The schema is created by Alembic migrations only (``migrations/versions``), which
also do the Timescale-specific parts SQLAlchemy cannot express: hypertables,
continuous aggregates and retention policies. These models must stay in sync
with the migrations; ``alembic check`` verifies that.

Notes:
- ``edits`` and ``scores`` are hypertables partitioned on ``ts`` (the revision
  timestamp). Timescale requires the partition column in every unique index, so
  their primary keys include ``ts``. ``ts`` is immutable per revision, so
  ``(rev_id, ts)`` is still a dedupe key for replays of the same event.
- No foreign keys point at hypertables: retention drops whole chunks of
  ``edits``, and labels / model metadata must outlive them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    Index,
    Integer,
    PrimaryKeyConstraint,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from revert_core.db import Base

TZ = DateTime(timezone=True)

LABEL_SOURCES = ("AUTO_REVERT", "REVIEWER")
LABEL_VALUES = ("VANDALISM", "OK", "UNSURE")
AUTO_LABEL_VALUES = ("VANDALISM", "OK")
EDIT_WAR_STATUSES = ("ACTIVE", "COOLED")
REVERT_METHODS = ("rollback", "undo", "manual")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class EditRow(Base):
    """One enwiki article revision. Hypertable on ``ts``; 14-day retention."""

    __tablename__ = "edits"

    rev_id: Mapped[int] = mapped_column(BigInteger)
    ts: Mapped[datetime] = mapped_column(TZ)
    page_id: Mapped[int] = mapped_column(BigInteger)
    page_title: Mapped[str] = mapped_column(Text)
    user_name: Mapped[str | None] = mapped_column(Text)  # None if hidden by admins
    user_is_anon: Mapped[bool] = mapped_column(Boolean)
    user_is_bot: Mapped[bool] = mapped_column(Boolean)
    is_minor: Mapped[bool] = mapped_column(Boolean)
    comment: Mapped[str] = mapped_column(Text)
    old_len: Mapped[int | None] = mapped_column(Integer)  # None for a page's first revision
    new_len: Mapped[int] = mapped_column(Integer)
    byte_delta: Mapped[int] = mapped_column(Integer)
    is_revert: Mapped[bool] = mapped_column(Boolean)
    reverted_rev_ids: Mapped[list[int] | None] = mapped_column(ARRAY(BigInteger))
    # Extras the stream gives for free and Stage 1 features need (SPEC §8);
    # the stream cannot be replayed later, so we keep them now.
    parent_rev_id: Mapped[int | None] = mapped_column(BigInteger)
    user_id: Mapped[int | None] = mapped_column(BigInteger)
    user_edit_count: Mapped[int | None] = mapped_column(Integer)
    user_registration_ts: Mapped[datetime | None] = mapped_column(TZ)
    revert_method: Mapped[str | None] = mapped_column(Text)
    ingested_at: Mapped[datetime] = mapped_column(TZ, server_default=text("now()"))

    __table_args__ = (
        PrimaryKeyConstraint("rev_id", "ts", name="edits_pkey"),
        CheckConstraint(
            f"revert_method IS NULL OR {_in('revert_method', REVERT_METHODS)}",
            name="edits_revert_method_check",
        ),
        Index("edits_ts_idx", text("ts DESC")),
        # Rolling page features + spike detector.
        Index("edits_page_ts_idx", "page_id", text("ts DESC")),
        # Rolling user features ("user edits last 1 h", "previously reverted").
        Index("edits_user_ts_idx", "user_name", text("ts DESC")),
        # Edit-war detector scans recent reverts only.
        Index("edits_reverts_ts_idx", "page_id", text("ts DESC"), postgresql_where="is_revert"),
    )


class ScoreRow(Base):
    """Model output per (edit, model version). Hypertable on the edit's ``ts``."""

    __tablename__ = "scores"

    rev_id: Mapped[int] = mapped_column(BigInteger)
    model_version: Mapped[str] = mapped_column(Text)
    # The edit's revision timestamp, not scoring time: keeps the key deterministic
    # (re-scoring is idempotent) and lets flags_hourly bucket by edit time.
    ts: Mapped[datetime] = mapped_column(TZ)
    stage1_score: Mapped[float] = mapped_column(Double)
    stage2_score: Mapped[float | None] = mapped_column(Double)
    final_score: Mapped[float] = mapped_column(Double)
    flagged: Mapped[bool] = mapped_column(Boolean)
    top_features: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    # Stage 1 feature vector at scoring time (revert_core.features.Stage1Features).
    features: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    scored_at: Mapped[datetime] = mapped_column(TZ, server_default=text("now()"))

    __table_args__ = (
        PrimaryKeyConstraint("rev_id", "model_version", "ts", name="scores_pkey"),
        Index("scores_ts_idx", text("ts DESC")),
        # GET /flags: newest flagged edits.
        Index("scores_flagged_ts_idx", text("ts DESC"), postgresql_where="flagged"),
    )


class LabelRow(Base):
    """Ground truth: one auto label per edit, one label per reviewer per edit."""

    __tablename__ = "labels"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    rev_id: Mapped[int] = mapped_column(BigInteger)
    source: Mapped[str] = mapped_column(Text)
    label: Mapped[str] = mapped_column(Text)
    reviewer_id: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=text("now()"))

    __table_args__ = (
        CheckConstraint(_in("source", LABEL_SOURCES), name="labels_source_check"),
        CheckConstraint(_in("label", LABEL_VALUES), name="labels_label_check"),
        CheckConstraint(
            "(source = 'REVIEWER') = (reviewer_id IS NOT NULL)",
            name="labels_reviewer_check",
        ),
        Index("labels_rev_id_idx", "rev_id"),
        # Idempotent labeler / review writes (ON CONFLICT targets).
        Index(
            "labels_auto_uniq",
            "rev_id",
            unique=True,
            postgresql_where="source = 'AUTO_REVERT'",
        ),
        Index(
            "labels_reviewer_uniq",
            "rev_id",
            "reviewer_id",
            unique=True,
            postgresql_where="source = 'REVIEWER'",
        ),
    )


class TrainingExampleRow(Base):
    """A labelled edit + the Stage 1 features it was scored with (labeler copies it).

    Plain table without retention: outlives ``edits``. ``label`` is the auto
    label; reviewer labels in ``labels`` take priority at training time.
    """

    __tablename__ = "training_examples"

    rev_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    ts: Mapped[datetime] = mapped_column(TZ)
    page_id: Mapped[int] = mapped_column(BigInteger)
    page_title: Mapped[str] = mapped_column(Text)
    user_name: Mapped[str | None] = mapped_column(Text)
    user_is_anon: Mapped[bool] = mapped_column(Boolean)
    user_is_bot: Mapped[bool] = mapped_column(Boolean)
    is_minor: Mapped[bool] = mapped_column(Boolean)
    comment: Mapped[str] = mapped_column(Text)
    old_len: Mapped[int | None] = mapped_column(Integer)
    new_len: Mapped[int] = mapped_column(Integer)
    byte_delta: Mapped[int] = mapped_column(Integer)
    parent_rev_id: Mapped[int | None] = mapped_column(BigInteger)
    is_revert: Mapped[bool] = mapped_column(Boolean)
    revert_method: Mapped[str | None] = mapped_column(Text)
    reverted_rev_ids: Mapped[list[int] | None] = mapped_column(ARRAY(BigInteger))
    tags: Mapped[list[str]] = mapped_column(ARRAY(Text))  # revision tags at labelling time
    features: Mapped[dict[str, Any]] = mapped_column(JSONB)  # scores.features snapshot
    feature_version: Mapped[int] = mapped_column(Integer)
    features_model_version: Mapped[str] = mapped_column(Text)  # score row they came from
    label: Mapped[str] = mapped_column(Text)
    reverted_at: Mapped[datetime | None] = mapped_column(TZ)  # covering revert in our data
    labeled_at: Mapped[datetime] = mapped_column(TZ, server_default=text("now()"))

    __table_args__ = (
        CheckConstraint(_in("label", AUTO_LABEL_VALUES), name="training_examples_label_check"),
        Index("training_examples_ts_idx", "ts"),
    )


class LabelSkipRow(Base):
    """Revisions the API reports as missing; the labeler does not ask again."""

    __tablename__ = "label_skips"

    rev_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    reason: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=text("now()"))


class EditWarRow(Base):
    __tablename__ = "edit_wars"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    page_id: Mapped[int] = mapped_column(BigInteger)
    page_title: Mapped[str] = mapped_column(Text)
    users: Mapped[list[str]] = mapped_column(ARRAY(Text))
    revert_count: Mapped[int] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(TZ)
    last_activity_at: Mapped[datetime] = mapped_column(TZ)
    status: Mapped[str] = mapped_column(Text)

    __table_args__ = (
        CheckConstraint(_in("status", EDIT_WAR_STATUSES), name="edit_wars_status_check"),
        Index("edit_wars_status_activity_idx", "status", text("last_activity_at DESC")),
        # At most one ACTIVE war per page; the detector upserts into it.
        Index(
            "edit_wars_active_page_uniq",
            "page_id",
            unique=True,
            postgresql_where="status = 'ACTIVE'",
        ),
    )


class SpikeRow(Base):
    __tablename__ = "spikes"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    page_id: Mapped[int] = mapped_column(BigInteger)
    page_title: Mapped[str] = mapped_column(Text)
    window_start: Mapped[datetime] = mapped_column(TZ)
    edit_count: Mapped[int] = mapped_column(Integer)
    baseline_mean: Mapped[float] = mapped_column(Double)
    z_score: Mapped[float] = mapped_column(Double)
    detected_at: Mapped[datetime] = mapped_column(TZ, server_default=text("now()"))

    __table_args__ = (
        # One spike per page per window, so re-running the detector is idempotent.
        UniqueConstraint("page_id", "window_start", name="spikes_page_window_uniq"),
        Index("spikes_detected_at_idx", text("detected_at DESC")),
    )


class ModelVersionRow(Base):
    """A trained model (ml/train.py). The worker scores with the ``is_active`` one.

    The model itself (LightGBM text format) lives in ``model_text``, so the
    worker needs no filesystem shared with training, and promoting a model is
    one transaction: the worker can never see an active version it cannot load.
    MLflow keeps the same model plus the full run (``mlflow_run_id``).
    """

    __tablename__ = "model_versions"

    version: Mapped[str] = mapped_column(Text, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=text("now()"))
    train_rows: Mapped[int] = mapped_column(Integer)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    benchmark: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # Serving parameters (revert_core.model.Stage1Model).
    threshold: Mapped[float | None] = mapped_column(Double)  # flag if probability >= this
    # Platt scaling: P(vandalism) = sigmoid(logit_scale * raw + logit_offset).
    logit_scale: Mapped[float | None] = mapped_column(Double)
    logit_offset: Mapped[float | None] = mapped_column(Double)
    feature_version: Mapped[int | None] = mapped_column(Integer)
    feature_names: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    model_text: Mapped[str | None] = mapped_column(Text)  # large: never select it in lists
    mlflow_run_id: Mapped[str | None] = mapped_column(Text)
    # Stage 2 + combiner (revert_core.stage2, JSON text); NULL = Stage 1 only.
    # For a two-stage row, ``threshold`` applies to the final score. Large.
    stage2_model: Mapped[str | None] = mapped_column(Text)
    # Promotion gate decision: promoted, reason, incumbent and both PR-AUCs.
    promotion: Mapped[dict[str, Any] | None] = mapped_column(JSONB)

    __table_args__ = (
        # Exactly zero or one active model.
        Index("model_versions_one_active", "is_active", unique=True, postgresql_where="is_active"),
    )


class ReviewerRow(Base):
    __tablename__ = "reviewers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(Text, unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=text("now()"))
