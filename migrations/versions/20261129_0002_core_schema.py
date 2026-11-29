"""Core schema (SPEC §7): tables, hypertables, indexes, continuous aggregates,
retention.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-29

Kept in sync with revert_core/tables.py (verify with `alembic check`).

Timescale notes:
- Hypertable unique keys must include the partition column, hence PK (rev_id, ts).
- Continuous aggregates are created WITH NO DATA so they can run inside
  Alembic's transaction; their refresh policies backfill them.
- materialized_only = false (real-time aggregation): queries union the
  materialised buckets with not-yet-materialised raw rows, so dashboards and the
  spike detector see the current bucket.
- Aggregates have no retention policy, so they outlive the raw 14-day window.
  Their refresh windows (start_offset) are well inside 14 days, so a refresh
  never runs over dropped chunks and wipes old buckets.
"""

from collections.abc import Sequence

from alembic import op

from revert_core.config import get_settings

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CHUNK_INTERVAL = "1 day"  # ~60k enwiki ns0 edits/day: small chunks, retention drops per day

TABLES = [
    """
    CREATE TABLE edits (
        rev_id               BIGINT      NOT NULL,
        ts                   TIMESTAMPTZ NOT NULL,
        page_id              BIGINT      NOT NULL,
        page_title           TEXT        NOT NULL,
        user_name            TEXT,
        user_is_anon         BOOLEAN     NOT NULL,
        user_is_bot          BOOLEAN     NOT NULL,
        is_minor             BOOLEAN     NOT NULL,
        comment              TEXT        NOT NULL,
        old_len              INTEGER,
        new_len              INTEGER     NOT NULL,
        byte_delta           INTEGER     NOT NULL,
        is_revert            BOOLEAN     NOT NULL,
        reverted_rev_ids     BIGINT[],
        parent_rev_id        BIGINT,
        user_id              BIGINT,
        user_edit_count      INTEGER,
        user_registration_ts TIMESTAMPTZ,
        revert_method        TEXT,
        ingested_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT edits_pkey PRIMARY KEY (rev_id, ts),
        CONSTRAINT edits_revert_method_check
            CHECK (revert_method IS NULL OR revert_method IN ('rollback', 'undo', 'manual'))
    )
    """,
    """
    CREATE TABLE scores (
        rev_id        BIGINT           NOT NULL,
        model_version TEXT             NOT NULL,
        ts            TIMESTAMPTZ      NOT NULL,
        stage1_score  DOUBLE PRECISION NOT NULL,
        stage2_score  DOUBLE PRECISION,
        final_score   DOUBLE PRECISION NOT NULL,
        flagged       BOOLEAN          NOT NULL,
        top_features  JSONB,
        scored_at     TIMESTAMPTZ      NOT NULL DEFAULT now(),
        CONSTRAINT scores_pkey PRIMARY KEY (rev_id, model_version, ts)
    )
    """,
    """
    CREATE TABLE labels (
        id          BIGSERIAL   PRIMARY KEY,
        rev_id      BIGINT      NOT NULL,
        source      TEXT        NOT NULL,
        label       TEXT        NOT NULL,
        reviewer_id INTEGER,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT labels_source_check CHECK (source IN ('AUTO_REVERT', 'REVIEWER')),
        CONSTRAINT labels_label_check CHECK (label IN ('VANDALISM', 'OK', 'UNSURE')),
        CONSTRAINT labels_reviewer_check
            CHECK ((source = 'REVIEWER') = (reviewer_id IS NOT NULL))
    )
    """,
    """
    CREATE TABLE edit_wars (
        id               BIGSERIAL   PRIMARY KEY,
        page_id          BIGINT      NOT NULL,
        page_title       TEXT        NOT NULL,
        users            TEXT[]      NOT NULL,
        revert_count     INTEGER     NOT NULL,
        started_at       TIMESTAMPTZ NOT NULL,
        last_activity_at TIMESTAMPTZ NOT NULL,
        status           TEXT        NOT NULL,
        CONSTRAINT edit_wars_status_check CHECK (status IN ('ACTIVE', 'COOLED'))
    )
    """,
    """
    CREATE TABLE spikes (
        id            BIGSERIAL        PRIMARY KEY,
        page_id       BIGINT           NOT NULL,
        page_title    TEXT             NOT NULL,
        window_start  TIMESTAMPTZ      NOT NULL,
        edit_count    INTEGER          NOT NULL,
        baseline_mean DOUBLE PRECISION NOT NULL,
        z_score       DOUBLE PRECISION NOT NULL,
        detected_at   TIMESTAMPTZ      NOT NULL DEFAULT now(),
        CONSTRAINT spikes_page_window_uniq UNIQUE (page_id, window_start)
    )
    """,
    """
    CREATE TABLE model_versions (
        version    TEXT        PRIMARY KEY,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        train_rows INTEGER     NOT NULL,
        metrics    JSONB       NOT NULL,
        is_active  BOOLEAN     NOT NULL DEFAULT false,
        benchmark  JSONB
    )
    """,
    """
    CREATE TABLE reviewers (
        id            SERIAL      PRIMARY KEY,
        email         TEXT        NOT NULL,
        password_hash TEXT        NOT NULL,
        created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT reviewers_email_key UNIQUE (email)
    )
    """,
]

HYPERTABLES = [
    # create_default_indexes => false: we declare the ts index ourselves so the
    # ORM models (and `alembic check`) know about every index.
    f"""
    SELECT create_hypertable('edits', by_range('ts', INTERVAL '{CHUNK_INTERVAL}'),
                             create_default_indexes => false)
    """,
    f"""
    SELECT create_hypertable('scores', by_range('ts', INTERVAL '{CHUNK_INTERVAL}'),
                             create_default_indexes => false)
    """,
]

INDEXES = [
    "CREATE INDEX edits_ts_idx ON edits (ts DESC)",
    "CREATE INDEX edits_page_ts_idx ON edits (page_id, ts DESC)",
    "CREATE INDEX edits_user_ts_idx ON edits (user_name, ts DESC)",
    "CREATE INDEX edits_reverts_ts_idx ON edits (page_id, ts DESC) WHERE is_revert",
    "CREATE INDEX scores_ts_idx ON scores (ts DESC)",
    "CREATE INDEX scores_flagged_ts_idx ON scores (ts DESC) WHERE flagged",
    "CREATE INDEX labels_rev_id_idx ON labels (rev_id)",
    "CREATE UNIQUE INDEX labels_auto_uniq ON labels (rev_id) WHERE source = 'AUTO_REVERT'",
    """CREATE UNIQUE INDEX labels_reviewer_uniq ON labels (rev_id, reviewer_id)
       WHERE source = 'REVIEWER'""",
    "CREATE INDEX edit_wars_status_activity_idx ON edit_wars (status, last_activity_at DESC)",
    """CREATE UNIQUE INDEX edit_wars_active_page_uniq ON edit_wars (page_id)
       WHERE status = 'ACTIVE'""",
    "CREATE INDEX spikes_detected_at_idx ON spikes (detected_at DESC)",
    """CREATE UNIQUE INDEX model_versions_one_active ON model_versions (is_active)
       WHERE is_active""",
]

# (name, definition, start_offset, end_offset, schedule_interval)
CONTINUOUS_AGGREGATES: list[tuple[str, str, str, str, str]] = [
    (
        # Analytics: edits per hour by editor class. Bot wins over anon (a few
        # bots edit logged out), so the three classes sum to edits_total.
        "edits_hourly",
        """
        SELECT time_bucket(INTERVAL '1 hour', ts) AS bucket,
               count(*) AS edits_total,
               count(*) FILTER (WHERE user_is_bot) AS edits_bot,
               count(*) FILTER (WHERE NOT user_is_bot AND user_is_anon) AS edits_anon,
               count(*) FILTER (WHERE NOT user_is_bot AND NOT user_is_anon)
                   AS edits_registered,
               count(*) FILTER (WHERE is_revert) AS reverts
        FROM edits
        GROUP BY bucket
        """,
        "3 days",
        "1 hour",
        "30 minutes",
    ),
    (
        # Analytics / model page: flag rate over time, per model version.
        "flags_hourly",
        """
        SELECT time_bucket(INTERVAL '1 hour', ts) AS bucket,
               model_version,
               count(*) AS scored,
               count(*) FILTER (WHERE flagged) AS flagged
        FROM scores
        GROUP BY bucket, model_version
        """,
        "3 days",
        "1 hour",
        "30 minutes",
    ),
    (
        # Spike detector (15-min count vs 7-day baseline) and "top edited pages".
        "page_edits_15m",
        """
        SELECT time_bucket(INTERVAL '15 minutes', ts) AS bucket,
               page_id,
               last(page_title, ts) AS page_title,
               count(*) AS edit_count
        FROM edits
        GROUP BY bucket, page_id
        """,
        "1 day",
        "15 minutes",
        "5 minutes",
    ),
]

CAGG_INDEXES = [
    "CREATE INDEX page_edits_15m_page_bucket_idx ON page_edits_15m (page_id, bucket DESC)",
]


def upgrade() -> None:
    retention_days = get_settings().retention.edits_days

    for stmt in TABLES + HYPERTABLES + INDEXES:
        op.execute(stmt)

    for name, query, start, end, every in CONTINUOUS_AGGREGATES:
        op.execute(
            f"""
            CREATE MATERIALIZED VIEW {name}
            WITH (timescaledb.continuous, timescaledb.materialized_only = false) AS
            {query}
            WITH NO DATA
            """
        )
        op.execute(
            f"""
            SELECT add_continuous_aggregate_policy('{name}',
                start_offset => INTERVAL '{start}',
                end_offset => INTERVAL '{end}',
                schedule_interval => INTERVAL '{every}')
            """
        )
    for stmt in CAGG_INDEXES:
        op.execute(stmt)

    # Raw edits and their scores expire together; aggregates and labels stay.
    for table in ("edits", "scores"):
        op.execute(
            f"SELECT add_retention_policy('{table}', drop_after => INTERVAL '{retention_days} days')"
        )


def downgrade() -> None:
    for name, *_ in reversed(CONTINUOUS_AGGREGATES):
        op.execute(f"DROP MATERIALIZED VIEW IF EXISTS {name}")  # also drops its policy
    for table in ("reviewers", "model_versions", "spikes", "edit_wars", "labels"):
        op.execute(f"DROP TABLE IF EXISTS {table}")
    for table in ("scores", "edits"):
        op.execute(f"DROP TABLE IF EXISTS {table}")  # also drops retention policy + chunks
