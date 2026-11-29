"""training_examples + label_skips (labeler, SPEC §6.4 / §7).

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-29

- training_examples: labelled edits with the Stage 1 features they were scored
  with, copied by the labeler. A plain table (not a hypertable, no retention),
  so training data outlives the 14-day raw ``edits`` window. ``label`` is the
  auto label; reviewer labels in ``labels`` override it at training time.
- label_skips: revisions the API reports as missing (page deleted, revision
  suppressed). Recorded once so the labeler does not ask about them every run.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE training_examples (
            rev_id                 BIGINT      PRIMARY KEY,
            ts                     TIMESTAMPTZ NOT NULL,
            page_id                BIGINT      NOT NULL,
            page_title             TEXT        NOT NULL,
            user_name              TEXT,
            user_is_anon           BOOLEAN     NOT NULL,
            user_is_bot            BOOLEAN     NOT NULL,
            is_minor               BOOLEAN     NOT NULL,
            comment                TEXT        NOT NULL,
            old_len                INTEGER,
            new_len                INTEGER     NOT NULL,
            byte_delta             INTEGER     NOT NULL,
            parent_rev_id          BIGINT,
            is_revert              BOOLEAN     NOT NULL,
            revert_method          TEXT,
            reverted_rev_ids       BIGINT[],
            tags                   TEXT[]      NOT NULL,
            features               JSONB       NOT NULL,
            feature_version        INTEGER     NOT NULL,
            features_model_version TEXT        NOT NULL,
            label                  TEXT        NOT NULL,
            reverted_at            TIMESTAMPTZ,
            labeled_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT training_examples_label_check CHECK (label IN ('VANDALISM', 'OK'))
        )
        """
    )
    # Time-based train/holdout splits scan by ts.
    op.execute("CREATE INDEX training_examples_ts_idx ON training_examples (ts)")
    op.execute(
        """
        CREATE TABLE label_skips (
            rev_id     BIGINT      PRIMARY KEY,
            reason     TEXT        NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS label_skips")
    op.execute("DROP TABLE IF EXISTS training_examples")
