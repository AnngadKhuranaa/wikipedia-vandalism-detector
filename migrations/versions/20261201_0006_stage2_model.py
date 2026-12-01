"""model_versions.stage2_model: Stage 2 + combiner artifact (ml/train_stage2.py, worker).

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-01

A two-stage model is an ordinary ``model_versions`` row: the Stage 1 columns
hold its Stage 1 model, ``threshold`` is the final score's flag threshold, and
``stage2_model`` holds the Stage 2 linear model, combiner and trigger as JSON
text (``revert_core.stage2``). NULL = Stage 1 only. Text, not JSONB: it is
large (vocabulary + weights), only ever loaded whole by the worker, never queried.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE model_versions ADD COLUMN stage2_model TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE model_versions DROP COLUMN stage2_model")
