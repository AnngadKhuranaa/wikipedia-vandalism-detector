"""scores.features: the Stage 1 feature vector each score was computed from.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-29

Stored at scoring time (a point-in-time snapshot) so the edit detail view and
the labeler (training_examples) use exactly what the scorer saw, instead of
recomputing rolling features later from data that may have changed or expired.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE scores ADD COLUMN features JSONB")


def downgrade() -> None:
    op.execute("ALTER TABLE scores DROP COLUMN features")
