"""model_versions: serving parameters and the model itself (ml/train.py, worker).

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-30

The worker loads the active model straight from this table (``model_text``,
LightGBM text format), so it needs no filesystem shared with training, and a
promotion (flip ``is_active``) is one transaction: the worker can never see an
active version whose model is missing. Columns are nullable so a future model
kind (Stage 2) can store its parameters differently.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = (
    ("threshold", "DOUBLE PRECISION"),
    ("logit_scale", "DOUBLE PRECISION"),
    ("logit_offset", "DOUBLE PRECISION"),
    ("feature_version", "INTEGER"),
    ("feature_names", "TEXT[]"),
    ("model_text", "TEXT"),
    ("mlflow_run_id", "TEXT"),
    ("promotion", "JSONB"),
)


def upgrade() -> None:
    for name, sql_type in COLUMNS:
        op.execute(f"ALTER TABLE model_versions ADD COLUMN {name} {sql_type}")


def downgrade() -> None:
    for name, _ in reversed(COLUMNS):
        op.execute(f"ALTER TABLE model_versions DROP COLUMN {name}")
