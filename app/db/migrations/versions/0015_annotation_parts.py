"""Annotated videos drawn in the background, in parts.

Every column may be empty, so a server still running the previous version is not affected.

Revision ID: 0015_annotation_parts
Revises: 0014_user_roles
"""

import sqlalchemy as sa
from alembic import op

from app.db.types import GUID

revision = "0015_annotation_parts"
down_revision = "0014_user_roles"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("videos", sa.Column("annotation_run_id", GUID(), nullable=True))
    op.add_column("videos", sa.Column("annotation_state", sa.String(16), nullable=True))
    op.add_column("videos", sa.Column("annotation_seen_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("videos", sa.Column("annotation_error", sa.Text(), nullable=True))


def downgrade():
    with op.batch_alter_table("videos") as batch:
        for name in ("annotation_error", "annotation_seen_at", "annotation_state",
                     "annotation_run_id"):
            batch.drop_column(name)
