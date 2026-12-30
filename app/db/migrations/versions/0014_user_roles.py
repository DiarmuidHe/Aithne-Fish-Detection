"""A role for every account.

Existing accounts become ordinary users; ``python -m app.manage set-role`` promotes one.

Revision ID: 0014_user_roles
Revises: 0013_accounts
"""

import sqlalchemy as sa
from alembic import op

revision = "0014_user_roles"
down_revision = "0013_accounts"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("users", sa.Column("role", sa.String(16), nullable=False, server_default="user"))


def downgrade():
    with op.batch_alter_table("users") as batch:
        batch.drop_column("role")
