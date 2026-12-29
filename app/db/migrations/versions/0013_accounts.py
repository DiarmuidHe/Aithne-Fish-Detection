"""Accounts, sessions, and an owner for every video and live session.

Whatever is already in the library goes to one account, named by
EXISTING_DATA_OWNER (default "owner"). It has no password, so nobody can sign in to
it until ``python -m app.manage set-password`` gives it one.

Revision ID: 0013_accounts
Revises: 0012_review_regions
"""

import os
import re
import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

from app.db.types import GUID

revision = "0013_accounts"
down_revision = "0012_review_regions"
branch_labels = None
depends_on = None

OWNED = ("videos", "live_monitor_sessions")


def upgrade():
    users = op.create_table(
        "users",
        sa.Column("id", GUID(), primary_key=True),
        sa.Column("username", sa.String(64), nullable=False, unique=True),
        sa.Column("password_hash", sa.String(255), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("password_changed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_table(
        "auth_sessions",
        sa.Column("id", GUID(), primary_key=True),
        sa.Column("user_id", GUID(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_auth_sessions_user_id", "auth_sessions", ["user_id"])
    op.create_index("ix_auth_sessions_expires_at", "auth_sessions", ["expires_at"])
    op.create_table(
        "login_attempts",
        sa.Column("id", GUID(), primary_key=True),
        sa.Column("account_key", sa.String(64), nullable=False),
        sa.Column("client_address", sa.String(64), nullable=False),
        sa.Column("attempted_at", sa.DateTime(timezone=True), nullable=False),
    )
    for column in ("account_key", "client_address", "attempted_at"):
        op.create_index(f"ix_login_attempts_{column}", "login_attempts", [column])

    for table in OWNED:
        with op.batch_alter_table(table) as batch:
            batch.add_column(sa.Column("owner_id", GUID(), nullable=True))

    connection = op.get_bind()
    tables = [sa.table(name, sa.column("owner_id", GUID())) for name in OWNED]
    if any(connection.scalar(sa.select(sa.func.count()).select_from(table)) for table in tables):
        username = (os.environ.get("EXISTING_DATA_OWNER") or "owner").strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,63}", username):
            raise ValueError("EXISTING_DATA_OWNER is not a valid username")
        owner_id = uuid.uuid4()
        connection.execute(users.insert().values(
            id=owner_id, username=username, password_hash=None, is_active=True,
            created_at=datetime.now(UTC)))
        for table in tables:
            connection.execute(table.update().values(owner_id=owner_id))

    for table in OWNED:
        with op.batch_alter_table(table) as batch:
            batch.alter_column("owner_id", existing_type=GUID(), nullable=False)
            batch.create_foreign_key(f"fk_{table}_owner", "users", ["owner_id"], ["id"],
                                     ondelete="RESTRICT")
            batch.create_index(f"ix_{table}_owner_id", ["owner_id"])


def downgrade():
    for table in reversed(OWNED):
        with op.batch_alter_table(table) as batch:
            batch.drop_index(f"ix_{table}_owner_id")
            batch.drop_constraint(f"fk_{table}_owner", type_="foreignkey")
            batch.drop_column("owner_id")
    op.drop_table("login_attempts")
    op.drop_table("auth_sessions")
    op.drop_table("users")
