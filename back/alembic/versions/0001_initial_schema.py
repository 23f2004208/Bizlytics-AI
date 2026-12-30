"""initial schema

Revision ID: 0001
Revises:
Create Date: 2026-10-05

Users, businesses, Google connections (+ OAuth states), data sources, imports and
raw rows. Enums are VARCHAR + one named CHECK constraint each (portable between
SQLite and PostgreSQL); JSON columns become JSONB on PostgreSQL.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _enum(*values: str, name: str, length: int) -> sa.Enum:
    # The CHECK constraint is declared explicitly on each table (named by convention),
    # so the type itself must not create a second, duplicate one.
    return sa.Enum(*values, name=name, native_enum=False, create_constraint=False, length=length)


def _json() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def _timestamps() -> list[sa.Column]:
    return [
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    ]


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("full_name", sa.String(length=120), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", _enum("USER", "ADMIN", name="user_role", length=16), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        *_timestamps(),
        sa.CheckConstraint("role IN ('USER', 'ADMIN')", name=op.f("ck_users_user_role")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_users")),
    )
    op.create_index(op.f("ix_users_email"), "users", ["email"], unique=True)

    op.create_table(
        "businesses",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("business_name", sa.String(length=160), nullable=False),
        sa.Column("business_type", sa.String(length=80), nullable=True),
        *_timestamps(),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("fk_businesses_user_id_users"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_businesses")),
        sa.UniqueConstraint("user_id", name=op.f("uq_businesses_user_id")),
    )

    op.create_table(
        "google_connections",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("google_email", sa.String(length=320), nullable=True),
        sa.Column("google_display_name", sa.String(length=255), nullable=True),
        sa.Column("encrypted_refresh_token", sa.Text(), nullable=False),
        sa.Column("encrypted_access_token", sa.Text(), nullable=True),
        sa.Column("access_token_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("granted_scopes", sa.Text(), nullable=False),
        sa.Column(
            "status",
            _enum("ACTIVE", "REAUTH_REQUIRED", name="google_connection_status", length=32),
            nullable=False,
        ),
        *_timestamps(),
        sa.CheckConstraint(
            "status IN ('ACTIVE', 'REAUTH_REQUIRED')",
            name=op.f("ck_google_connections_google_connection_status"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("fk_google_connections_user_id_users"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_google_connections")),
        sa.UniqueConstraint("user_id", name=op.f("uq_google_connections_user_id")),
    )

    op.create_table(
        "oauth_states",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("state_hash", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("code_verifier", sa.String(length=128), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("fk_oauth_states_user_id_users"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_oauth_states")),
        sa.UniqueConstraint("state_hash", name=op.f("uq_oauth_states_state_hash")),
    )
    op.create_index(op.f("ix_oauth_states_user_id"), "oauth_states", ["user_id"], unique=False)

    op.create_table(
        "data_sources",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("business_id", sa.Integer(), nullable=False),
        sa.Column("provider", _enum("GOOGLE_SHEETS", name="data_source_provider", length=32), nullable=False),
        sa.Column("spreadsheet_id", sa.String(length=128), nullable=False),
        sa.Column("spreadsheet_name", sa.String(length=255), nullable=False),
        sa.Column("sheet_id", sa.Integer(), nullable=False),
        sa.Column("sheet_name", sa.String(length=255), nullable=False),
        sa.Column(
            "connection_status",
            _enum("PENDING", "CONNECTED", "ERROR", "DISCONNECTED", name="connection_status", length=32),
            nullable=False,
        ),
        sa.Column("row_count", sa.Integer(), nullable=True),
        sa.Column("column_count", sa.Integer(), nullable=True),
        sa.Column("last_sync_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.String(length=500), nullable=True),
        *_timestamps(),
        sa.CheckConstraint(
            "connection_status IN ('PENDING', 'CONNECTED', 'ERROR', 'DISCONNECTED')",
            name=op.f("ck_data_sources_connection_status"),
        ),
        sa.CheckConstraint(
            "provider IN ('GOOGLE_SHEETS')", name=op.f("ck_data_sources_data_source_provider")
        ),
        sa.ForeignKeyConstraint(
            ["business_id"],
            ["businesses.id"],
            name=op.f("fk_data_sources_business_id_businesses"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_data_sources")),
        sa.UniqueConstraint(
            "business_id",
            "provider",
            "spreadsheet_id",
            "sheet_id",
            name=op.f("uq_data_sources_business_id_provider_spreadsheet_id_sheet_id"),
        ),
    )
    op.create_index(op.f("ix_data_sources_business_id"), "data_sources", ["business_id"], unique=False)

    op.create_table(
        "data_imports",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("data_source_id", sa.Integer(), nullable=False),
        sa.Column(
            "status", _enum("RUNNING", "SUCCEEDED", "FAILED", name="import_status", length=32), nullable=False
        ),
        sa.Column("row_count", sa.Integer(), nullable=True),
        sa.Column("column_count", sa.Integer(), nullable=True),
        sa.Column("header_row_number", sa.Integer(), nullable=True),
        sa.Column("skipped_empty_rows", sa.Integer(), nullable=True),
        sa.Column("columns", _json(), nullable=True),
        sa.Column("warnings", _json(), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.String(length=500), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('RUNNING', 'SUCCEEDED', 'FAILED')", name=op.f("ck_data_imports_import_status")
        ),
        sa.ForeignKeyConstraint(
            ["data_source_id"],
            ["data_sources.id"],
            name=op.f("fk_data_imports_data_source_id_data_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_data_imports")),
    )
    op.create_index(op.f("ix_data_imports_data_source_id"), "data_imports", ["data_source_id"], unique=False)

    op.create_table(
        "raw_data_rows",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("data_import_id", sa.Integer(), nullable=False),
        sa.Column("row_number", sa.Integer(), nullable=False),
        sa.Column("values", _json(), nullable=False),
        sa.ForeignKeyConstraint(
            ["data_import_id"],
            ["data_imports.id"],
            name=op.f("fk_raw_data_rows_data_import_id_data_imports"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_raw_data_rows")),
        sa.UniqueConstraint(
            "data_import_id", "row_number", name=op.f("uq_raw_data_rows_data_import_id_row_number")
        ),
    )
    op.create_index(op.f("ix_raw_data_rows_data_import_id"), "raw_data_rows", ["data_import_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_raw_data_rows_data_import_id"), table_name="raw_data_rows")
    op.drop_table("raw_data_rows")
    op.drop_index(op.f("ix_data_imports_data_source_id"), table_name="data_imports")
    op.drop_table("data_imports")
    op.drop_index(op.f("ix_data_sources_business_id"), table_name="data_sources")
    op.drop_table("data_sources")
    op.drop_index(op.f("ix_oauth_states_user_id"), table_name="oauth_states")
    op.drop_table("oauth_states")
    op.drop_table("google_connections")
    op.drop_table("businesses")
    op.drop_index(op.f("ix_users_email"), table_name="users")
    op.drop_table("users")
