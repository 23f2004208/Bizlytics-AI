"""remove Google OAuth: Google account connections and OAuth states

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-23

Connecting a Google account (OAuth) is no longer supported; sales data comes from
an uploaded file (``FILE_UPLOAD``) or a Google Sheet shared by link (``SHEET_LINK``).

* Drops ``google_connections`` (the encrypted Google tokens) and ``oauth_states``.
* Any data source that was read through a Google account (``GOOGLE_SHEETS``) is kept,
  with its imported data and analytics, as an uploaded-file source: it can no longer
  be re-read from Google, and a new version is added by uploading a file.
* ``data_sources.provider`` then allows only ``SHEET_LINK`` and ``FILE_UPLOAD``.

Downgrading recreates the two (empty) tables and allows ``GOOGLE_SHEETS`` again;
converted sources stay uploaded-file sources.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0006"
down_revision: str | Sequence[str] | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

WITH_GOOGLE = ("GOOGLE_SHEETS", "SHEET_LINK", "FILE_UPLOAD")
WITHOUT_GOOGLE = ("SHEET_LINK", "FILE_UPLOAD")


def _in(values: tuple[str, ...]) -> str:
    return f"provider IN ({', '.join(repr(value) for value in values)})"


def upgrade() -> None:
    op.execute("UPDATE data_sources SET provider = 'FILE_UPLOAD' WHERE provider = 'GOOGLE_SHEETS'")
    with op.batch_alter_table("data_sources") as batch_op:
        batch_op.drop_constraint(batch_op.f("ck_data_sources_data_source_provider"), type_="check")
        batch_op.create_check_constraint(batch_op.f("ck_data_sources_data_source_provider"), _in(WITHOUT_GOOGLE))

    op.drop_index(op.f("ix_oauth_states_user_id"), table_name="oauth_states")
    op.drop_table("oauth_states")
    op.drop_table("google_connections")


def downgrade() -> None:
    with op.batch_alter_table("data_sources") as batch_op:
        batch_op.drop_constraint(batch_op.f("ck_data_sources_data_source_provider"), type_="check")
        batch_op.create_check_constraint(batch_op.f("ck_data_sources_data_source_provider"), _in(WITH_GOOGLE))

    # As created by 0001_initial_schema.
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
            sa.Enum(
                "ACTIVE",
                "REAUTH_REQUIRED",
                name="google_connection_status",
                native_enum=False,
                create_constraint=False,
                length=32,
            ),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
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
