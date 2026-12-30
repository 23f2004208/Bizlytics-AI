"""phase 4: synchronisation state and stored AI insights

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-08

Adds sync state to data_sources (status, attempt time, consecutive failures), the
sync_runs history, dataset fingerprints (which stored analytics still describe the
data after a re-sync) and ai_insight_sets (stored insights plus the evidence they
were written from).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SYNC_STATUSES = ("CONNECTED", "SYNCING", "SUCCESS", "FAILED")
SYNC_TRIGGERS = ("MANUAL", "SCHEDULED")
INSIGHT_STATUSES = ("PENDING", "RUNNING", "COMPLETED", "UNAVAILABLE", "FAILED")


def _enum(*values: str, name: str) -> sa.Enum:
    # The CHECK constraint is declared explicitly below, so the type must not add a duplicate.
    return sa.Enum(*values, name=name, native_enum=False, create_constraint=False, length=32)


def _json() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


def _owner_fks(table: str) -> list[sa.ForeignKeyConstraint]:
    return [
        sa.ForeignKeyConstraint(
            ["business_id"], ["businesses.id"], name=op.f(f"fk_{table}_business_id_businesses"), ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["data_source_id"],
            ["data_sources.id"],
            name=op.f(f"fk_{table}_data_source_id_data_sources"),
            ondelete="CASCADE",
        ),
    ]


def upgrade() -> None:
    with op.batch_alter_table("data_sources") as batch_op:
        # Existing sources are connected and have not been synchronised by the sync service yet.
        batch_op.add_column(
            sa.Column("sync_status", _enum(*SYNC_STATUSES, name="sync_status"), server_default="CONNECTED", nullable=False)
        )
        batch_op.add_column(sa.Column("last_sync_attempt_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("sync_failures", sa.Integer(), server_default="0", nullable=False))
        batch_op.create_check_constraint(batch_op.f("ck_data_sources_sync_status"), _in("sync_status", SYNC_STATUSES))

    with op.batch_alter_table("dataset_profiles") as batch_op:
        batch_op.add_column(sa.Column("fingerprints", _json(), nullable=True))

    op.create_table(
        "sync_runs",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("business_id", sa.Integer(), nullable=False),
        sa.Column("data_source_id", sa.Integer(), nullable=False),
        sa.Column("trigger", _enum(*SYNC_TRIGGERS, name="sync_trigger"), nullable=False),
        sa.Column("status", _enum(*SYNC_STATUSES, name="sync_run_status"), nullable=False),
        sa.Column("changed", sa.Boolean(), nullable=True),
        sa.Column("rows_total", sa.Integer(), nullable=True),
        sa.Column("new_rows", sa.Integer(), nullable=True),
        sa.Column("updated_rows", sa.Integer(), nullable=True),
        sa.Column("removed_rows", sa.Integer(), nullable=True),
        sa.Column("duplicate_rows", sa.Integer(), nullable=True),
        sa.Column("failed_rows", sa.Integer(), nullable=True),
        sa.Column("analytics", _json(), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.String(length=500), nullable=True),
        sa.Column("data_import_id", sa.Integer(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.CheckConstraint(_in("trigger", SYNC_TRIGGERS), name=op.f("ck_sync_runs_sync_trigger")),
        sa.CheckConstraint(_in("status", SYNC_STATUSES), name=op.f("ck_sync_runs_sync_run_status")),
        *_owner_fks("sync_runs"),
        sa.ForeignKeyConstraint(
            ["data_import_id"],
            ["data_imports.id"],
            name=op.f("fk_sync_runs_data_import_id_data_imports"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_sync_runs")),
    )
    op.create_index(op.f("ix_sync_runs_data_source_id"), "sync_runs", ["data_source_id"], unique=False)

    op.create_table(
        "ai_insight_sets",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("business_id", sa.Integer(), nullable=False),
        sa.Column("data_source_id", sa.Integer(), nullable=False),
        sa.Column("data_import_id", sa.Integer(), nullable=False),
        sa.Column("status", _enum(*INSIGHT_STATUSES, name="ai_insight_status"), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=True),
        sa.Column("model", sa.String(length=160), nullable=True),
        sa.Column("result", _json(), nullable=True),
        sa.Column("evidence", _json(), nullable=True),
        sa.Column("message", sa.String(length=600), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.CheckConstraint(_in("status", INSIGHT_STATUSES), name=op.f("ck_ai_insight_sets_ai_insight_status")),
        *_owner_fks("ai_insight_sets"),
        sa.ForeignKeyConstraint(
            ["data_import_id"],
            ["data_imports.id"],
            name=op.f("fk_ai_insight_sets_data_import_id_data_imports"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ai_insight_sets")),
        sa.UniqueConstraint("data_import_id", name=op.f("uq_ai_insight_sets_data_import_id")),
    )
    op.create_index(op.f("ix_ai_insight_sets_data_source_id"), "ai_insight_sets", ["data_source_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_ai_insight_sets_data_source_id"), table_name="ai_insight_sets")
    op.drop_table("ai_insight_sets")
    op.drop_index(op.f("ix_sync_runs_data_source_id"), table_name="sync_runs")
    op.drop_table("sync_runs")

    with op.batch_alter_table("dataset_profiles") as batch_op:
        batch_op.drop_column("fingerprints")
    with op.batch_alter_table("data_sources") as batch_op:
        batch_op.drop_constraint(batch_op.f("ck_data_sources_sync_status"), type_="check")
        batch_op.drop_column("sync_failures")
        batch_op.drop_column("last_sync_attempt_at")
        batch_op.drop_column("sync_status")
