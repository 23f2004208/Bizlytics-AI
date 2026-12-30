"""phase 3: stored machine-learning results

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-08

Adds ml_results: one row per (processed import, analysis, scope) holding the model
that ran, why it was chosen, its parameters, evaluation metrics and predictions.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ANALYSES = ("FORECAST", "ANOMALIES", "PRODUCTS", "MARKET_BASKET", "CUSTOMER_SEGMENTATION")
STATUSES = ("PENDING", "RUNNING", "COMPLETED", "UNAVAILABLE", "FAILED")


def _enum(*values: str, name: str) -> sa.Enum:
    # The CHECK constraint is declared explicitly below, so the type must not add a duplicate.
    return sa.Enum(*values, name=name, native_enum=False, create_constraint=False, length=32)


def _json() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


def upgrade() -> None:
    op.create_table(
        "ml_results",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("business_id", sa.Integer(), nullable=False),
        sa.Column("data_source_id", sa.Integer(), nullable=False),
        sa.Column("data_import_id", sa.Integer(), nullable=False),
        sa.Column("analysis", _enum(*ANALYSES, name="ml_analysis"), nullable=False),
        sa.Column("scope", sa.String(length=64), nullable=False),
        sa.Column("status", _enum(*STATUSES, name="ml_status"), nullable=False),
        sa.Column("request_params", _json(), nullable=False),
        sa.Column("model_key", sa.String(length=64), nullable=True),
        sa.Column("model_name", sa.String(length=160), nullable=True),
        sa.Column("model_type", sa.String(length=64), nullable=True),
        sa.Column("selection_reason", sa.String(length=600), nullable=True),
        sa.Column("parameters", _json(), nullable=True),
        sa.Column("metrics", _json(), nullable=True),
        sa.Column("result", _json(), nullable=True),
        sa.Column("message", sa.String(length=600), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.CheckConstraint(_in("analysis", ANALYSES), name=op.f("ck_ml_results_ml_analysis")),
        sa.CheckConstraint(_in("status", STATUSES), name=op.f("ck_ml_results_ml_status")),
        sa.ForeignKeyConstraint(
            ["business_id"], ["businesses.id"], name=op.f("fk_ml_results_business_id_businesses"), ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["data_source_id"],
            ["data_sources.id"],
            name=op.f("fk_ml_results_data_source_id_data_sources"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["data_import_id"],
            ["data_imports.id"],
            name=op.f("fk_ml_results_data_import_id_data_imports"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ml_results")),
        sa.UniqueConstraint(
            "data_import_id", "analysis", "scope", name=op.f("uq_ml_results_data_import_id_analysis_scope")
        ),
    )
    op.create_index(op.f("ix_ml_results_data_source_id"), "ml_results", ["data_source_id"], unique=False)
    op.create_index(op.f("ix_ml_results_data_import_id"), "ml_results", ["data_import_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_ml_results_data_import_id"), table_name="ml_results")
    op.drop_index(op.f("ix_ml_results_data_source_id"), table_name="ml_results")
    op.drop_table("ml_results")
