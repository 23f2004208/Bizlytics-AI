"""simple data sources: file upload and public Google Sheet link

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-20

Two ways to bring sales data in without connecting a Google account:
``FILE_UPLOAD`` (a CSV or Excel file) and ``SHEET_LINK`` (a Google Sheet shared
"Anyone with the link", read as CSV). Adds ``data_sources.source_url`` for the link.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0005"
down_revision: str | Sequence[str] | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD = ("GOOGLE_SHEETS",)
NEW = ("GOOGLE_SHEETS", "SHEET_LINK", "FILE_UPLOAD")


def _in(values: tuple[str, ...]) -> str:
    return f"provider IN ({', '.join(repr(value) for value in values)})"


def upgrade() -> None:
    with op.batch_alter_table("data_sources") as batch_op:
        batch_op.add_column(sa.Column("source_url", sa.String(length=1000), nullable=True))
        batch_op.drop_constraint(batch_op.f("ck_data_sources_data_source_provider"), type_="check")
        batch_op.create_check_constraint(batch_op.f("ck_data_sources_data_source_provider"), _in(NEW))


def downgrade() -> None:
    op.execute("DELETE FROM data_sources WHERE provider <> 'GOOGLE_SHEETS'")
    with op.batch_alter_table("data_sources") as batch_op:
        batch_op.drop_constraint(batch_op.f("ck_data_sources_data_source_provider"), type_="check")
        batch_op.create_check_constraint(batch_op.f("ck_data_sources_data_source_provider"), _in(OLD))
        batch_op.drop_column("source_url")
