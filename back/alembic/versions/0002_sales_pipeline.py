"""phase 2: profiling, mapping, cleaning and canonical sales storage

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-06

Adds the canonical sales tables (sales_transactions, products, customers),
quarantined rows, dataset profiles and data-quality reports, plus processing
status on imports and locale / mapping overrides on data sources.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _json() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def _amount() -> sa.Numeric:
    return sa.Numeric(precision=18, scale=4, asdecimal=False)


def _owner(table: str) -> list:
    return [
        sa.Column("business_id", sa.Integer(), nullable=False),
        sa.Column("data_source_id", sa.Integer(), nullable=False),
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


def _import_fk(table: str) -> list:
    return [
        sa.Column("data_import_id", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["data_import_id"],
            ["data_imports.id"],
            name=op.f(f"fk_{table}_data_import_id_data_imports"),
            ondelete="CASCADE",
        ),
    ]


def upgrade() -> None:
    with op.batch_alter_table("data_sources") as batch_op:
        batch_op.add_column(sa.Column("spreadsheet_locale", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("mapping_overrides", _json(), nullable=True))

    with op.batch_alter_table("data_imports") as batch_op:
        batch_op.add_column(
            sa.Column(
                "processing_status",
                sa.Enum(
                    "COMPLETED",
                    "NEEDS_MAPPING",
                    "FAILED",
                    name="processing_status",
                    native_enum=False,
                    create_constraint=False,
                    length=32,
                ),
                nullable=True,
            )
        )
        batch_op.add_column(sa.Column("processing_error", sa.String(length=500), nullable=True))
        batch_op.add_column(sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.create_check_constraint(
            batch_op.f("ck_data_imports_processing_status"),
            "processing_status IN ('COMPLETED', 'NEEDS_MAPPING', 'FAILED')",
        )

    op.create_table(
        "products",
        sa.Column("id", sa.Integer(), nullable=False),
        *_owner("products"),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("normalized_name", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_products")),
        sa.UniqueConstraint(
            "data_source_id", "normalized_name", name=op.f("uq_products_data_source_id_normalized_name")
        ),
    )
    op.create_index(op.f("ix_products_business_id"), "products", ["business_id"], unique=False)

    op.create_table(
        "customers",
        sa.Column("id", sa.Integer(), nullable=False),
        *_owner("customers"),
        sa.Column("external_id", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_customers")),
        sa.UniqueConstraint("data_source_id", "external_id", name=op.f("uq_customers_data_source_id_external_id")),
    )
    op.create_index(op.f("ix_customers_business_id"), "customers", ["business_id"], unique=False)

    op.create_table(
        "sales_transactions",
        sa.Column("id", sa.Integer(), nullable=False),
        *_owner("sales_transactions"),
        *_import_fk("sales_transactions"),
        sa.Column("source_row_number", sa.Integer(), nullable=False),
        sa.Column("transaction_ref", sa.String(length=255), nullable=True),
        sa.Column("sale_date", sa.Date(), nullable=False),
        sa.Column("product_id", sa.Integer(), nullable=True),
        sa.Column("category", sa.String(length=255), nullable=True),
        sa.Column("quantity", _amount(), nullable=True),
        sa.Column("unit_price", _amount(), nullable=True),
        sa.Column("sales_amount", _amount(), nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=True),
        sa.Column("discount", _amount(), nullable=True),
        sa.Column("location", sa.String(length=255), nullable=True),
        sa.Column("sales_amount_derived", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(
            ["product_id"], ["products.id"], name=op.f("fk_sales_transactions_product_id_products"), ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.id"],
            name=op.f("fk_sales_transactions_customer_id_customers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_sales_transactions")),
    )
    op.create_index(
        op.f("ix_sales_transactions_data_import_id"), "sales_transactions", ["data_import_id"], unique=False
    )
    op.create_index(
        "ix_sales_transactions_owner_date", "sales_transactions", ["business_id", "data_source_id", "sale_date"]
    )
    op.create_index("ix_sales_transactions_product", "sales_transactions", ["data_source_id", "product_id"])
    op.create_index("ix_sales_transactions_customer", "sales_transactions", ["data_source_id", "customer_id"])

    op.create_table(
        "quarantined_rows",
        sa.Column("id", sa.Integer(), nullable=False),
        *_owner("quarantined_rows"),
        *_import_fk("quarantined_rows"),
        sa.Column("row_number", sa.Integer(), nullable=False),
        sa.Column("values", _json(), nullable=False),
        sa.Column("reasons", _json(), nullable=False),
        sa.Column("duplicate_of_row", sa.Integer(), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_quarantined_rows")),
    )
    op.create_index(op.f("ix_quarantined_rows_data_import_id"), "quarantined_rows", ["data_import_id"])
    op.create_index(op.f("ix_quarantined_rows_data_source_id"), "quarantined_rows", ["data_source_id"])

    op.create_table(
        "dataset_profiles",
        sa.Column("id", sa.Integer(), nullable=False),
        *_owner("dataset_profiles"),
        *_import_fk("dataset_profiles"),
        sa.Column("row_count", sa.Integer(), nullable=False),
        sa.Column("column_count", sa.Integer(), nullable=False),
        sa.Column("duplicate_row_count", sa.Integer(), nullable=False),
        sa.Column("missing_cell_count", sa.Integer(), nullable=False),
        sa.Column("columns", _json(), nullable=False),
        sa.Column("mapping", _json(), nullable=False),
        sa.Column("date_parsing", _json(), nullable=True),
        sa.Column("currency", sa.String(length=8), nullable=True),
        sa.Column("locale", sa.String(length=32), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_dataset_profiles")),
        sa.UniqueConstraint("data_import_id", name=op.f("uq_dataset_profiles_data_import_id")),
    )
    op.create_index(op.f("ix_dataset_profiles_data_source_id"), "dataset_profiles", ["data_source_id"])

    op.create_table(
        "data_quality_reports",
        sa.Column("id", sa.Integer(), nullable=False),
        *_owner("data_quality_reports"),
        *_import_fk("data_quality_reports"),
        sa.Column("rows_received", sa.Integer(), nullable=False),
        sa.Column("rows_processed", sa.Integer(), nullable=False),
        sa.Column("rows_accepted", sa.Integer(), nullable=False),
        sa.Column("rows_rejected", sa.Integer(), nullable=False),
        sa.Column("duplicate_rows", sa.Integer(), nullable=False),
        sa.Column("invalid_records", sa.Integer(), nullable=False),
        sa.Column("missing_values", sa.Integer(), nullable=False),
        sa.Column("missing_value_pct", sa.Float(), nullable=False),
        sa.Column("health_score", sa.Integer(), nullable=False),
        sa.Column("components", _json(), nullable=False),
        sa.Column("issues", _json(), nullable=False),
        sa.Column("field_stats", _json(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_data_quality_reports")),
        sa.UniqueConstraint("data_import_id", name=op.f("uq_data_quality_reports_data_import_id")),
    )
    op.create_index(op.f("ix_data_quality_reports_data_source_id"), "data_quality_reports", ["data_source_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_data_quality_reports_data_source_id"), table_name="data_quality_reports")
    op.drop_table("data_quality_reports")
    op.drop_index(op.f("ix_dataset_profiles_data_source_id"), table_name="dataset_profiles")
    op.drop_table("dataset_profiles")
    op.drop_index(op.f("ix_quarantined_rows_data_source_id"), table_name="quarantined_rows")
    op.drop_index(op.f("ix_quarantined_rows_data_import_id"), table_name="quarantined_rows")
    op.drop_table("quarantined_rows")
    op.drop_index("ix_sales_transactions_customer", table_name="sales_transactions")
    op.drop_index("ix_sales_transactions_product", table_name="sales_transactions")
    op.drop_index("ix_sales_transactions_owner_date", table_name="sales_transactions")
    op.drop_index(op.f("ix_sales_transactions_data_import_id"), table_name="sales_transactions")
    op.drop_table("sales_transactions")
    op.drop_index(op.f("ix_customers_business_id"), table_name="customers")
    op.drop_table("customers")
    op.drop_index(op.f("ix_products_business_id"), table_name="products")
    op.drop_table("products")

    with op.batch_alter_table("data_imports") as batch_op:
        batch_op.drop_constraint(batch_op.f("ck_data_imports_processing_status"), type_="check")
        batch_op.drop_column("processed_at")
        batch_op.drop_column("processing_error")
        batch_op.drop_column("processing_status")
    with op.batch_alter_table("data_sources") as batch_op:
        batch_op.drop_column("mapping_overrides")
        batch_op.drop_column("spreadsheet_locale")
