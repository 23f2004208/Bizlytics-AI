"""Canonical sales data produced by the Phase 2 pipeline.

Every row carries ``business_id`` (tenant) and ``data_source_id`` (dataset) so
ownership can be enforced directly in every query. Products and customers are only
created when the dataset actually has those attributes.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import Boolean, Date, ForeignKey, Index, Integer, Numeric, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, PortableJSON, UTCDateTime, utcnow

# Exact decimals on PostgreSQL; returned to Python as float (aggregates are rounded
# at the service boundary because SQLite sums floats).
Amount = Numeric(18, 4, asdecimal=False)


class Product(Base):
    __tablename__ = "products"
    __table_args__ = (UniqueConstraint("data_source_id", "normalized_name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id", ondelete="CASCADE"), index=True, nullable=False)
    data_source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    # Case/space-insensitive key used to merge spelling variants ("croissant " == "Croissant").
    normalized_name: Mapped[str] = mapped_column(String(255), nullable=False)
    # Most frequent category seen for this product, if the dataset has categories.
    category: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, nullable=False)


class Customer(Base):
    __tablename__ = "customers"
    __table_args__ = (UniqueConstraint("data_source_id", "external_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id", ondelete="CASCADE"), index=True, nullable=False)
    data_source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id", ondelete="CASCADE"), nullable=False)
    # The customer identifier exactly as it appears in the sheet (trimmed).
    external_id: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, nullable=False)


class SalesTransaction(Base):
    """One accepted sales line in canonical form."""

    __tablename__ = "sales_transactions"
    __table_args__ = (
        Index("ix_sales_transactions_owner_date", "business_id", "data_source_id", "sale_date"),
        Index("ix_sales_transactions_product", "data_source_id", "product_id"),
        Index("ix_sales_transactions_customer", "data_source_id", "customer_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id", ondelete="CASCADE"), nullable=False)
    data_source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id", ondelete="CASCADE"), nullable=False)
    data_import_id: Mapped[int] = mapped_column(
        ForeignKey("data_imports.id", ondelete="CASCADE"), index=True, nullable=False
    )
    # Traceability back to the exact sheet row.
    source_row_number: Mapped[int] = mapped_column(Integer, nullable=False)

    # Canonical fields — all optional except sale_date and sales_amount.
    transaction_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    sale_date: Mapped[date] = mapped_column(Date, nullable=False)
    product_id: Mapped[int | None] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"), nullable=True)
    category: Mapped[str | None] = mapped_column(String(255), nullable=True)
    quantity: Mapped[float | None] = mapped_column(Amount, nullable=True)
    unit_price: Mapped[float | None] = mapped_column(Amount, nullable=True)
    sales_amount: Mapped[float] = mapped_column(Amount, nullable=False)
    customer_id: Mapped[int | None] = mapped_column(ForeignKey("customers.id", ondelete="CASCADE"), nullable=True)
    discount: Mapped[float | None] = mapped_column(Amount, nullable=True)
    location: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # True when the sheet had no sales column and the amount is quantity x unit price.
    sales_amount_derived: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class QuarantinedRow(Base):
    """A sheet row that was not accepted, kept with the reasons — never silently dropped."""

    __tablename__ = "quarantined_rows"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id", ondelete="CASCADE"), nullable=False)
    data_source_id: Mapped[int] = mapped_column(
        ForeignKey("data_sources.id", ondelete="CASCADE"), index=True, nullable=False
    )
    data_import_id: Mapped[int] = mapped_column(
        ForeignKey("data_imports.id", ondelete="CASCADE"), index=True, nullable=False
    )
    row_number: Mapped[int] = mapped_column(Integer, nullable=False)
    values: Mapped[list[Any]] = mapped_column(PortableJSON, nullable=False)
    # [{"code": "INVALID_DATE", "field": "date", "message": "..."}]
    reasons: Mapped[list[dict[str, Any]]] = mapped_column(PortableJSON, nullable=False)
    # For exact duplicates: the sheet row this one repeats.
    duplicate_of_row: Mapped[int | None] = mapped_column(Integer, nullable=True)
