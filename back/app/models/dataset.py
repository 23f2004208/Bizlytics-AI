"""Dataset metadata produced by the Phase 2 pipeline: profile + mapping, and quality."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, PortableJSON, UTCDateTime, utcnow


class DatasetProfile(Base):
    """Per-import profile of every column plus the resolved schema mapping."""

    __tablename__ = "dataset_profiles"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id", ondelete="CASCADE"), nullable=False)
    data_source_id: Mapped[int] = mapped_column(
        ForeignKey("data_sources.id", ondelete="CASCADE"), index=True, nullable=False
    )
    data_import_id: Mapped[int] = mapped_column(
        ForeignKey("data_imports.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    column_count: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicate_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    missing_cell_count: Mapped[int] = mapped_column(Integer, nullable=False)
    # Column profiles: stats, inferred kind, role candidates with scores.
    columns: Mapped[list[dict[str, Any]]] = mapped_column(PortableJSON, nullable=False)
    # Canonical field -> {column, column_index, method, confidence, reason}.
    mapping: Mapped[dict[str, Any]] = mapped_column(PortableJSON, nullable=False)
    # Date parsing decision for the mapped date column (order, source, ambiguity).
    date_parsing: Mapped[dict[str, Any] | None] = mapped_column(PortableJSON, nullable=True)
    # ISO currency code seen in the sales values ("$", "₹", "Rs."), if any.
    currency: Mapped[str | None] = mapped_column(String(8), nullable=True)
    locale: Mapped[str | None] = mapped_column(String(32), nullable=True)
    # A hash of the sales records each analysis reads ({"records": ..., "forecast": ...}).
    # Re-processing compares them to tell which stored results still describe the data.
    # Null for datasets processed before Phase 4: everything is then recalculated.
    fingerprints: Mapped[dict[str, str] | None] = mapped_column(PortableJSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, nullable=False)


class DataQualityReport(Base):
    __tablename__ = "data_quality_reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id", ondelete="CASCADE"), nullable=False)
    data_source_id: Mapped[int] = mapped_column(
        ForeignKey("data_sources.id", ondelete="CASCADE"), index=True, nullable=False
    )
    data_import_id: Mapped[int] = mapped_column(
        ForeignKey("data_imports.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    rows_received: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_processed: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_accepted: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_rejected: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicate_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    invalid_records: Mapped[int] = mapped_column(Integer, nullable=False)
    missing_values: Mapped[int] = mapped_column(Integer, nullable=False)
    missing_value_pct: Mapped[float] = mapped_column(Float, nullable=False)
    # 0-100; see quality_service.health_score for the formula.
    health_score: Mapped[int] = mapped_column(Integer, nullable=False)
    # Component scores {validity, completeness, uniqueness} in 0..1.
    components: Mapped[dict[str, float]] = mapped_column(PortableJSON, nullable=False)
    # [{code, field, count, severity, message, examples}]
    issues: Mapped[list[dict[str, Any]]] = mapped_column(PortableJSON, nullable=False)
    # Per canonical field: {present, missing, invalid}.
    field_stats: Mapped[dict[str, Any]] = mapped_column(PortableJSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, nullable=False)
