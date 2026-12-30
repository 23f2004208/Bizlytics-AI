from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from sqlalchemy import Enum, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base, PortableJSON, TimestampMixin, UTCDateTime, utcnow
from app.models.sync import SyncStatus

if TYPE_CHECKING:
    from app.models.business import Business


class DataSourceProvider(StrEnum):
    # A Google Sheet shared "Anyone with the link", read as CSV without signing in to Google.
    SHEET_LINK = "SHEET_LINK"
    # A CSV or Excel file uploaded by the owner; a new version is uploaded the same way.
    FILE_UPLOAD = "FILE_UPLOAD"


class ConnectionStatus(StrEnum):
    # Sheet selected and access validated, but no successful import yet.
    PENDING = "PENDING"
    CONNECTED = "CONNECTED"
    ERROR = "ERROR"
    # The owner chose to stop synchronising this source (its data is kept).
    DISCONNECTED = "DISCONNECTED"


class ImportStatus(StrEnum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class ProcessingStatus(StrEnum):
    """Phase 2 pipeline outcome for an import (profiling -> mapping -> cleaning -> storage)."""

    # Canonical sales records were stored (possibly with some rows quarantined).
    COMPLETED = "COMPLETED"
    # Profiled, but no date and/or sales amount column could be mapped.
    NEEDS_MAPPING = "NEEDS_MAPPING"
    FAILED = "FAILED"


def _enum(enum_cls: type[StrEnum], name: str) -> Enum:
    # VARCHAR + CHECK constraint: portable between SQLite and PostgreSQL and
    # avoids native PostgreSQL ENUM migrations when values are added later.
    return Enum(enum_cls, native_enum=False, create_constraint=True, length=32, name=name)


class DataSource(TimestampMixin, Base):
    __tablename__ = "data_sources"
    __table_args__ = (UniqueConstraint("business_id", "provider", "spreadsheet_id", "sheet_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(
        ForeignKey("businesses.id", ondelete="CASCADE"), index=True, nullable=False
    )
    provider: Mapped[DataSourceProvider] = mapped_column(
        _enum(DataSourceProvider, "data_source_provider"), nullable=False
    )
    spreadsheet_id: Mapped[str] = mapped_column(String(128), nullable=False)
    spreadsheet_name: Mapped[str] = mapped_column(String(255), nullable=False)
    # Google's numeric sheetId is stable across tab renames; sheet_name is refreshed on sync.
    sheet_id: Mapped[int] = mapped_column(Integer, nullable=False)
    sheet_name: Mapped[str] = mapped_column(String(255), nullable=False)
    # SHEET_LINK: the link the owner pasted (where the CSV is read from). None for the other providers.
    source_url: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    connection_status: Mapped[ConnectionStatus] = mapped_column(
        _enum(ConnectionStatus, "connection_status"), default=ConnectionStatus.PENDING, nullable=False
    )
    row_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    column_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # When the sheet was last read successfully (by an import or a sync, changed or not).
    last_sync_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    last_error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    sync_status: Mapped[SyncStatus] = mapped_column(
        _enum(SyncStatus, "sync_status"), default=SyncStatus.CONNECTED, server_default="CONNECTED", nullable=False
    )
    # Set when a sync starts: it is both the lock that stops two syncs of one sheet
    # overlapping and the clock the scheduler uses to decide when the next one is due.
    last_sync_attempt_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    # Consecutive failed syncs; the scheduler waits longer after each one.
    sync_failures: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    # Locale for the owner's chosen date order (e.g. "en_IN"); decides day/month order.
    spreadsheet_locale: Mapped[str | None] = mapped_column(String(32), nullable=True)
    # User corrections to automatic column mapping: {canonical_field: column name | null}.
    mapping_overrides: Mapped[dict[str, Any] | None] = mapped_column(PortableJSON, nullable=True)

    business: Mapped[Business] = relationship(back_populates="data_sources")
    imports: Mapped[list[DataImport]] = relationship(
        back_populates="data_source",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DataImport.id.desc()",
    )


class DataImport(Base):
    """One ingestion run of a data source, with the structure that was detected."""

    __tablename__ = "data_imports"

    id: Mapped[int] = mapped_column(primary_key=True)
    data_source_id: Mapped[int] = mapped_column(
        ForeignKey("data_sources.id", ondelete="CASCADE"), index=True, nullable=False
    )
    status: Mapped[ImportStatus] = mapped_column(
        _enum(ImportStatus, "import_status"), default=ImportStatus.RUNNING, nullable=False
    )
    row_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    column_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    header_row_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    skipped_empty_rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # List of column profiles: name, index, inferred_type, counts, samples.
    columns: Mapped[list[dict[str, Any]] | None] = mapped_column(PortableJSON, nullable=True)
    warnings: Mapped[list[str] | None] = mapped_column(PortableJSON, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(500), nullable=True)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    processing_status: Mapped[ProcessingStatus | None] = mapped_column(
        _enum(ProcessingStatus, "processing_status"), nullable=True
    )
    processing_error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    processed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    data_source: Mapped[DataSource] = relationship(back_populates="imports")


class RawDataRow(Base):
    """A raw sheet row, kept exactly as read, for Phase 2 analytics to consume."""

    __tablename__ = "raw_data_rows"
    __table_args__ = (UniqueConstraint("data_import_id", "row_number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    data_import_id: Mapped[int] = mapped_column(
        ForeignKey("data_imports.id", ondelete="CASCADE"), index=True, nullable=False
    )
    # 1-based row number in the Google Sheet, for traceability back to the source.
    row_number: Mapped[int] = mapped_column(Integer, nullable=False)
    values: Mapped[list[Any]] = mapped_column(PortableJSON, nullable=False)
