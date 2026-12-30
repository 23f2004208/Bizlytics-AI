"""Synchronisation state for a data source.

``DataSource.sync_status`` is the current state shown to the user; ``SyncRun`` is the
history: one row per attempt, manual or scheduled, with what it found and how long
it took. A run that finds nothing new changes no data and creates no import.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from sqlalchemy import Boolean, Enum, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, PortableJSON, UTCDateTime, utcnow


class SyncStatus(StrEnum):
    # Connected, and not synchronised since (the state right after connecting a sheet).
    CONNECTED = "CONNECTED"
    SYNCING = "SYNCING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


class SyncTrigger(StrEnum):
    MANUAL = "MANUAL"
    SCHEDULED = "SCHEDULED"


def _enum(enum_cls: type[StrEnum], name: str) -> Enum:
    # VARCHAR + CHECK, like every other enum in the schema (portable, no native PG enum).
    return Enum(enum_cls, native_enum=False, create_constraint=True, length=32, name=name)


class SyncRun(Base):
    __tablename__ = "sync_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id", ondelete="CASCADE"), nullable=False)
    data_source_id: Mapped[int] = mapped_column(
        ForeignKey("data_sources.id", ondelete="CASCADE"), index=True, nullable=False
    )
    trigger: Mapped[SyncTrigger] = mapped_column(_enum(SyncTrigger, "sync_trigger"), nullable=False)
    # SYNCING while it runs, then SUCCESS or FAILED (never CONNECTED).
    status: Mapped[SyncStatus] = mapped_column(_enum(SyncStatus, "sync_run_status"), nullable=False)
    # Whether the sheet differed from the stored copy; None until the comparison has been made.
    changed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    rows_total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    new_rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    updated_rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    removed_rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Rows of the sheet set aside by cleaning: exact duplicates, and rows that failed validation.
    duplicate_rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    failed_rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # What was done with the stored analytics: {"kept": [...], "recalculated": [...]}.
    analytics: Mapped[dict[str, list[str]] | None] = mapped_column(PortableJSON, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Safe to show to the user; technical details go to the server log only.
    error_message: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # The import this run stored, when the sheet had changed.
    data_import_id: Mapped[int | None] = mapped_column(
        ForeignKey("data_imports.id", ondelete="SET NULL"), nullable=True
    )
    started_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
