from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models import ConnectionStatus, SyncStatus, SyncTrigger


class SyncRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    trigger: SyncTrigger
    # SYNCING while it runs, then SUCCESS or FAILED.
    status: SyncStatus
    # False: the sheet was identical to the stored copy and nothing was rewritten.
    changed: bool | None
    rows_total: int | None
    new_rows: int | None
    updated_rows: int | None
    removed_rows: int | None
    duplicate_rows: int | None
    failed_rows: int | None
    # Stored analytics kept as they were / dropped for recalculation.
    analytics: dict[str, list[str]] | None
    error_code: str | None
    # Safe to show; never a stack trace.
    error_message: str | None
    started_at: datetime
    completed_at: datetime | None
    duration_ms: int | None


class AutoSyncOut(BaseModel):
    # False when the scheduler is switched off on this server.
    enabled: bool
    interval_minutes: int


class SyncStateOut(BaseModel):
    data_source_id: int
    # CONNECTED (never synchronised) | SYNCING | SUCCESS | FAILED
    status: SyncStatus
    connection_status: ConnectionStatus
    last_sync_at: datetime | None
    last_attempt_at: datetime | None
    consecutive_failures: int
    auto_sync: AutoSyncOut
    latest: SyncRunOut | None
    history: list[SyncRunOut]
