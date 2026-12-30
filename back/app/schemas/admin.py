"""Admin responses. They carry accounts and sync health only — never sales figures or sheet contents."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models import ConnectionStatus, SyncStatus, UserRole
from app.schemas.sync import AutoSyncOut


class AdminOverviewOut(BaseModel):
    total_users: int
    # Accounts that are not disabled.
    active_users: int
    disabled_users: int
    data_sources: int
    # Data sources currently connected to a readable sheet.
    connected_sheets: int
    # Data sources whose most recent sync failed.
    sync_failures: int
    # Failed sync attempts in the last 24 hours (a failing source is retried, so this can be larger).
    failed_syncs_24h: int
    syncing_now: int
    auto_sync: AutoSyncOut


class AdminUserOut(BaseModel):
    id: int
    full_name: str
    email: str
    role: UserRole
    is_active: bool
    created_at: datetime
    business_name: str | None
    data_sources: int
    # The most recent successful sync of any of the user's data sources.
    last_sync_at: datetime | None


class AdminUserPageOut(BaseModel):
    items: list[AdminUserOut]
    total: int
    page: int
    page_size: int


class AdminDataSourceOut(BaseModel):
    id: int
    spreadsheet_name: str
    sheet_name: str
    connection_status: ConnectionStatus
    sync_status: SyncStatus
    last_sync_at: datetime | None
    error: str | None


class AdminUserDetailOut(AdminUserOut):
    business_type: str | None
    sources: list[AdminDataSourceOut]


class AdminUserUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_active: bool


class SyncHealthRowOut(BaseModel):
    data_source_id: int
    user_id: int
    user_name: str
    user_email: str
    business_name: str
    spreadsheet_name: str
    sheet_name: str
    connection_status: ConnectionStatus
    status: SyncStatus
    last_sync_at: datetime | None
    last_attempt_at: datetime | None
    consecutive_failures: int
    error: str | None


class SyncHealthPageOut(BaseModel):
    items: list[SyncHealthRowOut]
    total: int
    page: int
    page_size: int
