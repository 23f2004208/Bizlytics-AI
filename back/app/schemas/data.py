from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.analytics import ProcessingSummaryOut

from app.models import ConnectionStatus, DataSourceProvider, ImportStatus, ProcessingStatus, SyncStatus

DateOrder = Literal["auto", "day_first", "month_first"]


class CreateLinkSourceRequest(BaseModel):
    """A Google Sheet shared as "Anyone with the link can view" (no Google sign-in needed)."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=20, max_length=1000)
    name: str | None = Field(default=None, max_length=255)
    date_order: DateOrder = "auto"


class UploadFileRequest(BaseModel):
    """A CSV or Excel file, sent as base64 so no multipart dependency is needed."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1, max_length=14_000_000)  # about 10 MB of file
    name: str | None = Field(default=None, max_length=255)
    date_order: DateOrder = "auto"


class ColumnProfileOut(BaseModel):
    index: int
    name: str
    inferred_type: str
    non_empty_count: int
    empty_count: int
    sample_values: list[Any]


class DataImportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    status: ImportStatus
    row_count: int | None
    column_count: int | None
    header_row_number: int | None
    skipped_empty_rows: int | None
    warnings: list[str] | None
    error_code: str | None
    error_message: str | None
    started_at: datetime
    completed_at: datetime | None
    processing_status: ProcessingStatus | None = None
    processing_error: str | None = None
    processed_at: datetime | None = None


class DataSourceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    provider: DataSourceProvider
    spreadsheet_id: str
    spreadsheet_name: str
    # Where the owner can open the source; None for an uploaded file.
    spreadsheet_url: str | None
    sheet_id: int
    sheet_name: str
    connection_status: ConnectionStatus
    # CONNECTED (never synchronised) | SYNCING | SUCCESS | FAILED — see GET /data-sources/{id}/sync.
    sync_status: SyncStatus
    row_count: int | None
    column_count: int | None
    last_sync_at: datetime | None
    last_error: str | None
    created_at: datetime
    updated_at: datetime
    latest_import: DataImportOut | None


class PreviewRowOut(BaseModel):
    row_number: int
    values: list[Any]


class DatasetPreviewOut(BaseModel):
    data_source: DataSourceOut
    import_id: int
    row_count: int
    column_count: int
    columns: list[ColumnProfileOut]
    rows: list[PreviewRowOut]
    preview_limit: int
    # Phase 2 pipeline outcome, present right after an import or re-processing.
    processing: ProcessingSummaryOut | None = None
