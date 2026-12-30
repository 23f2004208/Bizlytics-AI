"""Data sources owned by a business.

Isolation rule: every lookup is filtered by ``business_id``. A data source that
belongs to another business is indistinguishable from one that doesn't exist (404).
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import InvalidWorksheetError, NotFoundError
from app.models import (
    Business,
    ConnectionStatus,
    DataImport,
    DataSource,
    DataSourceProvider,
    ImportStatus,
    RawDataRow,
    SyncStatus,
)
from app.schemas.data import (
    ColumnProfileOut,
    DataImportOut,
    DatasetPreviewOut,
    DataSourceOut,
    PreviewRowOut,
)
from app.services import simple_sources
from app.services.sheet_types import SheetsGateway


def list_data_sources(db: Session, business: Business) -> list[DataSource]:
    return list(
        db.scalars(
            select(DataSource)
            .where(DataSource.business_id == business.id)
            .order_by(DataSource.updated_at.desc(), DataSource.id.desc())
        )
    )


def get_data_source(db: Session, business: Business, data_source_id: int) -> DataSource:
    data_source = db.scalar(
        select(DataSource).where(
            DataSource.id == data_source_id, DataSource.business_id == business.id
        )
    )
    if data_source is None:
        raise NotFoundError("Data source not found.")
    return data_source


def create_simple_source(
    db: Session,
    business: Business,
    provider: DataSourceProvider,
    *,
    key: str,
    name: str,
    sheet_name: str,
    locale: str | None,
    url: str | None = None,
) -> DataSource:
    """Save a file upload or a sheet link as a data source (pasting the same link again reuses it)."""
    data_source = db.scalar(
        select(DataSource).where(
            DataSource.business_id == business.id,
            DataSource.provider == provider,
            DataSource.spreadsheet_id == key,
            DataSource.sheet_id == simple_sources.SINGLE_SHEET_ID,
        )
    )
    if data_source is None:
        data_source = DataSource(
            business_id=business.id,
            provider=provider,
            spreadsheet_id=key,
            sheet_id=simple_sources.SINGLE_SHEET_ID,
            connection_status=ConnectionStatus.PENDING,
            spreadsheet_name=name,
            sheet_name=sheet_name,
        )
        db.add(data_source)
    else:
        data_source.spreadsheet_name = name
        data_source.sheet_name = sheet_name
        if data_source.connection_status in (ConnectionStatus.DISCONNECTED, ConnectionStatus.ERROR):
            data_source.connection_status = ConnectionStatus.PENDING
            data_source.last_error = None
    data_source.source_url = url
    data_source.spreadsheet_locale = locale
    db.commit()
    return data_source


def delete_data_source(db: Session, data_source: DataSource) -> None:
    db.delete(data_source)
    db.commit()


def disconnect(db: Session, data_source: DataSource) -> DataSource:
    """Stop synchronising this sheet. The imported data and everything computed from it stay."""
    data_source.connection_status = ConnectionStatus.DISCONNECTED
    db.commit()
    return data_source


def mark_connected(db: Session, data_source: DataSource) -> DataSource:
    imported = latest_import(db, data_source, succeeded_only=True) is not None
    data_source.connection_status = ConnectionStatus.CONNECTED if imported else ConnectionStatus.PENDING
    data_source.last_error = None
    db.commit()
    return data_source


def reconnect(db: Session, data_source: DataSource, gateway: SheetsGateway) -> DataSource:
    """Check the sheet can still be read, then let it be synchronised again.

    Raises the usual user-facing errors (sheet no longer shared, sheet gone, tab gone)
    and leaves the data source as it was.
    """
    metadata = gateway.get_spreadsheet(data_source.spreadsheet_id)
    sheet = metadata.find_sheet(data_source.sheet_id)
    if sheet is None:
        raise InvalidWorksheetError(
            "The worksheet no longer exists in this spreadsheet. Connect another worksheet instead."
        )
    if data_source.provider == DataSourceProvider.SHEET_LINK:
        # A link has no metadata call that proves access: reading the sheet does.
        gateway.get_sheet_values(data_source.spreadsheet_id, sheet.title)
    data_source.spreadsheet_name = metadata.title
    data_source.sheet_name = sheet.title
    imported = latest_import(db, data_source, succeeded_only=True) is not None
    data_source.connection_status = ConnectionStatus.CONNECTED if imported else ConnectionStatus.PENDING
    data_source.last_error = None
    if data_source.sync_status == SyncStatus.FAILED:
        # The failure belonged to the old connection; the next sync starts with a clean slate.
        data_source.sync_status = SyncStatus.CONNECTED
        data_source.sync_failures = 0
    db.commit()
    return data_source


def latest_import(db: Session, data_source: DataSource, *, succeeded_only: bool = False) -> DataImport | None:
    query = select(DataImport).where(DataImport.data_source_id == data_source.id)
    if succeeded_only:
        query = query.where(DataImport.status == ImportStatus.SUCCEEDED)
    return db.scalar(query.order_by(DataImport.id.desc()).limit(1))


def to_out(db: Session, data_source: DataSource) -> DataSourceOut:
    latest = latest_import(db, data_source)
    return DataSourceOut(
        id=data_source.id,
        provider=data_source.provider,
        spreadsheet_id=data_source.spreadsheet_id,
        spreadsheet_name=data_source.spreadsheet_name,
        spreadsheet_url=simple_sources.source_url(data_source),
        sheet_id=data_source.sheet_id,
        sheet_name=data_source.sheet_name,
        connection_status=data_source.connection_status,
        sync_status=data_source.sync_status,
        row_count=data_source.row_count,
        column_count=data_source.column_count,
        last_sync_at=data_source.last_sync_at,
        last_error=data_source.last_error,
        created_at=data_source.created_at,
        updated_at=data_source.updated_at,
        latest_import=DataImportOut.model_validate(latest) if latest else None,
    )


def build_preview(db: Session, data_source: DataSource, *, limit: int) -> DatasetPreviewOut:
    """Preview from the stored snapshot — the sheet is not read again."""
    data_import = latest_import(db, data_source, succeeded_only=True)
    if data_import is None:
        raise NotFoundError("No data has been imported for this data source yet.", code="NO_IMPORT_YET")
    rows = db.scalars(
        select(RawDataRow)
        .where(RawDataRow.data_import_id == data_import.id)
        .order_by(RawDataRow.row_number)
        .limit(limit)
    )
    return DatasetPreviewOut(
        data_source=to_out(db, data_source),
        import_id=data_import.id,
        row_count=data_import.row_count or 0,
        column_count=data_import.column_count or 0,
        columns=[ColumnProfileOut.model_validate(column) for column in data_import.columns or []],
        rows=[PreviewRowOut(row_number=row.row_number, values=row.values) for row in rows],
        preview_limit=limit,
    )
