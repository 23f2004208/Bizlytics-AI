from __future__ import annotations

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import (
    AnalyticsRefresherDep,
    CurrentBusiness,
    DbSession,
    SettingsDep,
    SyncRateLimit,
)
from app.core.config import Settings
from app.core.errors import AppError, NotFoundError
from app.models import DataImport, DataSource, DataSourceProvider, ProcessingStatus, QuarantinedRow
from app.schemas.analytics import (
    DatasetProfileOut,
    MappingOut,
    MappingUpdateRequest,
    ProcessingSummaryOut,
    QualityReportOut,
    RejectedRowOut,
    RejectedRowsOut,
)
from app.schemas.data import (
    CreateLinkSourceRequest,
    DatasetPreviewOut,
    DataSourceOut,
    UploadFileRequest,
)
from app.services import data_source_service, ingestion_service, processing_service, simple_sources, sync_service
from app.services.analytics_views import dataset_ref, mapping_out, profile_out, quality_out
from app.services.dataset_service import resolve_dataset
from app.services.source_gateway import source_gateway
from app.services.processing_service import ProcessingOutcome
from app.services.schema_mapping import FIELD_RULES, MappingError, missing_required, validate_overrides

logger = logging.getLogger("bizlytics.data")

router = APIRouter(prefix="/api/data-sources", tags=["data sources"])


def _summary(outcome: ProcessingOutcome) -> ProcessingSummaryOut:
    return ProcessingSummaryOut(
        status=outcome.status,
        rows_received=outcome.quality.rows_received,
        rows_accepted=outcome.quality.rows_accepted,
        rows_rejected=outcome.quality.rows_rejected,
        health_score=outcome.quality.health_score,
        missing_fields=[FIELD_RULES[name].label for name in missing_required(outcome.mappings)],
        dropped_overrides=outcome.dropped_overrides,
    )


def _process_latest(db: Session, source: DataSource) -> ProcessingOutcome:
    data_import = processing_service.latest_raw_import(db, source)
    if data_import is None:
        raise NotFoundError("Import this sheet before analysing it.", code="NO_IMPORT_YET")
    return processing_service.process_import(db, source, data_import)


@router.get("", response_model=list[DataSourceOut])
def list_data_sources(business: CurrentBusiness, db: DbSession) -> list[DataSourceOut]:
    return [data_source_service.to_out(db, source) for source in data_source_service.list_data_sources(db, business)]


@router.get("/{data_source_id}", response_model=DataSourceOut)
def get_data_source(data_source_id: int, business: CurrentBusiness, db: DbSession) -> DataSourceOut:
    return data_source_service.to_out(db, data_source_service.get_data_source(db, business, data_source_id))


@router.post("/{data_source_id}/import", response_model=DatasetPreviewOut, dependencies=[SyncRateLimit])
def import_data_source(
    data_source_id: int,
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
) -> DatasetPreviewOut:
    """Read the shared sheet, store a raw snapshot, then profile, map, clean and store it."""
    source = data_source_service.get_data_source(db, business, data_source_id)
    with source_gateway(source) as gateway:
        data_import = ingestion_service.run_import(db, source, gateway, settings)
    return _processed_preview(db, source, data_import, settings)


def _processed_preview(db: Session, source: DataSource, data_import: DataImport, settings: Settings) -> DatasetPreviewOut:
    processing: ProcessingSummaryOut
    try:
        processing = _summary(processing_service.process_import(db, source, data_import))
    except AppError as exc:
        # The raw import succeeded; report the analysis failure without losing it.
        processing = ProcessingSummaryOut(
            status=ProcessingStatus.FAILED,
            rows_received=data_import.row_count or 0,
            rows_accepted=0,
            rows_rejected=0,
            health_score=None,
            missing_fields=[],
            dropped_overrides=[],
            error=exc.message,
        )
    preview = data_source_service.build_preview(db, source, limit=settings.preview_row_limit)
    preview.processing = processing
    return preview


# --- Adding data: a shared sheet link, or a file ------------------------------------------------


@router.post("/link", response_model=DatasetPreviewOut, status_code=status.HTTP_201_CREATED, dependencies=[SyncRateLimit])
def connect_sheet_link(
    data: CreateLinkSourceRequest,
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
) -> DatasetPreviewOut:
    """Save a Google Sheet shared as "Anyone with the link" and import it now. It is re-read on the sync schedule."""
    link = simple_sources.parse_sheet_link(data.url)
    source = data_source_service.create_simple_source(
        db, business, DataSourceProvider.SHEET_LINK, key=link.key.replace("/", "-")[:128],
        name=(data.name or "").strip() or "Google Sheet (shared link)", sheet_name=f"Tab {link.gid}" if link.gid else "Sheet",
        locale=simple_sources.DATE_ORDER_LOCALES[data.date_order], url=data.url.strip(),
    )  # fmt: skip
    try:
        with source_gateway(source) as gateway:
            data_import = ingestion_service.run_import(db, source, gateway, settings)
    except AppError:
        if _never_imported(db, source):
            # Nothing was ever read from this link: don't leave an empty data source behind.
            data_source_service.delete_data_source(db, source)
        raise
    return _processed_preview(db, source, data_import, settings)


@router.post("/upload", response_model=DatasetPreviewOut, status_code=status.HTTP_201_CREATED, dependencies=[SyncRateLimit])
def upload_file(
    data: UploadFileRequest,
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
) -> DatasetPreviewOut:
    """Import a CSV or Excel file as a new data source."""
    values = simple_sources.read_upload(data.filename, simple_sources.decode_upload(data.content_base64))
    # Check the file before saving anything, so a bad file leaves no data source behind.
    ingestion_service.analyze_sheet_values(values, max_rows=settings.import_max_rows, max_columns=settings.import_max_columns)
    source = data_source_service.create_simple_source(
        db, business, DataSourceProvider.FILE_UPLOAD, key=f"upload-{uuid.uuid4().hex}",
        name=(data.name or "").strip() or data.filename, sheet_name=data.filename,
        locale=simple_sources.DATE_ORDER_LOCALES[data.date_order],
    )  # fmt: skip
    with source_gateway(source, uploaded=values) as gateway:
        data_import = ingestion_service.run_import(db, source, gateway, settings)
    return _processed_preview(db, source, data_import, settings)


@router.post("/{data_source_id}/upload", response_model=DatasetPreviewOut, dependencies=[SyncRateLimit])
def upload_new_version(
    data_source_id: int,
    data: UploadFileRequest,
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
    refresh_analytics: AnalyticsRefresherDep,
) -> DatasetPreviewOut:
    """Replace an uploaded file with a new version: compared row by row, like a sync; unchanged analytics are kept."""
    source = data_source_service.get_data_source(db, business, data_source_id)
    if source.provider != DataSourceProvider.FILE_UPLOAD:
        raise AppError("Only a data source that came from an uploaded file can be replaced by a file.",
                       code="NOT_AN_UPLOAD", status_code=status.HTTP_409_CONFLICT)  # fmt: skip
    values = simple_sources.read_upload(data.filename, simple_sources.decode_upload(data.content_base64))
    _, changed = sync_service.apply_upload(db, source, values, settings)
    source.sheet_name = data.filename
    db.commit()
    if changed:
        refresh_analytics(source.id)
    return data_source_service.build_preview(db, source, limit=settings.preview_row_limit)


def _never_imported(db: Session, source: DataSource) -> bool:
    return data_source_service.latest_import(db, source, succeeded_only=True) is None


@router.post("/{data_source_id}/process", response_model=ProcessingSummaryOut)
def process_data_source(data_source_id: int, business: CurrentBusiness, db: DbSession) -> ProcessingSummaryOut:
    """Re-run profiling, mapping and cleaning on the stored snapshot (the sheet is not read again)."""
    source = data_source_service.get_data_source(db, business, data_source_id)
    return _summary(_process_latest(db, source))


@router.get("/{data_source_id}/preview", response_model=DatasetPreviewOut)
def preview_data_source(
    data_source_id: int,
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
    limit: Annotated[int | None, Query(ge=1, le=200)] = None,
) -> DatasetPreviewOut:
    source = data_source_service.get_data_source(db, business, data_source_id)
    return data_source_service.build_preview(db, source, limit=limit or settings.preview_row_limit)


@router.get("/{data_source_id}/profile", response_model=DatasetProfileOut)
def data_source_profile(data_source_id: int, business: CurrentBusiness, db: DbSession) -> DatasetProfileOut:
    return profile_out(resolve_dataset(db, business, data_source_id))


@router.get("/{data_source_id}/quality", response_model=QualityReportOut)
def data_source_quality(data_source_id: int, business: CurrentBusiness, db: DbSession) -> QualityReportOut:
    return quality_out(resolve_dataset(db, business, data_source_id))


@router.get("/{data_source_id}/mapping", response_model=MappingOut)
def get_mapping(data_source_id: int, business: CurrentBusiness, db: DbSession) -> MappingOut:
    return mapping_out(resolve_dataset(db, business, data_source_id))


@router.put("/{data_source_id}/mapping", response_model=MappingOut)
def update_mapping(
    data_source_id: int, data: MappingUpdateRequest, business: CurrentBusiness, db: DbSession
) -> MappingOut:
    """Save manual column choices and immediately re-process the stored snapshot."""
    source = data_source_service.get_data_source(db, business, data_source_id)
    data_import = processing_service.latest_raw_import(db, source)
    if data_import is None:
        raise NotFoundError("Import this sheet before mapping its columns.", code="NO_IMPORT_YET")
    headers = [column["name"] for column in data_import.columns or []]
    try:
        validate_overrides(headers, data.overrides)
    except MappingError as exc:
        raise AppError(str(exc), code="INVALID_MAPPING", status_code=422) from exc

    source.mapping_overrides = data.overrides or None
    db.commit()
    processing_service.process_import(db, source, data_import)
    return mapping_out(resolve_dataset(db, business, data_source_id))


@router.get("/{data_source_id}/rejected-rows", response_model=RejectedRowsOut)
def rejected_rows(
    data_source_id: int,
    business: CurrentBusiness,
    db: DbSession,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> RejectedRowsOut:
    dataset = resolve_dataset(db, business, data_source_id)
    where = (
        QuarantinedRow.business_id == business.id,
        QuarantinedRow.data_source_id == dataset.data_source.id,
        QuarantinedRow.data_import_id == dataset.data_import.id,
    )
    total = db.scalar(select(func.count()).select_from(QuarantinedRow).where(*where)) or 0
    rows = db.scalars(select(QuarantinedRow).where(*where).order_by(QuarantinedRow.row_number).limit(limit))
    return RejectedRowsOut(
        dataset=dataset_ref(dataset),
        columns=[column["name"] for column in dataset.profile.columns],
        total=total,
        items=[RejectedRowOut.model_validate(row) for row in rows],
    )


@router.delete("/{data_source_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_data_source(data_source_id: int, business: CurrentBusiness, db: DbSession) -> None:
    data_source_service.delete_data_source(db, data_source_service.get_data_source(db, business, data_source_id))

