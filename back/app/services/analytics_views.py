"""Turn stored dataset metadata into API response models (shared by several routers)."""

from __future__ import annotations

from app.schemas.analytics import (
    DatasetProfileOut,
    DatasetRefOut,
    FieldMappingOut,
    MappingOut,
    QualityReportOut,
)
from app.services.dataset_service import ResolvedDataset
from app.services.quality_service import health_label
from app.services.schema_mapping import FIELD_RULES


def dataset_ref(dataset: ResolvedDataset) -> DatasetRefOut:
    return DatasetRefOut(
        data_source_id=dataset.data_source.id,
        spreadsheet_name=dataset.data_source.spreadsheet_name,
        sheet_name=dataset.data_source.sheet_name,
        import_id=dataset.data_import.id,
        processing_status=dataset.data_import.processing_status,
        processed_at=dataset.data_import.processed_at,
    )


def _mapping_list(dataset: ResolvedDataset) -> list[FieldMappingOut]:
    stored = dataset.mapping
    return [FieldMappingOut(**stored[name]) for name in FIELD_RULES if name in stored]


def profile_out(dataset: ResolvedDataset) -> DatasetProfileOut:
    profile = dataset.profile
    cells = profile.row_count * profile.column_count
    return DatasetProfileOut(
        dataset=dataset_ref(dataset),
        row_count=profile.row_count,
        column_count=profile.column_count,
        duplicate_row_count=profile.duplicate_row_count,
        missing_cell_count=profile.missing_cell_count,
        missing_cell_pct=round(profile.missing_cell_count / cells * 100, 2) if cells else 0.0,
        columns=profile.columns,
        mapping=_mapping_list(dataset),
        date_parsing=profile.date_parsing,
        currency=profile.currency,
        locale=profile.locale,
    )


def quality_out(dataset: ResolvedDataset) -> QualityReportOut:
    report = dataset.report
    return QualityReportOut(
        dataset=dataset_ref(dataset),
        rows_received=report.rows_received,
        rows_processed=report.rows_processed,
        rows_accepted=report.rows_accepted,
        rows_rejected=report.rows_rejected,
        duplicate_rows=report.duplicate_rows,
        invalid_records=report.invalid_records,
        missing_values=report.missing_values,
        missing_value_pct=report.missing_value_pct,
        health_score=report.health_score,
        health_label=health_label(report.health_score),
        components=report.components,
        issues=report.issues,
        field_stats=report.field_stats,
        created_at=report.created_at,
    )


def mapping_out(dataset: ResolvedDataset) -> MappingOut:
    return MappingOut(
        dataset=dataset_ref(dataset),
        columns=[column["name"] for column in dataset.profile.columns],
        fields=_mapping_list(dataset),
        overrides=dataset.data_source.mapping_overrides or {},
    )
