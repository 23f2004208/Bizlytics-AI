"""Which processed dataset a request is about — always scoped to the caller's business."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import AppError, NotFoundError
from app.models import (
    Business,
    DataImport,
    DataQualityReport,
    DatasetProfile,
    DataSource,
    ProcessingStatus,
    SalesTransaction,
)
from app.services.data_source_service import get_data_source
from app.services.schema_mapping import FIELD_RULES

ANALYSED = (ProcessingStatus.COMPLETED, ProcessingStatus.NEEDS_MAPPING)


class NoDatasetError(NotFoundError):
    code = "NO_DATASET"
    message = "No analysed sales data yet. Connect a Google Sheet and import it first."


class DatasetNeedsMappingError(AppError):
    status_code = 409
    code = "DATASET_NEEDS_MAPPING"
    message = "Bizlytics couldn't find a date and a sales amount column. Map your columns to see analytics."


def _labels(fields: list[str]) -> str:
    """["transaction_id", "product"] -> "Transaction ID and Product"."""
    labels = [FIELD_RULES[name].label for name in fields]
    return labels[0] if len(labels) == 1 else f"{', '.join(labels[:-1])} and {labels[-1]}"


@dataclass
class ResolvedDataset:
    data_source: DataSource
    data_import: DataImport
    profile: DatasetProfile
    report: DataQualityReport

    @property
    def mapping(self) -> dict[str, Any]:
        return self.profile.mapping

    def has(self, field_name: str) -> bool:
        return self.mapping.get(field_name, {}).get("method") in ("auto", "manual", "derived")

    def missing_reason(self, fields: list[str]) -> str:
        """'Customer ID was not detected.' — or, for fields switched off by the user, say so."""
        turned_off = [n for n in fields if self.mapping.get(n, {}).get("reason") == "Turned off manually."]
        absent = [n for n in fields if n not in turned_off]
        parts = []
        if absent:
            parts.append(f"{_labels(absent)} {'was' if len(absent) == 1 else 'were'} not detected.")
        if turned_off:
            parts.append(f"{_labels(turned_off)} {'is' if len(turned_off) == 1 else 'are'} turned off in your column mapping.")
        return " ".join(parts)

    @property
    def completed(self) -> bool:
        return self.data_import.processing_status == ProcessingStatus.COMPLETED


def owned_transactions(dataset: ResolvedDataset) -> list[Any]:
    """WHERE clause shared by every analytics query: tenant + dataset + processed import."""
    return [
        SalesTransaction.business_id == dataset.data_source.business_id,
        SalesTransaction.data_source_id == dataset.data_source.id,
        SalesTransaction.data_import_id == dataset.data_import.id,
    ]


def load_dataset(db: Session, data_source: DataSource, data_import: DataImport) -> ResolvedDataset | None:
    """The dataset for one specific processed import, or None if its metadata is gone."""
    profile = db.scalar(select(DatasetProfile).where(DatasetProfile.data_import_id == data_import.id))
    report = db.scalar(select(DataQualityReport).where(DataQualityReport.data_import_id == data_import.id))
    if profile is None or report is None:
        return None
    return ResolvedDataset(data_source, data_import, profile, report)


def _latest_analysed_import(db: Session, data_source: DataSource) -> DataImport | None:
    return db.scalar(
        select(DataImport)
        .where(DataImport.data_source_id == data_source.id, DataImport.processing_status.in_(ANALYSED))
        .order_by(DataImport.id.desc())
        .limit(1)
    )


def resolve_dataset(
    db: Session, business: Business, data_source_id: int | None, *, require_completed: bool = False
) -> ResolvedDataset:
    """The given data source (404 unless owned by ``business``) or the one the user worked with last.

    "Worked with" is ``DataSource.updated_at``: importing, re-mapping or manually
    synchronising a sheet makes it the default. A scheduled background sync leaves
    that timestamp alone, so the dashboard never switches sheets on its own.
    """
    if data_source_id is not None:
        data_source = get_data_source(db, business, data_source_id)
        data_import = _latest_analysed_import(db, data_source)
    else:
        row = db.execute(
            select(DataSource, DataImport)
            .join(DataImport, DataImport.data_source_id == DataSource.id)
            .where(DataSource.business_id == business.id, DataImport.processing_status.in_(ANALYSED))
            .order_by(DataSource.updated_at.desc(), DataSource.id.desc(), DataImport.id.desc())
            .limit(1)
        ).first()
        data_source, data_import = (row[0], row[1]) if row else (None, None)

    if data_source is None or data_import is None:
        raise NoDatasetError()
    dataset = load_dataset(db, data_source, data_import)
    if dataset is None:
        raise NoDatasetError()
    if require_completed and not dataset.completed:
        raise DatasetNeedsMappingError()
    return dataset
