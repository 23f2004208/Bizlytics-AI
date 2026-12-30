from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from app.models import ProcessingStatus
from app.services.schema_mapping import CANONICAL_FIELDS


class DatasetRefOut(BaseModel):
    data_source_id: int
    spreadsheet_name: str
    sheet_name: str
    import_id: int
    processing_status: ProcessingStatus | None
    processed_at: datetime | None


class FieldMappingOut(BaseModel):
    field: str
    label: str
    column_index: int | None
    column: str | None
    # auto | manual | derived | none
    method: str
    confidence: float
    reason: str
    candidates: list[dict[str, Any]]


class DatasetProfileOut(BaseModel):
    dataset: DatasetRefOut
    row_count: int
    column_count: int
    duplicate_row_count: int
    missing_cell_count: int
    missing_cell_pct: float
    columns: list[dict[str, Any]]
    mapping: list[FieldMappingOut]
    date_parsing: dict[str, Any] | None
    currency: str | None
    locale: str | None


class QualityReportOut(BaseModel):
    dataset: DatasetRefOut
    rows_received: int
    rows_processed: int
    rows_accepted: int
    rows_rejected: int
    duplicate_rows: int
    invalid_records: int
    missing_values: int
    missing_value_pct: float
    health_score: int
    health_label: str
    components: dict[str, float]
    issues: list[dict[str, Any]]
    field_stats: dict[str, Any]
    created_at: datetime


class MappingUpdateRequest(BaseModel):
    """Field -> column name to force a mapping, or null to leave the field unmapped.

    Fields not listed are mapped automatically.
    """

    model_config = ConfigDict(extra="forbid")

    overrides: dict[str, str | None]

    @field_validator("overrides")
    @classmethod
    def _known_fields(cls, value: dict[str, str | None]) -> dict[str, str | None]:
        unknown = sorted(set(value) - set(CANONICAL_FIELDS))
        if unknown:
            raise ValueError(f"Unknown field(s): {', '.join(unknown)}.")
        return value


class MappingOut(BaseModel):
    dataset: DatasetRefOut
    columns: list[str]
    fields: list[FieldMappingOut]
    overrides: dict[str, str | None]


class ProcessingSummaryOut(BaseModel):
    status: ProcessingStatus
    rows_received: int
    rows_accepted: int
    rows_rejected: int
    health_score: int | None
    missing_fields: list[str]
    dropped_overrides: list[str]
    error: str | None = None


class RejectedRowOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    row_number: int
    values: list[Any]
    reasons: list[dict[str, Any]]
    duplicate_of_row: int | None


class RejectedRowsOut(BaseModel):
    dataset: DatasetRefOut
    columns: list[str]
    total: int
    items: list[RejectedRowOut]


class DetectedFieldOut(BaseModel):
    field: str
    label: str
    detected: bool
    column: str | None
    method: str
    confidence: float


class CapabilityOut(BaseModel):
    key: str
    label: str
    description: str
    group: str
    requires: list[str]
    missing_fields: list[str]
    available: bool
    reason: str | None


class MLModelOptionOut(BaseModel):
    key: str
    label: str
    applicable: bool
    reason: str | None


class MLModuleOut(BaseModel):
    # forecast | anomalies | products | market_basket | customer_segmentation
    key: str
    label: str
    description: str
    # The capability that enables this module.
    capability: str
    available: bool
    reason: str | None
    # Models / methods this module could use on this dataset, with a reason for each it cannot.
    models: list[MLModelOptionOut]


class CapabilitiesOut(BaseModel):
    dataset: DatasetRefOut
    detected_fields: list[DetectedFieldOut]
    capabilities: list[CapabilityOut]
    # Compact {capability_key: available} map.
    flags: dict[str, bool]
    stats: dict[str, Any]
    # ML analytics modules: which can run on this dataset, with which models.
    modules: list[MLModuleOut] = []


class DashboardSummaryOut(BaseModel):
    dataset: DatasetRefOut
    date_range: dict[str, Any]
    currency: str | None
    quality: dict[str, Any]
    # Each metric: {available, value, reason, ...}
    metrics: dict[str, dict[str, Any]]


class TrendPointOut(BaseModel):
    period: date
    revenue: float
    records: int
    transactions: int | None
    quantity: float | None


class SalesTrendOut(BaseModel):
    dataset: DatasetRefOut
    currency: str | None
    granularity: str
    has_transactions: bool
    has_quantity: bool
    points: list[TrendPointOut]


class BreakdownItemOut(BaseModel):
    name: str
    revenue: float
    share: float
    quantity: float | None
    records: int


class BreakdownOut(BaseModel):
    dataset: DatasetRefOut
    currency: str | None
    available: bool
    reason: str | None
    total: int = 0
    items: list[BreakdownItemOut] = []
    others: dict[str, Any] | None = None
    unassigned_revenue: float | None = None


class DistributionBinOut(BaseModel):
    start: float
    end: float
    count: int


class DistributionOut(BaseModel):
    dataset: DatasetRefOut
    currency: str | None
    available: bool
    reason: str | None
    basis: str
    count: int | None = None
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    median: float | None = None
    bins: list[DistributionBinOut] = []
