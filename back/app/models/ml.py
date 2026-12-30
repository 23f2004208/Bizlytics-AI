"""Stored results of Phase 3 machine-learning analytics.

One row per (processed import, analysis, scope): which model ran, why it was chosen,
its parameters, evaluation metrics and predictions. Fitted model objects are never
stored — every model here refits in seconds from the canonical sales records, so a
result is reproducible from the row's parameters and the import it points at.

Rows are deleted whenever their data source is re-processed (see
``processing_service``), so a stored result always describes the current data.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import Enum, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, PortableJSON, UTCDateTime, utcnow


class MLAnalysis(StrEnum):
    FORECAST = "FORECAST"
    ANOMALIES = "ANOMALIES"
    PRODUCTS = "PRODUCTS"
    MARKET_BASKET = "MARKET_BASKET"
    CUSTOMER_SEGMENTATION = "CUSTOMER_SEGMENTATION"


class MLStatus(StrEnum):
    # Queued for the background worker.
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    # The analysis ran its checks and the data cannot support it (reason in ``message``).
    UNAVAILABLE = "UNAVAILABLE"
    FAILED = "FAILED"


def _enum(enum_cls: type[StrEnum], name: str) -> Enum:
    # VARCHAR + CHECK, like every other enum in the schema (portable, no native PG enum).
    return Enum(enum_cls, native_enum=False, create_constraint=True, length=32, name=name)


class MLResult(Base):
    __tablename__ = "ml_results"
    __table_args__ = (UniqueConstraint("data_import_id", "analysis", "scope"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id", ondelete="CASCADE"), nullable=False)
    data_source_id: Mapped[int] = mapped_column(
        ForeignKey("data_sources.id", ondelete="CASCADE"), index=True, nullable=False
    )
    data_import_id: Mapped[int] = mapped_column(
        ForeignKey("data_imports.id", ondelete="CASCADE"), index=True, nullable=False
    )
    analysis: Mapped[MLAnalysis] = mapped_column(_enum(MLAnalysis, "ml_analysis"), nullable=False)
    # What the result is about within the dataset: "overall", "product:17", "method:iqr".
    scope: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[MLStatus] = mapped_column(_enum(MLStatus, "ml_status"), nullable=False)
    # The options the run was asked for (horizon, model, thresholds); used to tell
    # whether a stored result answers a new request.
    request_params: Mapped[dict[str, Any]] = mapped_column(PortableJSON, nullable=False)

    model_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    model_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    selection_reason: Mapped[str | None] = mapped_column(String(600), nullable=True)
    # Fitted / chosen parameters (ARIMA order, k, thresholds).
    parameters: Mapped[dict[str, Any] | None] = mapped_column(PortableJSON, nullable=True)
    metrics: Mapped[dict[str, Any] | None] = mapped_column(PortableJSON, nullable=True)
    # Predictions and everything the UI draws.
    result: Mapped[dict[str, Any] | None] = mapped_column(PortableJSON, nullable=True)
    # Why the analysis is unavailable, or a safe description of a failure.
    message: Mapped[str | None] = mapped_column(String(600), nullable=True)

    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    # When training / computation finished: the timestamp shown with the result.
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
