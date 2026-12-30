from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.analytics import DatasetRefOut

ForecastModel = Literal[
    "auto", "mean", "naive", "seasonal_naive", "linear_regression", "arima", "random_forest", "prophet"
]
AnomalyMethod = Literal["auto", "isolation_forest", "rolling_baseline", "zscore", "iqr"]
BasketAlgorithm = Literal["auto", "apriori", "fpgrowth"]


class _RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Defaults to the most recently analysed data source.
    data_source_id: int | None = Field(default=None, ge=1)
    # Re-run even if a stored result already answers this request.
    force: bool = False


class ForecastRequest(_RunRequest):
    # Periods ahead (days, weeks or months, whichever the data supports). Default: 7 / 4 / 3.
    horizon: int | None = Field(default=None, ge=1, le=90)
    model: ForecastModel = "auto"
    # Forecast one product instead of total sales.
    product_id: int | None = Field(default=None, ge=1)


class MarketBasketRequest(_RunRequest):
    min_support: float | None = Field(default=None, gt=0, le=1)
    min_confidence: float | None = Field(default=None, gt=0, le=1)
    min_lift: float | None = Field(default=None, ge=1, le=100)
    algorithm: BasketAlgorithm = "auto"


class SegmentationRequest(_RunRequest):
    # Force a number of groups; by default it is chosen by silhouette score.
    clusters: int | None = Field(default=None, ge=2, le=6)


class MLModelOut(BaseModel):
    key: str
    name: str
    # benchmark | regression | time_series | ensemble | additive | anomaly_detection |
    # clustering | association_rules | descriptive
    type: str
    # Why this model / method was selected.
    reason: str
    parameters: dict[str, Any]


class MLResultOut(BaseModel):
    dataset: DatasetRefOut
    # forecast | anomalies | products | market_basket | customer_segmentation
    analysis: str
    scope: str
    # NOT_RUN | PENDING | RUNNING | COMPLETED | UNAVAILABLE | FAILED
    status: str
    # False when the dataset cannot support this analysis (see ``message``).
    available: bool
    message: str | None
    currency: str | None
    request: dict[str, Any]
    model: MLModelOut | None
    metrics: dict[str, Any] | None
    # Predictions and everything the UI draws; shape depends on the analysis.
    result: dict[str, Any] | None
    requested_at: datetime | None
    started_at: datetime | None
    # Training / result timestamp.
    completed_at: datetime | None
    duration_ms: int | None
