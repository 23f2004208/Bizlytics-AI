"""ML analytics endpoints (``/api/ml/*``; capabilities live in ``analytics.py``).

* ``GET  /forecast``              stored forecast (or ``NOT_RUN``) — never trains
* ``POST /forecast``              train in the background; poll the GET
* ``GET  /anomalies``             computed on first read, then served from storage
* ``GET  /products``              computed on first read, then served from storage
* ``POST /market-basket``         mine in the background; ``GET`` returns the stored rules
* ``POST /customer-segmentation`` cluster in the background; ``GET`` returns the stored segments

Every endpoint resolves the dataset through the caller's business (another tenant's
ID is a 404), checks the dataset's capabilities before doing any work, and answers
with the same envelope: status, model used and why, metrics, results, timestamps.
A POST answers 202 when it queued a run and 200 when a stored result already
answers the request.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import CurrentBusiness, DbSession, JobRunnerDep, SessionFactoryDep, SettingsDep
from app.core.errors import NotFoundError
from app.models import Business, MLAnalysis, MLResult, MLStatus, Product
from app.schemas.ml import (
    AnomalyMethod,
    ForecastRequest,
    MarketBasketRequest,
    MLModelOut,
    MLResultOut,
    SegmentationRequest,
)
from app.services import forecasting_service, ml_service, product_analysis_service
from app.services.analytics_views import dataset_ref
from app.services.dataset_service import ResolvedDataset, resolve_dataset
from app.services.ml_service import BY_ANALYSIS, OVERALL, InlineJobRunner

DataSourceParam = Annotated[int | None, Query(ge=1, description="Defaults to the most recently analysed data source.")]

router = APIRouter(prefix="/api/ml", tags=["ml analytics"])


def _envelope(
    dataset: ResolvedDataset,
    analysis: MLAnalysis,
    row: MLResult | None,
    *,
    scope: str = OVERALL,
    blocked: str | None = None,
    request: dict[str, Any] | None = None,
) -> MLResultOut:
    """One response shape for every state: blocked by capabilities, not run yet, running, done."""
    base: dict[str, Any] = {
        "dataset": dataset_ref(dataset),
        "analysis": BY_ANALYSIS[analysis].slug,
        "scope": scope,
        "currency": dataset.profile.currency,
        "model": None,
        "metrics": None,
        "result": None,
        "requested_at": None,
        "started_at": None,
        "completed_at": None,
        "duration_ms": None,
    }
    if blocked is not None:
        return MLResultOut(**base, status=MLStatus.UNAVAILABLE, available=False, message=blocked, request=request or {})
    if row is None:
        return MLResultOut(**base, status="NOT_RUN", available=True, message=None, request=request or {})
    base.update(
        scope=row.scope,
        metrics=row.metrics,
        # Saved forecasts may still list models this server can't run (e.g. Prophet not installed).
        result=forecasting_service.without_unavailable_models(row.result)
        if analysis == MLAnalysis.FORECAST
        else row.result,
        requested_at=row.created_at,
        started_at=row.started_at,
        completed_at=row.completed_at,
        duration_ms=row.duration_ms,
    )
    if row.model_key:
        base["model"] = MLModelOut(
            key=row.model_key,
            name=row.model_name or row.model_key,
            type=row.model_type or "",
            reason=row.selection_reason or "",
            parameters=row.parameters or {},
        )
    return MLResultOut(
        **base,
        status=row.status,
        available=row.status != MLStatus.UNAVAILABLE,
        message=row.message,
        request=row.request_params or {},
    )


def _blocked(db: Session, dataset: ResolvedDataset, analysis: MLAnalysis) -> str | None:
    if not dataset.completed:
        return "Map a date and a sales amount column first; this dataset has no sales records yet."
    return ml_service.unavailable_reason(BY_ANALYSIS[analysis], ml_service.evaluate_capabilities(db, dataset))


def _stored(
    db: Session, business: Business, data_source_id: int | None, analysis: MLAnalysis, timeout: int, scope: str = OVERALL
) -> MLResultOut:
    dataset = resolve_dataset(db, business, data_source_id)
    if (blocked := _blocked(db, dataset, analysis)) is not None:
        return _envelope(dataset, analysis, None, scope=scope, blocked=blocked)
    row = ml_service.settle_interrupted(db, ml_service.find_result(db, dataset, analysis, scope), timeout)
    return _envelope(dataset, analysis, row, scope=scope)


def _forecast_scope(product_id: int | None) -> str:
    return OVERALL if product_id is None else f"product:{product_id}"


def _owned_product(db: Session, dataset: ResolvedDataset, product_id: int) -> Product:
    product = db.scalar(
        select(Product).where(
            Product.id == product_id,
            Product.business_id == dataset.data_source.business_id,
            Product.data_source_id == dataset.data_source.id,
        )
    )
    if product is None:
        raise NotFoundError("Product not found.")
    return product


# --- Forecast ---------------------------------------------------------------------------------


@router.get("/forecast", response_model=MLResultOut)
def get_forecast(
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
    data_source_id: DataSourceParam = None,
    product_id: Annotated[int | None, Query(ge=1)] = None,
) -> MLResultOut:
    """The stored forecast for total sales, or for one product. Never trains a model."""
    return _stored(
        db, business, data_source_id, MLAnalysis.FORECAST, settings.ml_job_timeout_seconds, _forecast_scope(product_id)
    )


@router.post("/forecast", response_model=MLResultOut)
def run_forecast(
    data: ForecastRequest,
    response: Response,
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
    runner: JobRunnerDep,
    session_factory: SessionFactoryDep,
) -> MLResultOut:
    """Select, train and evaluate a forecasting model in the background."""
    dataset = resolve_dataset(db, business, data.data_source_id)
    scope = _forecast_scope(data.product_id)
    params: dict[str, Any] = {"horizon": data.horizon, "model": data.model, "product_id": data.product_id}
    if (blocked := _blocked(db, dataset, MLAnalysis.FORECAST)) is not None:
        return _envelope(dataset, MLAnalysis.FORECAST, None, scope=scope, blocked=blocked, request=params)
    if data.product_id is not None:
        _owned_product(db, dataset, data.product_id)
    row, started = ml_service.request_result(
        db, dataset, MLAnalysis.FORECAST, params, scope=scope, force=data.force, runner=runner,
        session_factory=session_factory, timeout_seconds=settings.ml_job_timeout_seconds,
    )  # fmt: skip
    if started:
        response.status_code = status.HTTP_202_ACCEPTED
    return _envelope(dataset, MLAnalysis.FORECAST, row)


# --- Anomalies and products: quick, so computed on first read and then stored ---------------------


def _computed_on_read(
    db: Session,
    business: Business,
    data_source_id: int | None,
    analysis: MLAnalysis,
    params: dict[str, Any],
    scope: str,
    session_factory: SessionFactoryDep,
    timeout: int,
) -> MLResultOut:
    dataset = resolve_dataset(db, business, data_source_id)
    if (blocked := _blocked(db, dataset, analysis)) is not None:
        return _envelope(dataset, analysis, None, scope=scope, blocked=blocked, request=params)
    row, _ = ml_service.request_result(
        db, dataset, analysis, params, scope=scope, runner=InlineJobRunner(), session_factory=session_factory,
        timeout_seconds=timeout,
    )  # fmt: skip
    return _envelope(dataset, analysis, row)


@router.get("/anomalies", response_model=MLResultOut)
def get_anomalies(
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
    session_factory: SessionFactoryDep,
    data_source_id: DataSourceParam = None,
    method: AnomalyMethod = "auto",
) -> MLResultOut:
    """Unusual sales periods. ``method=auto`` lets the data choose the detection method."""
    return _computed_on_read(
        db, business, data_source_id, MLAnalysis.ANOMALIES, {"method": method}, f"method:{method}", session_factory,
        settings.ml_job_timeout_seconds,
    )  # fmt: skip


@router.get("/products", response_model=MLResultOut)
def get_products(
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
    session_factory: SessionFactoryDep,
    data_source_id: DataSourceParam = None,
    limit: Annotated[int, Query(ge=1, le=product_analysis_service.MAX_LIMIT)] = product_analysis_service.DEFAULT_LIMIT,
) -> MLResultOut:
    """Revenue, contribution, ranking, growth and trend per product."""
    return _computed_on_read(
        db, business, data_source_id, MLAnalysis.PRODUCTS, {"limit": limit}, OVERALL, session_factory,
        settings.ml_job_timeout_seconds,
    )  # fmt: skip


# --- Market basket & customer segmentation ----------------------------------------------------------


def _queued(
    db: Session,
    business: Business,
    analysis: MLAnalysis,
    data_source_id: int | None,
    params: dict[str, Any],
    force: bool,
    response: Response,
    runner: JobRunnerDep,
    session_factory: SessionFactoryDep,
    timeout: int,
) -> MLResultOut:
    dataset = resolve_dataset(db, business, data_source_id)
    if (blocked := _blocked(db, dataset, analysis)) is not None:
        return _envelope(dataset, analysis, None, blocked=blocked, request=params)
    row, started = ml_service.request_result(
        db, dataset, analysis, params, force=force, runner=runner, session_factory=session_factory,
        timeout_seconds=timeout,
    )  # fmt: skip
    if started:
        response.status_code = status.HTTP_202_ACCEPTED
    return _envelope(dataset, analysis, row)


@router.get("/market-basket", response_model=MLResultOut)
def get_market_basket(
    business: CurrentBusiness, db: DbSession, settings: SettingsDep, data_source_id: DataSourceParam = None
) -> MLResultOut:
    return _stored(db, business, data_source_id, MLAnalysis.MARKET_BASKET, settings.ml_job_timeout_seconds)


@router.post("/market-basket", response_model=MLResultOut)
def run_market_basket(
    data: MarketBasketRequest,
    response: Response,
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
    runner: JobRunnerDep,
    session_factory: SessionFactoryDep,
) -> MLResultOut:
    """Mine frequent itemsets and association rules in the background."""
    params = {"min_support": data.min_support, "min_confidence": data.min_confidence, "min_lift": data.min_lift,
              "algorithm": data.algorithm}  # fmt: skip
    return _queued(db, business, MLAnalysis.MARKET_BASKET, data.data_source_id, params, data.force, response, runner,
                   session_factory, settings.ml_job_timeout_seconds)  # fmt: skip


@router.get("/customer-segmentation", response_model=MLResultOut)
def get_customer_segmentation(
    business: CurrentBusiness, db: DbSession, settings: SettingsDep, data_source_id: DataSourceParam = None
) -> MLResultOut:
    return _stored(db, business, data_source_id, MLAnalysis.CUSTOMER_SEGMENTATION, settings.ml_job_timeout_seconds)


@router.post("/customer-segmentation", response_model=MLResultOut)
def run_customer_segmentation(
    data: SegmentationRequest,
    response: Response,
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
    runner: JobRunnerDep,
    session_factory: SessionFactoryDep,
) -> MLResultOut:
    """Compute RFM features and K-Means segments in the background."""
    return _queued(db, business, MLAnalysis.CUSTOMER_SEGMENTATION, data.data_source_id, {"clusters": data.clusters},
                   data.force, response, runner, session_factory, settings.ml_job_timeout_seconds)  # fmt: skip
