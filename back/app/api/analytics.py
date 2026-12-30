"""Dataset-level analytics endpoints.

* ``/api/data/profile`` and ``/api/data/quality`` — the business's current dataset
  (or ``?data_source_id=``), mirroring ``/api/data-sources/{id}/profile|quality``.
* ``/api/dashboard/*`` — descriptive analytics ("What happened?").
* ``/api/ml/capabilities`` — what this dataset can support, including which ML
  modules and models apply (the ML endpoints themselves are in ``ml.py``).

Every endpoint resolves the dataset through ``resolve_dataset``, which only ever
returns data owned by the caller's business.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query

from app.api.deps import CurrentBusiness, DbSession
from app.schemas.analytics import (
    BreakdownOut,
    CapabilitiesOut,
    CapabilityOut,
    DashboardSummaryOut,
    DatasetProfileOut,
    DetectedFieldOut,
    DistributionOut,
    MLModuleOut,
    QualityReportOut,
    SalesTrendOut,
)
from app.services import capability_service, dashboard_service, ml_service
from app.services.analytics_views import dataset_ref, profile_out, quality_out
from app.services.dataset_service import ResolvedDataset, resolve_dataset
from app.services.quality_service import health_label

DataSourceParam = Annotated[int | None, Query(ge=1, description="Defaults to the most recently analysed data source.")]
LimitParam = Annotated[int, Query(ge=1, le=50)]

data_router = APIRouter(prefix="/api/data", tags=["datasets"])
dashboard_router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])
ml_router = APIRouter(prefix="/api/ml", tags=["capabilities"])


@data_router.get("/profile", response_model=DatasetProfileOut)
def current_profile(business: CurrentBusiness, db: DbSession, data_source_id: DataSourceParam = None) -> DatasetProfileOut:
    return profile_out(resolve_dataset(db, business, data_source_id))


@data_router.get("/quality", response_model=QualityReportOut)
def current_quality(business: CurrentBusiness, db: DbSession, data_source_id: DataSourceParam = None) -> QualityReportOut:
    return quality_out(resolve_dataset(db, business, data_source_id))


@ml_router.get("/capabilities", response_model=CapabilitiesOut)
def capabilities(business: CurrentBusiness, db: DbSession, data_source_id: DataSourceParam = None) -> CapabilitiesOut:
    dataset = resolve_dataset(db, business, data_source_id)
    stats = capability_service.dataset_stats(db, dataset)
    evaluated = capability_service.evaluate(dataset, stats)
    return CapabilitiesOut(
        dataset=dataset_ref(dataset),
        detected_fields=[DetectedFieldOut(**field) for field in capability_service.detected_fields(dataset)],
        capabilities=[CapabilityOut(**capability) for capability in evaluated],
        flags={capability["key"]: capability["available"] for capability in evaluated},
        stats={
            "accepted_rows": stats.accepted_rows,
            "distinct_dates": stats.distinct_dates,
            "span_days": stats.span_days,
            "transactions": stats.transactions,
            "multi_item_transactions": stats.multi_item_transactions,
            "products": stats.products,
            "categories": stats.categories,
            "customers": stats.customers,
            "repeat_customers": stats.repeat_customers,
            "locations": stats.locations,
        },
        modules=[MLModuleOut(**module) for module in ml_service.describe_modules(db, dataset, evaluated)],
    )


@dashboard_router.get("/summary", response_model=DashboardSummaryOut)
def summary(business: CurrentBusiness, db: DbSession, data_source_id: DataSourceParam = None) -> DashboardSummaryOut:
    dataset = resolve_dataset(db, business, data_source_id, require_completed=True)
    result = dashboard_service.summary(db, dataset)
    report = dataset.report
    return DashboardSummaryOut(
        dataset=dataset_ref(dataset),
        date_range=result["date_range"],
        currency=result["currency"],
        quality={
            "health_score": report.health_score,
            "health_label": health_label(report.health_score),
            "rows_received": report.rows_received,
            "rows_accepted": report.rows_accepted,
            "rows_rejected": report.rows_rejected,
        },
        metrics=result["metrics"],
    )


@dashboard_router.get("/sales-trend", response_model=SalesTrendOut)
def sales_trend(
    business: CurrentBusiness,
    db: DbSession,
    data_source_id: DataSourceParam = None,
    granularity: Literal["auto", "day", "week", "month"] = "auto",
) -> SalesTrendOut:
    dataset = resolve_dataset(db, business, data_source_id, require_completed=True)
    trend = dashboard_service.sales_trend(db, dataset, granularity)
    return SalesTrendOut(dataset=dataset_ref(dataset), currency=dataset.profile.currency, **trend)


def _breakdown(result: dict[str, Any], dataset: ResolvedDataset) -> BreakdownOut:
    fields = {key: value for key, value in result.items() if key != "value"}
    return BreakdownOut(dataset=dataset_ref(dataset), currency=dataset.profile.currency, **fields)


@dashboard_router.get("/products", response_model=BreakdownOut)
def top_products(
    business: CurrentBusiness, db: DbSession, data_source_id: DataSourceParam = None, limit: LimitParam = 10
) -> BreakdownOut:
    dataset = resolve_dataset(db, business, data_source_id, require_completed=True)
    return _breakdown(dashboard_service.products(db, dataset, limit), dataset)


@dashboard_router.get("/categories", response_model=BreakdownOut)
def categories(
    business: CurrentBusiness, db: DbSession, data_source_id: DataSourceParam = None, limit: LimitParam = 10
) -> BreakdownOut:
    dataset = resolve_dataset(db, business, data_source_id, require_completed=True)
    return _breakdown(dashboard_service.categories(db, dataset, limit), dataset)


@dashboard_router.get("/locations", response_model=BreakdownOut)
def locations(
    business: CurrentBusiness, db: DbSession, data_source_id: DataSourceParam = None, limit: LimitParam = 10
) -> BreakdownOut:
    dataset = resolve_dataset(db, business, data_source_id, require_completed=True)
    return _breakdown(dashboard_service.locations(db, dataset, limit), dataset)


@dashboard_router.get("/customers", response_model=BreakdownOut)
def top_customers(
    business: CurrentBusiness, db: DbSession, data_source_id: DataSourceParam = None, limit: LimitParam = 10
) -> BreakdownOut:
    dataset = resolve_dataset(db, business, data_source_id, require_completed=True)
    return _breakdown(dashboard_service.customers(db, dataset, limit), dataset)


@dashboard_router.get("/distribution", response_model=DistributionOut)
def distribution(business: CurrentBusiness, db: DbSession, data_source_id: DataSourceParam = None) -> DistributionOut:
    dataset = resolve_dataset(db, business, data_source_id, require_completed=True)
    return DistributionOut(
        dataset=dataset_ref(dataset), currency=dataset.profile.currency, **dashboard_service.distribution(db, dataset)
    )
