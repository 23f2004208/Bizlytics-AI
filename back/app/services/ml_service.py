"""Orchestration of the ML analytics: gate on capabilities, run, store, serve.

Each analysis is one ``Module``: the capability that enables it and the function
that computes it. This module owns everything around the models:

* **Dynamic selection** — an analysis runs only when the dataset's capability check
  says it can; otherwise the caller gets the reason, and nothing is computed.
* **Storage** — one ``MLResult`` row per (processed import, analysis, scope) with the
  model used, why, its parameters, metrics and predictions. No fitted model objects.
* **Caching** — a stored result is returned as long as the request is the same and
  the data has not been re-processed; nothing is retrained on a page load.
* **Background work** — expensive analyses are queued on a small worker pool and
  the request returns immediately; the caller polls the stored row.
* **Failure handling** — a model error marks the row FAILED with a safe message
  (details go to the log); it never takes the API down or loses other results.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from typing import Any, Protocol

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.orm.exc import StaleDataError

from app.core.config import get_settings
from app.core.database import utcnow
from app.models import DataImport, DataSource, MLAnalysis, MLResult, MLStatus, Product, SalesTransaction
from app.services import (
    anomaly_detection_service,
    capability_service,
    customer_segmentation_service,
    forecasting_service,
    market_basket_service,
    product_analysis_service,
)
from app.services import feature_engineering_service as features
from app.services.dataset_service import ResolvedDataset, load_dataset, owned_transactions
from app.services.feature_engineering_service import InsufficientData

logger = logging.getLogger("bizlytics.ml")

OVERALL = "overall"
FAILURE_MESSAGE = "The analysis could not be completed. Please try again."
INTERRUPTED_MESSAGE = "The analysis was interrupted before it finished. Run it again."


# --- Background runner ----------------------------------------------------------------------


class JobRunner(Protocol):
    def submit(self, job: Callable[[], None]) -> None: ...


class ThreadJobRunner:
    """A small, bounded pool: ML work queues here instead of occupying request threads."""

    def __init__(self, max_workers: int, name: str = "bizlytics-ml"):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=name)

    def submit(self, job: Callable[[], None]) -> None:
        self._executor.submit(job)


class InlineJobRunner:
    """Runs the job before returning — for cheap analyses and for tests."""

    def submit(self, job: Callable[[], None]) -> None:
        job()


@lru_cache
def get_job_runner() -> JobRunner:
    return ThreadJobRunner(get_settings().ml_max_workers)


def jsonable(value: Any) -> Any:
    """Plain Python values only: numpy scalars converted, NaN / infinity stored as null.

    JSON has no NaN, and PostgreSQL's JSONB rejects it; a missing number is null.
    """
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [jsonable(item) for item in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


# --- Computing each analysis ----------------------------------------------------------------


@dataclass
class Computed:
    model_key: str
    model_name: str
    model_type: str
    selection_reason: str
    parameters: dict[str, Any]
    metrics: dict[str, Any]
    result: dict[str, Any]


def _date_range(prepared: features.PreparedSeries) -> dict[str, Any]:
    return {
        "frequency": prepared.frequency,
        "observations": prepared.observations,
        "start": prepared.first_sale_date.isoformat(),
        "end": prepared.last_sale_date.isoformat(),
    }


def compute_forecast(db: Session, dataset: ResolvedDataset, params: dict[str, Any]) -> Computed:
    product_id = params.get("product_id")
    product = db.get(Product, product_id) if product_id is not None else None
    if product_id is not None and (product is None or product.data_source_id != dataset.data_source.id):
        raise InsufficientData("That product is no longer part of this dataset.")
    daily = features.load_daily_sales(db, dataset, product_id=product_id)
    try:
        prepared = forecasting_service.prepare(daily)
    except InsufficientData as exc:
        raise InsufficientData(f"{forecasting_service.NOT_ENOUGH_HISTORY} {exc.reason}") from exc
    outcome = forecasting_service.run(prepared, horizon=params.get("horizon"), model=params.get("model") or "auto")
    outcome.result["subject"] = (
        {"kind": "product", "product_id": product.id, "name": product.name} if product else {"kind": "overall"}
    )
    outcome.result["data_used"] = {**_date_range(prepared), "measure": "revenue"}
    return Computed(outcome.model_key, outcome.model_name, outcome.model_type, outcome.selection_reason,
                    outcome.parameters, outcome.metrics, outcome.result)  # fmt: skip


def compute_anomalies(db: Session, dataset: ResolvedDataset, params: dict[str, Any]) -> Computed:
    measures = features.load_daily_measures(db, dataset)
    try:
        prepared = anomaly_detection_service.prepare(measures["revenue"])
    except InsufficientData as exc:
        raise InsufficientData(f"{anomaly_detection_service.NOT_ENOUGH_HISTORY} {exc.reason}") from exc
    explain_products = dataset.has("product")
    outcome = anomaly_detection_service.run(
        prepared, measures, method=params.get("method") or "auto",
        products=features.load_product_daily_sales(db, dataset) if explain_products else None,
        product_names=features.load_product_names(db, dataset) if explain_products else None,
    )  # fmt: skip
    outcome.result["data_used"] = {**_date_range(prepared), "measures": list(measures.columns)}
    return Computed(outcome.model_key, outcome.model_name, "anomaly_detection", outcome.selection_reason,
                    outcome.parameters, outcome.metrics, outcome.result)  # fmt: skip


def compute_products(db: Session, dataset: ResolvedDataset, params: dict[str, Any]) -> Computed:
    total = db.scalar(select(func.sum(SalesTransaction.sales_amount)).where(*owned_transactions(dataset))) or 0.0
    outcome = product_analysis_service.run(
        features.load_product_daily_sales(db, dataset),
        features.load_product_names(db, dataset),
        total_revenue=float(total),
        has_quantity=dataset.has("quantity"),
        limit=int(params.get("limit") or product_analysis_service.DEFAULT_LIMIT),
    )
    outcome.result["data_used"] = {
        "products": outcome.result["total_products"],
        **outcome.result["date_range"],
    }
    return Computed(outcome.model_key, outcome.model_name, "descriptive", outcome.selection_reason,
                    outcome.parameters, outcome.metrics, outcome.result)  # fmt: skip


def compute_market_basket(db: Session, dataset: ResolvedDataset, params: dict[str, Any]) -> Computed:
    outcome = market_basket_service.run(
        features.load_baskets(db, dataset),
        min_support=params.get("min_support"),
        min_confidence=params.get("min_confidence"),
        min_lift=params.get("min_lift"),
        algorithm=params.get("algorithm") or "auto",
    )
    outcome.result["data_used"] = {
        "transactions": outcome.metrics["transactions"],
        "multi_item_transactions": outcome.metrics["multi_item_transactions"],
        "products": outcome.metrics["products"],
    }
    return Computed(outcome.model_key, outcome.model_name, "association_rules", outcome.selection_reason,
                    outcome.parameters, outcome.metrics, outcome.result)  # fmt: skip


def compute_segmentation(db: Session, dataset: ResolvedDataset, params: dict[str, Any]) -> Computed:
    reference = features.last_sale_date(db, dataset)
    if reference is None:
        raise InsufficientData("No dated sales were found.")
    unattributed = db.scalar(
        select(func.count()).select_from(SalesTransaction).where(
            *owned_transactions(dataset), SalesTransaction.customer_id.is_(None)
        )
    )  # fmt: skip
    outcome = customer_segmentation_service.run(
        features.load_rfm(db, dataset),
        reference_date=reference,
        frequency_basis="transactions" if dataset.has("transaction_id") else "purchase days",
        unattributed_records=int(unattributed or 0),
        clusters=params.get("clusters"),
    )
    outcome.result["data_used"] = {
        "customers": outcome.metrics["customers"],
        "reference_date": reference.isoformat(),
        "features": ["recency", "frequency", "monetary"],
    }
    return Computed(outcome.model_key, outcome.model_name, "clustering" if outcome.model_key == "kmeans" else "descriptive",
                    outcome.selection_reason, outcome.parameters, outcome.metrics, outcome.result)  # fmt: skip


@dataclass(frozen=True)
class Module:
    analysis: MLAnalysis
    slug: str
    label: str
    description: str
    # The capability (see capability_service) that must be available.
    capability: str
    compute: Callable[[Session, ResolvedDataset, dict[str, Any]], Computed]
    # Prefix for "not enough data" reasons, where the spec asks for a fixed sentence.
    insufficient_prefix: str | None = None


MODULES: tuple[Module, ...] = (
    Module(MLAnalysis.FORECAST, "forecast", "Sales Forecast", "Projected sales for the coming days, weeks or months.",
           "forecasting", compute_forecast, forecasting_service.NOT_ENOUGH_HISTORY),
    Module(MLAnalysis.ANOMALIES, "anomalies", "Anomaly Detection", "Periods with unusually high or low sales.",
           "anomaly_detection", compute_anomalies, anomaly_detection_service.NOT_ENOUGH_HISTORY),
    Module(MLAnalysis.PRODUCTS, "products", "Product Analytics",
           "Revenue, contribution, ranking, growth and trend for every product.", "product_analysis", compute_products),
    Module(MLAnalysis.MARKET_BASKET, "market_basket", "Market Basket", "Products that are bought together.",
           "market_basket", compute_market_basket),
    Module(MLAnalysis.CUSTOMER_SEGMENTATION, "customer_segmentation", "Customer Segmentation",
           "RFM analysis and groups of customers with similar behaviour.", "customer_segmentation",
           compute_segmentation),
)  # fmt: skip
BY_ANALYSIS = {module.analysis: module for module in MODULES}

# The request each module's page makes when it is first opened: (scope, options). Background
# refreshes use the same ones, so they fill exactly the result the page will then read.
DEFAULT_REQUESTS: dict[MLAnalysis, tuple[str, dict[str, Any]]] = {
    MLAnalysis.FORECAST: (OVERALL, {"horizon": None, "model": "auto", "product_id": None}),
    MLAnalysis.ANOMALIES: ("method:auto", {"method": "auto"}),
    MLAnalysis.PRODUCTS: (OVERALL, {"limit": product_analysis_service.DEFAULT_LIMIT}),
    MLAnalysis.MARKET_BASKET: (
        OVERALL,
        {"min_support": None, "min_confidence": None, "min_lift": None, "algorithm": "auto"},
    ),
    MLAnalysis.CUSTOMER_SEGMENTATION: (OVERALL, {"clusters": None}),
}
# How long a background refresh waits for a run someone else already started.
WAIT_FOR_RUNNING_SECONDS = 180


# --- Availability ---------------------------------------------------------------------------


def unavailable_reason(module: Module, capabilities: list[dict[str, Any]]) -> str | None:
    """Why the dataset cannot support this module, or None if it can."""
    capability = next(item for item in capabilities if item["key"] == module.capability)
    if capability["available"]:
        return None
    reason = capability["reason"] or "This analysis is not available for this dataset."
    # Missing columns are explained as they are; too little data gets the module's standard sentence.
    if module.insufficient_prefix and not capability["missing_fields"]:
        return f"{module.insufficient_prefix} {reason}"
    return reason


def evaluate_capabilities(db: Session, dataset: ResolvedDataset) -> list[dict[str, Any]]:
    return capability_service.evaluate(dataset, capability_service.dataset_stats(db, dataset))


def describe_modules(db: Session, dataset: ResolvedDataset, capabilities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each ML module's availability and the models it could use on this dataset."""
    flags = {item["key"]: item["available"] for item in capabilities}
    described = []
    for module in MODULES:
        reason = unavailable_reason(module, capabilities)
        models: list[dict[str, Any]] = []
        if reason is None:
            models = _models_for(db, dataset, module, flags)
        described.append(
            {
                "key": module.slug,
                "label": module.label,
                "description": module.description,
                "capability": module.capability,
                "available": reason is None,
                "reason": reason,
                "models": models,
            }
        )
    return described


def _model(key: str, label: str, applicable: bool = True, reason: str | None = None) -> dict[str, Any]:
    return {"key": key, "label": label, "applicable": applicable, "reason": reason}


def _models_for(db: Session, dataset: ResolvedDataset, module: Module, flags: dict[str, bool]) -> list[dict[str, Any]]:
    if module.analysis in (MLAnalysis.FORECAST, MLAnalysis.ANOMALIES):
        service = forecasting_service if module.analysis == MLAnalysis.FORECAST else anomaly_detection_service
        try:
            prepared = service.prepare(features.load_daily_sales(db, dataset))
        except InsufficientData:
            return []  # the capability check normally catches this first
        if module.analysis == MLAnalysis.FORECAST:
            return [
                _model(m["key"], m["label"], m["applicable"], m["reason"]) for m in forecasting_service.plan(prepared)
            ]
        applicable = anomaly_detection_service.method_applicability(prepared.observations, prepared.frequency)
        return [
            _model(key, anomaly_detection_service.METHOD_LABELS[key], applicable[key] is None, applicable[key])
            for key in anomaly_detection_service.METHOD_KEYS
        ]
    if module.analysis == MLAnalysis.PRODUCTS:
        return [_model("descriptive", "Sales aggregation with Mann-Kendall trend test")]
    if module.analysis == MLAnalysis.MARKET_BASKET:
        return [_model("apriori", "Apriori"), _model("fpgrowth", "FP-Growth")]
    rfm = flags.get("rfm_analysis", False)
    return [
        _model("rfm", "RFM analysis", rfm, None if rfm else "Needs customers who bought on more than one day."),
        _model("kmeans", "K-Means clustering"),
    ]


# --- Stored results ---------------------------------------------------------------------------


def find_result(db: Session, dataset: ResolvedDataset, analysis: MLAnalysis, scope: str = OVERALL) -> MLResult | None:
    """The stored result for this exact processed import — never another tenant's or an older import's."""
    return db.scalar(
        select(MLResult).where(
            MLResult.business_id == dataset.data_source.business_id,
            MLResult.data_source_id == dataset.data_source.id,
            MLResult.data_import_id == dataset.data_import.id,
            MLResult.analysis == analysis,
            MLResult.scope == scope,
        )
    )


def _in_progress(row: MLResult, timeout_seconds: int) -> bool:
    """Queued or running, and not abandoned (a restart can leave a row RUNNING forever)."""
    if row.status not in (MLStatus.PENDING, MLStatus.RUNNING):
        return False
    return utcnow() - (row.started_at or row.created_at) < timedelta(seconds=timeout_seconds)


def settle_interrupted(db: Session, row: MLResult | None, timeout_seconds: int) -> MLResult | None:
    """Mark a job that never finished as failed, so the UI stops waiting for it."""
    if row is not None and row.status in (MLStatus.PENDING, MLStatus.RUNNING) and not _in_progress(row, timeout_seconds):
        row.status = MLStatus.FAILED
        row.message = INTERRUPTED_MESSAGE
        row.completed_at = utcnow()
        db.commit()
    return row


def request_result(
    db: Session,
    dataset: ResolvedDataset,
    analysis: MLAnalysis,
    params: dict[str, Any],
    *,
    runner: JobRunner,
    session_factory: sessionmaker[Session],
    scope: str = OVERALL,
    force: bool = False,
    timeout_seconds: int = 900,
) -> tuple[MLResult, bool]:
    """Return the stored result if it answers this request; otherwise start a run.

    The second value is True when a new run was started. A run already in progress is
    never duplicated, and a finished result is reused while the request parameters are
    unchanged (``force`` re-runs it anyway).
    """
    row = find_result(db, dataset, analysis, scope)
    if row is not None:
        if _in_progress(row, timeout_seconds):
            return row, False
        finished = row.status in (MLStatus.COMPLETED, MLStatus.UNAVAILABLE)
        if finished and not force and row.request_params == params:
            return row, False

    if row is None:
        row = MLResult(
            business_id=dataset.data_source.business_id,
            data_source_id=dataset.data_source.id,
            data_import_id=dataset.data_import.id,
            analysis=analysis,
            scope=scope,
        )
        db.add(row)
    row.status = MLStatus.PENDING
    row.request_params = params
    row.model_key = row.model_name = row.model_type = row.selection_reason = row.message = None
    row.parameters = row.metrics = row.result = None
    row.created_at = utcnow()
    row.started_at = row.completed_at = row.duration_ms = None
    try:
        db.commit()
    except IntegrityError:
        # Another request created the same row a moment ago: use theirs.
        db.rollback()
        existing = find_result(db, dataset, analysis, scope)
        if existing is None:
            raise
        return existing, False

    result_id = row.id
    runner.submit(lambda: execute(session_factory, result_id))
    db.refresh(row)
    return row, True


def ensure_default_results(
    db: Session,
    dataset: ResolvedDataset,
    session_factory: sessionmaker[Session],
    *,
    timeout_seconds: int,
    wait_seconds: float = WAIT_FOR_RUNNING_SECONDS,
) -> dict[MLAnalysis, MLResult | None]:
    """The stored result of every module this dataset supports, computing the missing ones now.

    Meant for background work (after a sync, before writing AI insights): it blocks
    until each analysis has finished. A finished result is used as it is, whatever
    options it was run with — it is what the ML Analytics page shows — and only a
    missing, failed or abandoned one is (re)computed, with the default options. A
    module the dataset cannot support maps to None and nothing is run for it.
    """
    capabilities = evaluate_capabilities(db, dataset)
    results: dict[MLAnalysis, MLResult | None] = {}
    for module in MODULES:
        if unavailable_reason(module, capabilities) is not None:
            results[module.analysis] = None
            continue
        scope, params = DEFAULT_REQUESTS[module.analysis]
        row = find_result(db, dataset, module.analysis, scope)
        deadline = time.monotonic() + wait_seconds
        while row is not None and _in_progress(row, timeout_seconds) and time.monotonic() < deadline:
            time.sleep(0.5)
            db.rollback()  # end this session's read snapshot so the other worker's commit is visible
            row = find_result(db, dataset, module.analysis, scope)
        if row is None or row.status not in (MLStatus.COMPLETED, MLStatus.UNAVAILABLE):
            if row is None or not _in_progress(row, timeout_seconds):
                row, _ = request_result(
                    db, dataset, module.analysis, dict(params), scope=scope, runner=InlineJobRunner(),
                    session_factory=session_factory, timeout_seconds=timeout_seconds,
                )  # fmt: skip
                db.refresh(row)
        results[module.analysis] = row
    return results


def execute(session_factory: sessionmaker[Session], result_id: int) -> None:
    """Run one queued analysis in its own session and store the outcome."""
    with session_factory() as db:
        row = db.get(MLResult, result_id)
        if row is None or row.status != MLStatus.PENDING:
            return
        row.status = MLStatus.RUNNING
        row.started_at = utcnow()
        db.commit()
        analysis, params = row.analysis, dict(row.request_params or {})
        source_id, import_id = row.data_source_id, row.data_import_id

        started = time.perf_counter()
        computed: Computed | None = None
        status, message = MLStatus.COMPLETED, None
        try:
            data_source, data_import = db.get(DataSource, source_id), db.get(DataImport, import_id)
            dataset = load_dataset(db, data_source, data_import) if data_source and data_import else None
            if dataset is None:
                raise InsufficientData("This dataset is no longer available.")
            computed = BY_ANALYSIS[analysis].compute(db, dataset, params)
        except InsufficientData as exc:
            status, message = MLStatus.UNAVAILABLE, exc.reason
        except Exception:  # noqa: BLE001 - a failing model must never take the worker down
            logger.exception("ML analysis %s failed for result %s", analysis, result_id)
            db.rollback()
            status, message = MLStatus.FAILED, FAILURE_MESSAGE

        # The data source may have been re-processed while we worked; its results are gone then.
        row = db.get(MLResult, result_id)
        if row is None:
            return
        row.status = status
        row.message = message[:600] if message else None
        if computed is not None:
            row.model_key = computed.model_key
            row.model_name = computed.model_name[:160]
            row.model_type = computed.model_type
            row.selection_reason = computed.selection_reason[:600]
            row.parameters = jsonable(computed.parameters)
            row.metrics = jsonable(computed.metrics)
            row.result = jsonable(computed.result)
        row.completed_at = utcnow()
        row.duration_ms = int((time.perf_counter() - started) * 1000)
        try:
            db.commit()
        except StaleDataError:
            db.rollback()  # deleted between the read above and this write
