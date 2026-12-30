"""Adaptive capability detection: what can be analysed with *this* dataset?

A capability is available when (1) the fields it needs were detected and (2) the
stored data is sufficient (e.g. forecasting needs enough days of history). Every
unavailable capability carries a plain-language reason.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session

from app.models import SalesTransaction
from app.services import anomaly_detection_service, forecasting_service
from app.services import feature_engineering_service as features
from app.services.dataset_service import ResolvedDataset, owned_transactions
from app.services.schema_mapping import FIELD_RULES

# Data-sufficiency thresholds (documented in the README). The two ML ones are owned by
# the services that enforce them, so the capability check and the model never disagree.
MIN_DATES_FOR_TRENDS = 2
MIN_DATES_FOR_ANOMALIES = anomaly_detection_service.MIN_PERIODS[features.DAY]
MIN_DATES_FOR_FORECASTING = forecasting_service.MIN_PERIODS[features.DAY]
MIN_BASKETS_FOR_MARKET_BASKET = 10
MIN_CUSTOMERS_FOR_SEGMENTATION = 10
MIN_REPEAT_CUSTOMERS_FOR_RFM = 3


@dataclass(frozen=True)
class DatasetStats:
    accepted_rows: int = 0
    distinct_dates: int = 0
    first_date: date | None = None
    last_date: date | None = None
    transactions: int = 0
    multi_item_transactions: int = 0
    products: int = 0
    categories: int = 0
    customers: int = 0
    repeat_customers: int = 0
    locations: int = 0
    # Why the sales history cannot be turned into a usable time series (long gaps,
    # too sparse, too short once grouped), or None when it can. Counting dates alone
    # misses these, so the series itself is checked.
    forecast_blocker: str | None = None
    anomaly_blocker: str | None = None

    @property
    def span_days(self) -> int:
        if self.first_date is None or self.last_date is None:
            return 0
        return (self.last_date - self.first_date).days + 1


def _series_blockers(db: Session, dataset: ResolvedDataset, distinct_dates: int) -> tuple[str | None, str | None]:
    """Run the same series checks the forecasting and anomaly services will run."""
    if distinct_dates < min(MIN_DATES_FOR_ANOMALIES, MIN_DATES_FOR_FORECASTING):
        return None, None  # the simpler "not enough dates" reason already applies to both
    daily = features.load_daily_sales(db, dataset)
    blockers: list[str | None] = []
    for service in (forecasting_service, anomaly_detection_service):
        try:
            service.prepare(daily)
            blockers.append(None)
        except features.InsufficientData as exc:
            blockers.append(exc.reason)
    return blockers[0], blockers[1]


def dataset_stats(db: Session, dataset: ResolvedDataset) -> DatasetStats:
    if not dataset.completed:
        return DatasetStats()
    where = owned_transactions(dataset)
    st = SalesTransaction
    row = db.execute(
        select(
            func.count(),
            func.count(distinct(st.sale_date)),
            func.min(st.sale_date),
            func.max(st.sale_date),
            func.count(distinct(st.transaction_ref)),
            func.count(distinct(st.product_id)),
            func.count(distinct(st.category)),
            func.count(distinct(st.customer_id)),
            func.count(distinct(st.location)),
        ).where(*where)
    ).one()

    baskets = (
        select(st.transaction_ref)
        .where(*where, st.transaction_ref.is_not(None), st.product_id.is_not(None))
        .group_by(st.transaction_ref)
        .having(func.count(distinct(st.product_id)) >= 2)
        .subquery()
    )
    repeaters = (
        select(st.customer_id)
        .where(*where, st.customer_id.is_not(None))
        .group_by(st.customer_id)
        .having(func.count(distinct(st.sale_date)) >= 2)
        .subquery()
    )
    forecast_blocker, anomaly_blocker = _series_blockers(db, dataset, row[1])
    return DatasetStats(
        forecast_blocker=forecast_blocker,
        anomaly_blocker=anomaly_blocker,
        accepted_rows=row[0],
        distinct_dates=row[1],
        first_date=row[2],
        last_date=row[3],
        transactions=row[4],
        products=row[5],
        categories=row[6],
        customers=row[7],
        locations=row[8],
        multi_item_transactions=db.scalar(select(func.count()).select_from(baskets)) or 0,
        repeat_customers=db.scalar(select(func.count()).select_from(repeaters)) or 0,
    )


Check = Callable[[DatasetStats], str | None]


def _at_least(attribute: str, minimum: int, message: str) -> Check:
    def check(stats: DatasetStats) -> str | None:
        value = getattr(stats, attribute)
        return None if value >= minimum else message.format(minimum=minimum, value=value)

    return check


def _unless(attribute: str) -> Check:
    """Fail with the reason stored on the stats, if there is one."""
    return lambda stats: getattr(stats, attribute)


@dataclass(frozen=True)
class CapabilityRule:
    key: str
    label: str
    description: str
    group: str  # descriptive | predictive | customer | basket
    requires: tuple[str, ...]
    checks: tuple[Check, ...] = ()


CAPABILITY_RULES: tuple[CapabilityRule, ...] = (
    CapabilityRule("revenue_analysis", "Revenue Analytics", "Totals, averages and growth of sales revenue.",
                   "descriptive", ("date", "sales_amount")),
    CapabilityRule("sales_trends", "Sales Trends", "Daily, weekly and monthly sales over time.", "descriptive",
                   ("date", "sales_amount"),
                   (_at_least("distinct_dates", MIN_DATES_FOR_TRENDS, "Needs sales on at least {minimum} different dates; this dataset has {value}."),)),
    CapabilityRule("forecasting", "Sales Forecasting", "Projected future sales from historical patterns.", "predictive",
                   ("date", "sales_amount"),
                   (_at_least("distinct_dates", MIN_DATES_FOR_FORECASTING, "Needs at least {minimum} dates with sales; this dataset has {value}."),
                    _unless("forecast_blocker"))),
    CapabilityRule("anomaly_detection", "Anomaly Detection", "Unusually high or low sales periods.", "predictive",
                   ("date", "sales_amount"),
                   (_at_least("distinct_dates", MIN_DATES_FOR_ANOMALIES, "Needs at least {minimum} dates with sales; this dataset has {value}."),
                    _unless("anomaly_blocker"))),
    CapabilityRule("product_analysis", "Product Analytics", "Best and worst sellers by revenue and volume.",
                   "descriptive", ("product", "sales_amount")),
    CapabilityRule("product_trends", "Product Trends", "How each product sells over time.", "descriptive",
                   ("product", "date", "sales_amount"),
                   (_at_least("distinct_dates", MIN_DATES_FOR_TRENDS, "Needs sales on at least {minimum} different dates; this dataset has {value}."),)),
    CapabilityRule("category_analysis", "Category Analytics", "Revenue and volume by category.", "descriptive",
                   ("category", "sales_amount")),
    CapabilityRule("market_basket", "Market Basket Analysis", "Products that are bought together.", "basket",
                   ("transaction_id", "product"),
                   (_at_least("multi_item_transactions", MIN_BASKETS_FOR_MARKET_BASKET,
                              "Needs at least {minimum} transactions containing two or more products; this dataset has {value}."),)),
    CapabilityRule("customer_analytics", "Customer Analytics", "Customer counts, spend and repeat purchases.",
                   "customer", ("customer_id", "sales_amount")),
    CapabilityRule("customer_segmentation", "Customer Segmentation", "Groups of customers with similar behaviour.",
                   "customer", ("customer_id", "date", "sales_amount"),
                   (_at_least("customers", MIN_CUSTOMERS_FOR_SEGMENTATION, "Needs at least {minimum} customers; this dataset has {value}."),)),
    CapabilityRule("rfm_analysis", "RFM Analysis", "Recency, frequency and monetary value per customer.", "customer",
                   ("customer_id", "date", "sales_amount"),
                   (_at_least("customers", MIN_CUSTOMERS_FOR_SEGMENTATION, "Needs at least {minimum} customers; this dataset has {value}."),
                    _at_least("repeat_customers", MIN_REPEAT_CUSTOMERS_FOR_RFM,
                              "Needs at least {minimum} customers who bought on more than one day; this dataset has {value}."))),
    CapabilityRule("discount_analysis", "Discount Analysis", "How discounts relate to sales.", "descriptive",
                   ("discount", "sales_amount")),
    CapabilityRule("location_analysis", "Location Analytics", "Sales by store, branch or region.", "descriptive",
                   ("location", "sales_amount")),
)  # fmt: skip


def evaluate(dataset: ResolvedDataset, stats: DatasetStats) -> list[dict[str, Any]]:
    results = []
    for rule in CAPABILITY_RULES:
        missing = [name for name in rule.requires if not dataset.has(name)]
        reason: str | None = None
        if missing:
            reason = dataset.missing_reason(missing)
        elif not dataset.completed or stats.accepted_rows == 0:
            reason = "No valid sales rows were found in this dataset."
        else:
            reason = next((message for check in rule.checks if (message := check(stats))), None)
        results.append(
            {
                "key": rule.key,
                "label": rule.label,
                "description": rule.description,
                "group": rule.group,
                "requires": list(rule.requires),
                "missing_fields": missing,
                "available": reason is None,
                "reason": reason,
            }
        )
    return results


def detected_fields(dataset: ResolvedDataset) -> list[dict[str, Any]]:
    return [
        {
            "field": name,
            "label": rule.label,
            "detected": dataset.has(name),
            "column": dataset.mapping.get(name, {}).get("column"),
            "method": dataset.mapping.get(name, {}).get("method", "none"),
            "confidence": dataset.mapping.get(name, {}).get("confidence", 0.0),
        }
        for name, rule in FIELD_RULES.items()
    ]
