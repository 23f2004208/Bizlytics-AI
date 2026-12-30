"""Descriptive analytics ("What happened?") computed from canonical sales records.

* Aggregation runs in SQL, always filtered by tenant + data source + processed import.
* Calendar bucketing beyond days (week/month) is done in Python on the daily SQL
  totals, so the same code is correct on SQLite and PostgreSQL.
* A metric whose inputs don't exist is returned as ``available: false`` with a
  reason — never estimated or invented.
* Money is rounded to 2 decimals at this boundary (SQLite sums floats).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from datetime import date, timedelta
from statistics import median
from typing import Any, Literal

from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session

from app.models import Customer, Product, SalesTransaction
from app.services.capability_service import owned_transactions
from app.services.dataset_service import ResolvedDataset

Granularity = Literal["day", "week", "month"]
MAX_TREND_POINTS = 1500
MIN_VALUES_FOR_DISTRIBUTION = 5

st = SalesTransaction


def money(value: float | None) -> float:
    return round(float(value or 0.0), 2)


def number(value: float | None) -> float:
    return round(float(value or 0.0), 4)


def unavailable(dataset: ResolvedDataset, *fields: str) -> dict[str, Any]:
    return {"available": False, "value": None, "reason": dataset.missing_reason(list(fields))}


def metric(value: float | int, **extra: Any) -> dict[str, Any]:
    return {"available": True, "value": value, "reason": None, **extra}


# --- Summary ----------------------------------------------------------------------------


def _revenue_between(db: Session, dataset: ResolvedDataset, start: date, end: date) -> float:
    return money(
        db.scalar(
            select(func.sum(st.sales_amount)).where(
                *owned_transactions(dataset), st.sale_date >= start, st.sale_date <= end
            )
        )
    )


def revenue_growth(db: Session, dataset: ResolvedDataset, first: date, last: date) -> dict[str, Any]:
    """Trailing window vs the window before it, ending at the last sale date."""
    span = (last - first).days + 1
    if span >= 60:
        window = 30
    elif span >= 14:
        window = 7
    else:
        return {
            "available": False,
            "value": None,
            "reason": f"Needs at least 14 days of sales history to compare periods; this dataset covers {span}.",
        }
    current_start = last - timedelta(days=window - 1)
    previous_end = current_start - timedelta(days=1)
    previous_start = previous_end - timedelta(days=window - 1)
    current = _revenue_between(db, dataset, current_start, last)
    previous = _revenue_between(db, dataset, previous_start, previous_end)
    base = {
        "window_days": window,
        "current_period": {"start": current_start.isoformat(), "end": last.isoformat(), "revenue": current},
        "previous_period": {"start": previous_start.isoformat(), "end": previous_end.isoformat(), "revenue": previous},
    }
    if previous <= 0:
        return {"available": False, "value": None, "reason": "No sales in the previous period to compare against.", **base}
    return metric(round((current - previous) / previous, 4), **base)


def summary(db: Session, dataset: ResolvedDataset) -> dict[str, Any]:
    where = owned_transactions(dataset)
    row = db.execute(
        select(
            func.sum(st.sales_amount),
            func.count(),
            func.count(distinct(st.transaction_ref)),
            func.sum(st.quantity),
            func.count(distinct(st.product_id)),
            func.count(distinct(st.customer_id)),
            func.min(st.sale_date),
            func.max(st.sale_date),
            func.count(distinct(st.sale_date)),
            func.sum(st.discount),
            func.count(distinct(st.category)),
            func.count(distinct(st.location)),
        ).where(*where)
    ).one()
    (revenue, records, transactions, quantity, products, customers, first, last, days,
     discount_total, categories, locations) = row  # fmt: skip
    revenue = money(revenue)
    has = dataset.has
    metrics: dict[str, Any] = {
        "total_revenue": metric(revenue),
        "sales_records": metric(records),
    }
    if has("transaction_id"):
        metrics["total_transactions"] = metric(transactions)
        metrics["average_transaction_value"] = (
            metric(money(revenue / transactions), basis="transaction") if transactions else
            {"available": False, "value": None, "reason": "No transactions with an ID were found."}
        )
    else:
        metrics["total_transactions"] = unavailable(dataset, "transaction_id")
        # Honest fallback: average per sales record, labelled as such.
        metrics["average_transaction_value"] = {
            **unavailable(dataset, "transaction_id"),
            "fallback": {"label": "Average per sales record", "value": money(revenue / records) if records else 0.0},
        }
    metrics["total_quantity"] = metric(number(quantity)) if has("quantity") else unavailable(dataset, "quantity")
    metrics["product_count"] = metric(products) if has("product") else unavailable(dataset, "product")
    metrics["category_count"] = metric(categories) if has("category") else unavailable(dataset, "category")
    metrics["customer_count"] = metric(customers) if has("customer_id") else unavailable(dataset, "customer_id")
    metrics["location_count"] = metric(locations) if has("location") else unavailable(dataset, "location")
    if has("discount"):
        kind = (dataset.profile.date_parsing or {}).get("discount_kind")
        metrics["total_discount"] = (
            metric(money(discount_total)) if kind == "amount" else
            {"available": False, "value": None, "reason": "Discounts are percentages, so they can't be summed."}
        )
    else:
        metrics["total_discount"] = unavailable(dataset, "discount")
    metrics["revenue_growth"] = (
        revenue_growth(db, dataset, first, last) if first and last else
        {"available": False, "value": None, "reason": "No dated sales were found."}
    )

    return {
        "date_range": {
            "start": first.isoformat() if first else None,
            "end": last.isoformat() if last else None,
            "days_with_sales": days,
            "span_days": (last - first).days + 1 if first and last else 0,
        },
        "currency": dataset.profile.currency,
        "metrics": metrics,
    }


# --- Trend ------------------------------------------------------------------------------


def _bucket(day: date, granularity: Granularity) -> date:
    if granularity == "week":
        return day - timedelta(days=day.weekday())  # ISO weeks start on Monday
    if granularity == "month":
        return day.replace(day=1)
    return day


def _next_bucket(start: date, granularity: Granularity) -> date:
    if granularity == "day":
        return start + timedelta(days=1)
    if granularity == "week":
        return start + timedelta(days=7)
    return date(start.year + start.month // 12, start.month % 12 + 1, 1)


def choose_granularity(first: date, last: date, requested: str) -> Granularity:
    span = (last - first).days + 1
    if requested in ("day", "week", "month"):
        chosen: Granularity = requested  # type: ignore[assignment]
    elif span <= 62:
        chosen = "day"
    elif span <= 730:
        chosen = "week"
    else:
        chosen = "month"
    # Keep charts readable: coarsen when a request would produce too many points.
    if chosen == "day" and span > MAX_TREND_POINTS:
        chosen = "week"
    if chosen == "week" and span / 7 > MAX_TREND_POINTS:
        chosen = "month"
    return chosen


def sales_trend(db: Session, dataset: ResolvedDataset, requested: str = "auto") -> dict[str, Any]:
    daily = db.execute(
        select(
            st.sale_date,
            func.sum(st.sales_amount),
            func.count(),
            func.count(distinct(st.transaction_ref)),
            func.sum(st.quantity),
        )
        .where(*owned_transactions(dataset))
        .group_by(st.sale_date)
        .order_by(st.sale_date)
    ).all()
    if not daily:
        return {"granularity": "day", "points": [], "has_transactions": False, "has_quantity": False}

    granularity = choose_granularity(daily[0][0], daily[-1][0], requested)
    buckets: OrderedDict[date, dict[str, float]] = OrderedDict()
    cursor, end = _bucket(daily[0][0], granularity), _bucket(daily[-1][0], granularity)
    while cursor <= end:  # contiguous periods; a period with no recorded sales shows 0
        buckets[cursor] = {"revenue": 0.0, "records": 0, "transactions": 0, "quantity": 0.0}
        cursor = _next_bucket(cursor, granularity)
    for day, revenue, records, transactions, quantity in daily:
        bucket = buckets[_bucket(day, granularity)]
        bucket["revenue"] += revenue or 0.0
        bucket["records"] += records
        bucket["transactions"] += transactions
        bucket["quantity"] += quantity or 0.0

    has_transactions, has_quantity = dataset.has("transaction_id"), dataset.has("quantity")
    return {
        "granularity": granularity,
        "has_transactions": has_transactions,
        "has_quantity": has_quantity,
        "points": [
            {
                "period": start.isoformat(),
                "revenue": money(values["revenue"]),
                "records": int(values["records"]),
                "transactions": int(values["transactions"]) if has_transactions else None,
                "quantity": number(values["quantity"]) if has_quantity else None,
            }
            for start, values in buckets.items()
        ],
    }


# --- Breakdowns ---------------------------------------------------------------------------


def _breakdown(rows: list[Any], total_revenue: float, limit: int, *, has_quantity: bool) -> dict[str, Any]:
    items = [
        {
            "name": name,
            "revenue": money(revenue),
            "share": round((revenue or 0.0) / total_revenue, 4) if total_revenue else 0.0,
            "quantity": number(quantity) if has_quantity else None,
            "records": records,
        }
        for name, revenue, quantity, records in rows
    ]
    top, rest = items[:limit], items[limit:]
    others = (
        {
            "count": len(rest),
            "revenue": money(sum(item["revenue"] for item in rest)),
            "share": round(sum(item["share"] for item in rest), 4),
        }
        if rest
        else None
    )
    return {"available": True, "reason": None, "total": len(items), "items": top, "others": others}


def _total_revenue(db: Session, dataset: ResolvedDataset) -> float:
    return float(db.scalar(select(func.sum(st.sales_amount)).where(*owned_transactions(dataset))) or 0.0)


def products(db: Session, dataset: ResolvedDataset, limit: int = 10) -> dict[str, Any]:
    if not dataset.has("product"):
        return {**unavailable(dataset, "product"), "items": []}
    rows = db.execute(
        select(Product.name, func.sum(st.sales_amount), func.sum(st.quantity), func.count())
        .join(Product, Product.id == st.product_id)
        .where(*owned_transactions(dataset), Product.business_id == dataset.data_source.business_id)
        .group_by(Product.id, Product.name)
        .order_by(func.sum(st.sales_amount).desc(), Product.name)
    ).all()
    result = _breakdown(rows, _total_revenue(db, dataset), limit, has_quantity=dataset.has("quantity"))
    result["unassigned_revenue"] = money(
        db.scalar(select(func.sum(st.sales_amount)).where(*owned_transactions(dataset), st.product_id.is_(None)))
    )
    return result


def _text_breakdown(db: Session, dataset: ResolvedDataset, column: Any, field_name: str, limit: int) -> dict[str, Any]:
    if not dataset.has(field_name):
        return {**unavailable(dataset, field_name), "items": []}
    rows = db.execute(
        select(column, func.sum(st.sales_amount), func.sum(st.quantity), func.count())
        .where(*owned_transactions(dataset), column.is_not(None))
        .group_by(column)
        .order_by(func.sum(st.sales_amount).desc(), column)
    ).all()
    result = _breakdown(rows, _total_revenue(db, dataset), limit, has_quantity=dataset.has("quantity"))
    result["unassigned_revenue"] = money(
        db.scalar(select(func.sum(st.sales_amount)).where(*owned_transactions(dataset), column.is_(None)))
    )
    return result


def categories(db: Session, dataset: ResolvedDataset, limit: int = 10) -> dict[str, Any]:
    return _text_breakdown(db, dataset, st.category, "category", limit)


def locations(db: Session, dataset: ResolvedDataset, limit: int = 10) -> dict[str, Any]:
    return _text_breakdown(db, dataset, st.location, "location", limit)


def customers(db: Session, dataset: ResolvedDataset, limit: int = 10) -> dict[str, Any]:
    if not dataset.has("customer_id"):
        return {**unavailable(dataset, "customer_id"), "items": []}
    rows = db.execute(
        select(Customer.external_id, func.sum(st.sales_amount), func.sum(st.quantity), func.count())
        .join(Customer, Customer.id == st.customer_id)
        .where(*owned_transactions(dataset), Customer.business_id == dataset.data_source.business_id)
        .group_by(Customer.id, Customer.external_id)
        .order_by(func.sum(st.sales_amount).desc(), Customer.external_id)
    ).all()
    return _breakdown(rows, _total_revenue(db, dataset), limit, has_quantity=dataset.has("quantity"))


# --- Distribution -------------------------------------------------------------------------


def _nice_step(raw: float) -> float:
    """Round a bin width up to 1, 2 or 5 x 10^k."""
    if raw <= 0:
        return 1.0
    exponent = math.floor(math.log10(raw))
    fraction = raw / 10**exponent
    nice = 1 if fraction <= 1 else 2 if fraction <= 2 else 5 if fraction <= 5 else 10
    return nice * 10**exponent


def distribution(db: Session, dataset: ResolvedDataset) -> dict[str, Any]:
    """Histogram of sale values: per transaction when IDs exist, otherwise per record."""
    where = owned_transactions(dataset)
    if dataset.has("transaction_id"):
        basis = "transaction"
        values = [
            float(v)
            for v in db.scalars(
                select(func.sum(st.sales_amount)).where(*where, st.transaction_ref.is_not(None)).group_by(st.transaction_ref)
            )
        ]
    else:
        basis = "record"
        values = [float(v) for v in db.scalars(select(st.sales_amount).where(*where))]
    if len(values) < MIN_VALUES_FOR_DISTRIBUTION:
        return {
            "available": False,
            "reason": f"Needs at least {MIN_VALUES_FOR_DISTRIBUTION} sales to show a distribution.",
            "basis": basis,
            "bins": [],
        }
    low, high = min(values), max(values)
    bin_count = max(1, min(12, math.ceil(math.sqrt(len(values)))))
    step = _nice_step((high - low) / bin_count) if high > low else 1.0
    start = math.floor(low / step) * step
    edges_count = max(1, math.ceil((high - start) / step + 1e-9)) if high > low else 1
    counts = [0] * edges_count
    for value in values:
        index = min(int((value - start) // step), edges_count - 1)
        counts[index] += 1
    return {
        "available": True,
        "reason": None,
        "basis": basis,
        "count": len(values),
        "min": money(low),
        "max": money(high),
        "mean": money(sum(values) / len(values)),
        "median": money(median(values)),
        "bins": [
            {"start": money(start + i * step), "end": money(start + (i + 1) * step), "count": count}
            for i, count in enumerate(counts)
        ],
    }
