"""Product analytics: revenue, sales, contribution, ranking, growth and trend per product.

This is sales analytics only — how products sell — and deliberately says nothing
about stock, reordering or suppliers.

* **Revenue / sales / contribution / ranking** — totals per product, each product's
  share of all revenue, the running (cumulative) share, and its rank by revenue.
* **Growth** — the most recent window against the window before it, using the same
  windows as the dashboard (30 days when there are 60+ days of history, 7 days when
  there are 14+). Unavailable for shorter histories or when the earlier window had no
  sales to compare with.
* **Trend** — a Mann-Kendall test on the product's revenue per week (per day for
  short histories): "rising" or "falling" only when the trend is statistically
  significant at 5%, otherwise "no clear trend". The test is distribution-free.
* **Product-level forecasting** — each product is checked against the same history
  requirements as the overall forecast; those that pass can be forecast on demand.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from app.services import feature_engineering_service as features
from app.services import forecasting_service
from app.services.feature_engineering_service import InsufficientData

DEFAULT_LIMIT = 20
MAX_LIMIT = 100
TREND_ALPHA = 0.05
MIN_WEEKS_FOR_TREND = 8
MIN_DAYS_FOR_TREND = 14
# Most recent buckets returned per product for its mini trend chart.
SERIES_POINTS = 26


@dataclass
class ProductOutcome:
    model_key: str
    model_name: str
    selection_reason: str
    parameters: dict[str, Any]
    metrics: dict[str, Any]
    result: dict[str, Any]


def growth_windows(first: date, last: date) -> tuple[dict[str, Any] | None, str | None]:
    """(window definition, None) or (None, why growth cannot be measured)."""
    span = (last - first).days + 1
    if span >= 60:
        days = 30
    elif span >= 14:
        days = 7
    else:
        return None, f"Needs at least 14 days of sales history to compare periods; this dataset covers {span}."
    current_start = last - timedelta(days=days - 1)
    previous_end = current_start - timedelta(days=1)
    previous_start = previous_end - timedelta(days=days - 1)
    return {
        "days": days,
        "current": {"start": current_start.isoformat(), "end": last.isoformat()},
        "previous": {"start": previous_start.isoformat(), "end": previous_end.isoformat()},
    }, None


def _between(daily: pd.Series, start: str, end: str) -> float:
    return float(daily.loc[pd.Timestamp(start) : pd.Timestamp(end)].sum())


def product_growth(daily: pd.Series, window: dict[str, Any] | None, unavailable_reason: str | None) -> dict[str, Any]:
    if window is None:
        return {"available": False, "value": None, "current": None, "previous": None, "reason": unavailable_reason}
    current = _between(daily, window["current"]["start"], window["current"]["end"])
    previous = _between(daily, window["previous"]["start"], window["previous"]["end"])
    base = {"current": round(current, 2), "previous": round(previous, 2)}
    if previous <= 0:
        reason = (
            "No sales in the earlier period to compare with (new or returning product)."
            if current > 0
            else "No sales in either period."
        )
        return {"available": False, "value": None, "reason": reason, **base}
    return {"available": True, "value": round((current - previous) / previous, 4), "reason": None, **base}


def trend_buckets(first: date, last: date) -> tuple[str | None, pd.DatetimeIndex | None, str | None]:
    """The calendar buckets used for trend tests: complete weeks, or days for short histories."""
    span = (last - first).days + 1
    start, end = pd.Timestamp(first), pd.Timestamp(last)
    week_start = start + pd.Timedelta(days=(7 - start.weekday()) % 7)
    week_end = end - pd.Timedelta(days=(end.weekday() + 1) % 7)
    weeks = ((week_end - week_start).days + 1) // 7 if week_end > week_start else 0
    if weeks >= MIN_WEEKS_FOR_TREND:
        return "week", pd.date_range(week_start, week_end, freq="D"), None
    if span >= MIN_DAYS_FOR_TREND:
        return "day", pd.date_range(start, end, freq="D"), None
    return None, None, f"Needs at least {MIN_DAYS_FOR_TREND} days of history; this dataset covers {span}."


def product_trend(daily: pd.Series, bucket: str | None, calendar: pd.DatetimeIndex | None, reason: str | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:  # fmt: skip
    """(trend verdict, recent revenue per bucket)."""
    if bucket is None or calendar is None:
        return {"direction": "unknown", "tau": None, "p_value": None, "reason": reason}, []
    filled = daily.reindex(calendar, fill_value=0.0)
    series = filled.resample("W-MON", label="left", closed="left").sum() if bucket == "week" else filled
    tau, p_value = features.trend_test(series.to_numpy(dtype="float64"))
    direction = "steady"
    if p_value < TREND_ALPHA:
        direction = "rising" if tau > 0 else "falling"
    points = [
        {"period": timestamp.date().isoformat(), "revenue": round(float(value), 2)}
        for timestamp, value in series.iloc[-SERIES_POINTS:].items()
    ]
    return {"direction": direction, "tau": round(tau, 3), "p_value": round(p_value, 4), "reason": None}, points


def forecast_readiness(daily: pd.Series) -> dict[str, Any]:
    try:
        prepared = forecasting_service.prepare(daily)
    except InsufficientData as exc:
        return {"available": False, "frequency": None, "reason": exc.reason}
    return {"available": True, "frequency": prepared.frequency, "reason": None}


def run(
    sales: pd.DataFrame,
    names: dict[int, dict[str, Any]],
    *,
    total_revenue: float,
    has_quantity: bool,
    limit: int = DEFAULT_LIMIT,
) -> ProductOutcome:
    """Rank every product and describe the top ``limit``.

    ``sales`` has one row per (product_id, date) with revenue, quantity and records;
    ``total_revenue`` is the dataset's revenue including sales with no product.
    """
    if sales.empty:
        raise InsufficientData("No sales with a product were found.")
    first, last = sales["date"].min().date(), sales["date"].max().date()
    totals = sales.groupby("product_id").agg(
        revenue=("revenue", "sum"),
        quantity=("quantity", "sum"),
        records=("records", "sum"),
        active_days=("date", "nunique"),
        first_sale=("date", "min"),
        last_sale=("date", "max"),
    )
    totals["name"] = [names.get(int(product_id), {}).get("name", f"Product {product_id}") for product_id in totals.index]
    totals = totals.sort_values(["revenue", "name"], ascending=[False, True])
    product_revenue = float(totals["revenue"].sum())
    denominator = total_revenue if total_revenue > 0 else product_revenue

    window, growth_reason = growth_windows(first, last)
    bucket, calendar, trend_reason = trend_buckets(first, last)
    by_product = {int(product_id): group.set_index("date")["revenue"].sort_index() for product_id, group in sales.groupby("product_id")}

    products: list[dict[str, Any]] = []
    cumulative = 0.0
    for rank, (product_id, row) in enumerate(totals.iterrows(), start=1):
        revenue = float(row["revenue"])
        cumulative += revenue
        if rank > limit:
            continue
        daily = by_product[int(product_id)]
        trend, series = product_trend(daily, bucket, calendar, trend_reason)
        quantity = float(row["quantity"]) if has_quantity else None
        products.append(
            {
                "product_id": int(product_id),
                "name": row["name"],
                "category": names.get(int(product_id), {}).get("category"),
                "rank": rank,
                "revenue": round(revenue, 2),
                "share": round(revenue / denominator, 4) if denominator > 0 else None,
                "cumulative_share": round(cumulative / denominator, 4) if denominator > 0 else None,
                "quantity": None if quantity is None else round(quantity, 4),
                "average_price": round(revenue / quantity, 2) if quantity else None,
                "records": int(row["records"]),
                "active_days": int(row["active_days"]),
                "first_sale": row["first_sale"].date().isoformat(),
                "last_sale": row["last_sale"].date().isoformat(),
                "growth": product_growth(daily, window, growth_reason),
                "trend": trend,
                "series": series,
                "forecast": forecast_readiness(daily),
            }
        )

    measured = [product for product in products if product["growth"]["available"]]
    change = lambda product: product["growth"]["current"] - product["growth"]["previous"]  # noqa: E731
    gainer = max(measured, key=change, default=None)
    decliner = min(measured, key=change, default=None)
    highlights = {
        "top_seller": {"name": products[0]["name"], "share": products[0]["share"]} if products else None,
        "biggest_gain": (
            {"name": gainer["name"], "change": round(change(gainer), 2), "growth": gainer["growth"]["value"]}
            if gainer and change(gainer) > 0 else None
        ),
        "biggest_decline": (
            {"name": decliner["name"], "change": round(change(decliner), 2), "growth": decliner["growth"]["value"]}
            if decliner and change(decliner) < 0 else None
        ),
    }  # fmt: skip

    notes: list[str] = []
    unassigned = round(max(total_revenue - product_revenue, 0.0), 2)
    if unassigned > 0:
        notes.append("Some sales have no product; they count towards total revenue but not towards any product.")
    if len(totals) > len(products):
        notes.append(f"Showing the top {len(products)} of {len(totals)} products by revenue; ranks cover all products.")
    if trend_reason:
        notes.append(f"Trends are not shown. {trend_reason}")

    return ProductOutcome(
        model_key="descriptive",
        model_name="Sales aggregation with a Mann-Kendall trend test",
        selection_reason=(
            "Product revenue, contribution and ranking are exact totals of the sales records, so no predictive "
            "model is needed. Trends are tested with the Mann-Kendall test, which makes no assumption about how "
            "sales are distributed."
        ),
        parameters={
            "growth_window_days": window["days"] if window else None,
            "trend_bucket": bucket,
            "trend_significance": TREND_ALPHA,
            "limit": limit,
        },
        metrics={
            "products": int(len(totals)),
            "products_shown": len(products),
            "rising": sum(1 for product in products if product["trend"]["direction"] == "rising"),
            "falling": sum(1 for product in products if product["trend"]["direction"] == "falling"),
            "forecastable": sum(1 for product in products if product["forecast"]["available"]),
        },
        result={
            "total_products": int(len(totals)),
            "total_revenue": round(float(total_revenue), 2),
            "unassigned_revenue": unassigned,
            "has_quantity": has_quantity,
            "date_range": {"start": first.isoformat(), "end": last.isoformat()},
            "growth_window": window,
            "growth_unavailable_reason": growth_reason,
            "trend_bucket": bucket,
            "products": products,
            "highlights": highlights,
            "notes": notes,
        },
    )
