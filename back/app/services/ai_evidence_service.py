"""The structured AI input: what the application has computed about one dataset.

    processed data + descriptive analytics + detected trends + ML results
        (forecast, anomalies, products, baskets, segments) + dataset capabilities

A language model never sees the sales records, the database or the sheet. It sees
*evidence*: a list of facts, each a plain sentence stating numbers that an analysis
already computed, with an id, the analysis it came from, and whether that analysis
is available for this dataset at all. Insights and answers must cite these facts,
and every number or name they use is checked against them (``ai_grounding``).

Nothing here estimates anything. A fact exists only when its analysis ran; when an
analysis cannot run for this dataset, the evidence says so and carries the reason,
so the absence of customer data is itself something the AI is told.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy.orm import Session

from app.models import MLAnalysis, MLResult, MLStatus
from app.services import capability_service, dashboard_service, ml_service, product_analysis_service
from app.services import feature_engineering_service as features
from app.services.ai_grounding import EXTREME_DECLINE, EXTREME_GAIN, EXTREME_TOP
from app.services.dataset_service import ResolvedDataset
from app.services.quality_service import health_label

# 2: facts say which extreme they establish ("extreme"); evidence stored before that simply lacks the key.
EVIDENCE_VERSION = 2
MAX_RANKED = 3
MAX_ANOMALIES = 5
MAX_SEGMENTS = 4

DASHBOARD = "Dashboard analytics"
TREND = "Sales trend analysis"
QUALITY = "Data quality report"
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December")  # fmt: skip
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# ML module -> (evidence topic, the stored result that feeds it, what its absence is called).
MODULE_TOPICS: dict[MLAnalysis, tuple[str, str, str]] = {
    MLAnalysis.FORECAST: ("forecast", ml_service.OVERALL, "A sales forecast"),
    MLAnalysis.ANOMALIES: ("anomalies", "method:auto", "Anomaly detection"),
    MLAnalysis.PRODUCTS: ("products", ml_service.OVERALL, "Product analytics"),
    MLAnalysis.MARKET_BASKET: ("basket", ml_service.OVERALL, "Market basket analysis"),
    MLAnalysis.CUSTOMER_SEGMENTATION: ("customers", ml_service.OVERALL, "Customer segmentation"),
}


# --- Wording helpers: one way to write a number, so it can be checked later -------------------


def money(value: float | int | None, currency: str | None) -> str:
    text = f"{float(value or 0.0):,.2f}"
    return f"{currency} {text}" if currency else text


def percent(ratio: float | None) -> str:
    """'14.2%', '30%' — one decimal, no trailing zero. The sign is stated in words by the caller."""
    text = f"{abs(float(ratio or 0.0)) * 100:.1f}"
    return f"{text.rstrip('0').rstrip('.')}%"


def day(value: date | str) -> str:
    """'17 August 2026' — unambiguous whatever the reader's locale."""
    parsed = date.fromisoformat(value) if isinstance(value, str) else value
    return f"{parsed.day} {MONTH_NAMES[parsed.month - 1]} {parsed.year}"


def count(number: int, singular: str, plural: str | None = None) -> str:
    return f"{number:,} {singular if number == 1 else (plural or singular + 's')}"


def p_value(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def direction(change: float) -> str:
    return "higher" if change > 0 else "lower"


def fact(
    fact_id: str,
    topic: str,
    statement: str,
    source: str,
    *,
    values: dict[str, Any] | None = None,
    entities: list[str] | None = None,
    available: bool = True,
    extreme: str | None = None,
    conditional: list[float] | None = None,
) -> dict[str, Any]:
    """One fact.

    ``extreme`` says that it establishes its entity as a first place of some kind (``ai_grounding.EXTREME_*``):
    only then may a text call that entity the top, the best, the biggest… ``conditional`` lists percentages the
    statement gives only under a condition ("when a transaction includes Bread, … 79% of the time"), which a text
    may not restate as if they held for every transaction.
    """
    return {
        "id": fact_id,
        "topic": topic,
        "statement": statement,
        "source": source,
        "values": ml_service.jsonable(values or {}),
        "entities": entities or [],
        "available": available,
        "extreme": extreme,
        "conditional": conditional or [],
    }


# --- Descriptive analytics ----------------------------------------------------------------------


def _sales_facts(db: Session, dataset: ResolvedDataset, summary: dict[str, Any]) -> list[dict[str, Any]]:
    metrics, currency, span = summary["metrics"], summary["currency"], summary["date_range"]
    if not span["start"]:
        return []
    revenue, records = metrics["total_revenue"]["value"], metrics["sales_records"]["value"]
    transactions = metrics["total_transactions"]
    in_transactions = f" in {count(transactions['value'], 'transaction')}" if transactions["available"] else ""
    facts = [
        fact(
            "sales.total",
            "sales",
            f"Total revenue is {money(revenue, currency)} from {count(records, 'sales record')}{in_transactions} "
            f"between {day(span['start'])} and {day(span['end'])} ({count(span['days_with_sales'], 'day')} with sales).",
            DASHBOARD,
            values={"revenue": revenue, "records": records, "start": span["start"], "end": span["end"],
                    "transactions": transactions["value"] if transactions["available"] else None},
        )  # fmt: skip
    ]
    average = metrics["average_transaction_value"]
    if average["available"]:
        facts.append(
            fact("sales.average", "sales", f"The average transaction is worth {money(average['value'], currency)}.",
                 DASHBOARD, values={"average_transaction_value": average["value"]})  # fmt: skip
        )

    growth = metrics["revenue_growth"]
    if growth["available"]:
        current, previous, window = growth["current_period"], growth["previous_period"], growth["window_days"]
        change = growth["value"]
        compared = "the same as" if change == 0 else f"{percent(change)} {direction(change)} than"
        facts.append(
            fact(
                "sales.growth",
                "sales",
                f"Revenue in the last {window} days ({day(current['start'])} to {day(current['end'])}) was "
                f"{money(current['revenue'], currency)}, {compared} the {window} days before "
                f"({money(previous['revenue'], currency)}).",
                DASHBOARD,
                values={"window_days": window, "current": current["revenue"], "previous": previous["revenue"],
                        "change": change, "current_start": current["start"], "current_end": current["end"]},
            )  # fmt: skip
        )
    else:
        facts.append(
            fact("sales.growth", "sales", f"Revenue growth cannot be measured. {growth['reason']}", DASHBOARD,
                 available=False)  # fmt: skip
        )

    first, last = date.fromisoformat(span["start"]), date.fromisoformat(span["end"])
    bucket, calendar, reason = product_analysis_service.trend_buckets(first, last)
    if bucket is not None and calendar is not None:
        trend, _ = product_analysis_service.product_trend(features.load_daily_sales(db, dataset), bucket, calendar, reason)
        periods = len(calendar) // 7 if bucket == "week" else len(calendar)
        over = f"over {count(periods, bucket)} (Mann-Kendall test, {p_value(trend['p_value'])})"
        if trend["direction"] in ("rising", "falling"):
            way = "upward" if trend["direction"] == "rising" else "downward"
            statement = f"Revenue per {bucket} shows a statistically significant {way} trend {over}."
        else:
            statement = f"Revenue per {bucket} shows no statistically significant upward or downward trend {over}."
        facts.append(
            fact("sales.trend", "sales", statement, TREND,
                 values={"direction": trend["direction"], "p_value": trend["p_value"], "periods": periods, "bucket": bucket})  # fmt: skip
        )
    return facts


def _ranked_facts(result: dict[str, Any], kind: str, currency: str | None) -> list[dict[str, Any]]:
    """Top categories or locations from a dashboard breakdown."""
    if not result.get("available"):
        return []
    return [
        fact(
            f"{kind}.{rank}",
            kind,
            f"{item['name']} is the #{rank} {kind} with {money(item['revenue'], currency)} "
            f"({percent(item['share'])} of revenue).",
            DASHBOARD,
            values={"name": item["name"], "revenue": item["revenue"], "share": item["share"], "rank": rank},
            entities=[item["name"]],
            extreme=EXTREME_TOP if rank == 1 else None,
        )
        for rank, item in enumerate(result["items"][:MAX_RANKED], start=1)
    ]


def _quality_fact(dataset: ResolvedDataset) -> dict[str, Any]:
    report = dataset.report
    return fact(
        "quality.summary",
        "quality",
        f"{report.rows_accepted:,} of {count(report.rows_received, 'sheet row')} are valid sales records; "
        f"{report.rows_rejected:,} were set aside ({count(report.duplicate_rows, 'duplicate')}, "
        f"{report.invalid_records:,} invalid). The data quality score is {report.health_score} out of 100 "
        f"({health_label(report.health_score)}).",
        QUALITY,
        values={"rows_received": report.rows_received, "rows_accepted": report.rows_accepted,
                "rows_rejected": report.rows_rejected, "duplicate_rows": report.duplicate_rows,
                "invalid_records": report.invalid_records, "health_score": report.health_score},
    )  # fmt: skip


# --- ML results ---------------------------------------------------------------------------------


def periods(number: int, frequency: str) -> str:
    """'7 days', '1 week'."""
    return features.plural(number, frequency)


def _forecast_facts(row: MLResult, currency: str | None) -> list[dict[str, Any]]:
    result, metrics = row.result or {}, row.metrics or {}
    points, frequency, horizon = result["forecast"], result["frequency"], result["horizon"]
    source = f"Sales forecast ({row.model_name})"
    first, last = points[0]["period"], points[-1]["period"]
    when = f"{day(first)} to {day(last)}" if frequency == "day" else f"{frequency}s starting {day(first)} to {day(last)}"
    total, previous = result["total_forecast"], result["previous_total"]
    compared = ""
    if previous > 0:
        change = (total - previous) / previous
        compared = " (the same)" if round(change, 4) == 0 else f" ({percent(change)} {direction(change)})"
    facts = [
        fact(
            "forecast.total",
            "forecast",
            f"The forecast for the next {periods(horizon, frequency)} ({when}) totals {money(total, currency)}, "
            f"compared with {money(previous, currency)} in the most recent {periods(horizon, frequency)}{compared}.",
            source,
            values={"total_forecast": total, "previous_total": previous, "horizon": horizon, "frequency": frequency,
                    "start": first, "end": last},
        )  # fmt: skip
    ]
    if result.get("interval_level"):
        level = int(round(result["interval_level"] * 100))
        low, high = min(p["value"] for p in points), max(p["value"] for p in points)
        each = (
            f"The forecast for each {frequency} is {money(low, currency)}"
            if low == high
            else f"The forecast for a single {frequency} ranges from {money(low, currency)} to {money(high, currency)}"
        )
        facts.append(
            fact(
                "forecast.range",
                "forecast",
                f"{each}; the {level}% prediction intervals run from "
                f"{money(min(p['lower'] for p in points), currency)} to {money(max(p['upper'] for p in points), currency)}.",
                source,
                values={"interval_level": result["interval_level"]},
            )
        )
    evaluation = result.get("evaluation")
    if evaluation:
        relative = ""
        if metrics.get("mape") is not None:
            relative = f", or {percent(metrics['mape'])} of sales on average (MAPE)"
        elif metrics.get("wape") is not None:
            relative = f", or {percent(metrics['wape'])} of total sales (WAPE)"
        statement = (
            f"The forecast uses the model {row.model_name}. Tested on the last "
            f"{periods(evaluation['test_periods'], frequency)} of history, which it had not seen, its typical error "
            f"was {money(metrics.get('mae'), currency)} per {frequency} (MAE){relative}."
        )
    else:
        statement = f"The forecast uses the model {row.model_name}. {row.selection_reason}"
    facts.append(fact("forecast.accuracy", "forecast", statement, source, values={"mae": metrics.get("mae")}))
    return facts


def _anomaly_facts(row: MLResult, currency: str | None) -> list[dict[str, Any]]:
    result = row.result or {}
    summary, frequency, method = result["summary"], result["frequency"], result["method"]["label"]
    source = f"Anomaly detection ({method})"
    history = f"in {periods(summary['periods'], frequency)} of sales history using {method}"
    if summary["anomalies"] == 0:
        return [fact("anomaly.summary", "anomalies", f"No unusual {frequency}s were found {history}.", source,
                     values={**summary, "frequency": frequency})]  # fmt: skip
    facts = [
        fact(
            "anomaly.summary",
            "anomalies",
            f"{count(summary['anomalies'], f'unusual {frequency}')} {'was' if summary['anomalies'] == 1 else 'were'} "
            f"found {history}: {count(summary['spikes'], 'spike')} and {count(summary['drops'], 'drop')}.",
            source,
            values={**summary, "frequency": frequency},
        )
    ]
    # The stored list is most recent first; a stable sort keeps that order within each severity.
    ranked = sorted(result["anomalies"], key=lambda a: SEVERITY_ORDER[a["severity"]])
    for number, anomaly in enumerate(ranked[:MAX_ANOMALIES], start=1):
        when = f"On {day(anomaly['period'])}" if frequency == "day" else f"In the {frequency} starting {day(anomaly['period'])}"
        change, explanation = anomaly["difference_pct"], anomaly["explanation"]
        # Most explanations already give the difference as a percentage; say it here only when they don't.
        versus = "" if change is None or "%" in explanation else f" ({percent(change)} {direction(change)})"
        facts.append(
            fact(
                f"anomaly.{number}",
                "anomalies",
                f"{when}, sales were {money(anomaly['actual'], currency)} against an expected "
                f"{money(anomaly['expected'], currency)}{versus}: a {anomaly['severity']}-severity {anomaly['direction']}. "
                f"{explanation}".strip(),
                source,
                values={"period": anomaly["period"], "actual": anomaly["actual"], "expected": anomaly["expected"],
                        "severity": anomaly["severity"], "direction": anomaly["direction"], "frequency": frequency},
            )  # fmt: skip
        )
    return facts


def _product_facts(row: MLResult, currency: str | None) -> list[dict[str, Any]]:
    result = row.result or {}
    products, source = result["products"], "Product analytics"
    facts = [
        fact(
            f"product.top.{product['rank']}",
            "products",
            f"{product['name']} is the #{product['rank']} product by revenue with {money(product['revenue'], currency)}"
            + (f" ({percent(product['share'])} of total revenue)." if product["share"] is not None else "."),
            source,
            values={"name": product["name"], "revenue": product["revenue"], "share": product["share"]},
            entities=[product["name"]],
            extreme=EXTREME_TOP if product["rank"] == 1 else None,
        )
        for product in products[:MAX_RANKED]
    ]
    if result["total_products"] > MAX_RANKED and len(products) >= MAX_RANKED and products[MAX_RANKED - 1]["cumulative_share"] is not None:
        facts.append(
            fact(
                "product.concentration",
                "products",
                f"The top {MAX_RANKED} products together account for {percent(products[MAX_RANKED - 1]['cumulative_share'])} "
                f"of revenue; the dataset has {count(result['total_products'], 'product')}.",
                source,
                # No entities: the statement names no product, so it must not vouch for any product's name.
                values={"cumulative_share": products[MAX_RANKED - 1]["cumulative_share"], "products": result["total_products"]},
            )
        )
    by_name = {product["name"]: product for product in products}
    window = result.get("growth_window")
    for key, verb, way in (("biggest_gain", "grew", "higher"), ("biggest_decline", "fell", "lower")):
        highlight = (result.get("highlights") or {}).get(key)
        product = by_name.get(highlight["name"]) if highlight else None
        if not highlight or not product or not window or highlight.get("growth") is None:
            continue
        growth = product["growth"]
        facts.append(
            fact(
                "product.gain" if key == "biggest_gain" else "product.decline",
                "products",
                f"{product['name']} {verb} the most: {money(growth['current'], currency)} in the last {window['days']} days "
                f"({day(window['current']['start'])} to {day(window['current']['end'])}) against "
                f"{money(growth['previous'], currency)} in the {window['days']} days before ({percent(growth['value'])} {way}).",
                source,
                values={"name": product["name"], "current": growth["current"], "previous": growth["previous"],
                        "growth": growth["value"], "window_days": window["days"]},
                entities=[product["name"]],
                extreme=EXTREME_GAIN if key == "biggest_gain" else EXTREME_DECLINE,
            )  # fmt: skip
        )
    bucket = result.get("trend_bucket")
    for way, label in (("rising", "upward"), ("falling", "downward")):
        trending = [product for product in products if product["trend"]["direction"] == way][:MAX_RANKED]
        for number, product in enumerate(trending, start=1):
            facts.append(
                fact(
                    f"product.{way}.{number}",
                    "products",
                    f"{product['name']}: revenue per {bucket} shows a statistically significant {label} trend "
                    f"(Mann-Kendall test, {p_value(product['trend']['p_value'])}).",
                    source,
                    values={"name": product["name"], "direction": way, "p_value": product["trend"]["p_value"]},
                    entities=[product["name"]],
                )
            )
    return facts


def _basket_facts(row: MLResult) -> list[dict[str, Any]]:
    result = row.result or {}
    source = f"Market basket analysis ({row.model_name})"
    facts = [
        fact(
            "basket.summary",
            "basket",
            f"{result['multi_item_transactions']:,} of {count(result['transactions'], 'transaction')} contain two or more "
            f"products; the average transaction has {result['average_basket_size']:.2f} products.",
            source,
            values={"transactions": result["transactions"], "multi_item_transactions": result["multi_item_transactions"]},
        )
    ]
    seen: set[frozenset[str]] = set()
    for rule in result["rules"]:
        pair = frozenset(rule["antecedents"]) | frozenset(rule["consequents"])
        if pair in seen:  # A -> B and B -> A describe the same pair
            continue
        seen.add(pair)
        facts.append(
            fact(
                f"basket.rule.{len(seen)}",
                "basket",
                rule["explanation"],
                source,
                values={"antecedents": rule["antecedents"], "consequents": rule["consequents"],
                        "support": rule["support"], "confidence": rule["confidence"], "lift": rule["lift"]},
                entities=[*rule["antecedents"], *rule["consequents"]],
                # The confidence holds only for transactions that include the first product, and the explanation
                # prints it as a whole percentage ("79% of the time").
                conditional=[float(f"{rule['confidence'] * 100:.0f}")],
            )  # fmt: skip
        )
        if len(seen) == MAX_RANKED:
            break
    if not seen:
        facts.append(
            fact("basket.none", "basket",
                 "No product pair is bought together reliably more often than chance in this dataset.", source)  # fmt: skip
        )
    return facts


def _customer_facts(row: MLResult, currency: str | None) -> list[dict[str, Any]]:
    result = row.result or {}
    rfm, source = result["rfm"], f"Customer segmentation ({row.model_name})"
    facts = [
        fact(
            "customer.overview",
            "customers",
            f"{count(rfm['customers'], 'customer')} were identified; {rfm['repeat_customers']:,} "
            f"({percent(rfm['repeat_share'])}) bought more than once. The median customer spent "
            f"{money(rfm['monetary']['median'], currency)} and last bought {rfm['recency_days']['median']:g} days before "
            f"{day(rfm['reference_date'])}.",
            source,
            values={"customers": rfm["customers"], "repeat_customers": rfm["repeat_customers"],
                    "repeat_share": rfm["repeat_share"]},
        )  # fmt: skip
    ]
    if not result["clustered"]:
        facts.append(
            fact("segment.none", "customers",
                 f"No customer segments are reported. {result['silhouette']['interpretation']}", source)  # fmt: skip
        )
        return facts
    for number, segment in enumerate(result["segments"][:MAX_SEGMENTS], start=1):
        revenue = "" if segment["revenue_share"] is None else f" who account for {percent(segment['revenue_share'])} of customer revenue"
        facts.append(
            fact(
                f"segment.{number}",
                "customers",
                f"{segment['label']}: {count(segment['customers'], 'customer')} ({percent(segment['customer_share'])} of "
                f"customers){revenue}. {segment['description']}",
                source,
                values={"label": segment["label"], "customers": segment["customers"],
                        "customer_share": segment["customer_share"], "revenue_share": segment["revenue_share"],
                        "levels": segment["levels"]},
                entities=[segment["label"]],
            )  # fmt: skip
        )
    silhouette = result["silhouette"]
    if silhouette.get("score") is not None:
        facts.append(
            fact("segment.quality", "customers",
                 f"The customer groups have a silhouette score of {silhouette['score']:.2f}. {silhouette['interpretation']}",
                 source, values={"silhouette": silhouette["score"], "quality": silhouette["quality"]})  # fmt: skip
        )
    return facts


_BUILDERS = {
    MLAnalysis.FORECAST: lambda row, currency: _forecast_facts(row, currency),
    MLAnalysis.ANOMALIES: lambda row, currency: _anomaly_facts(row, currency),
    MLAnalysis.PRODUCTS: lambda row, currency: _product_facts(row, currency),
    MLAnalysis.MARKET_BASKET: lambda row, currency: _basket_facts(row),
    MLAnalysis.CUSTOMER_SEGMENTATION: lambda row, currency: _customer_facts(row, currency),
}


def _module_facts(
    module: ml_service.Module, capabilities: list[dict[str, Any]], row: MLResult | None, currency: str | None
) -> list[dict[str, Any]]:
    """The facts of one ML module, or a single fact saying why it has none."""
    topic, _, name = MODULE_TOPICS[module.analysis]
    blocked = ml_service.unavailable_reason(module, capabilities)
    if blocked is None and row is not None and row.status == MLStatus.COMPLETED and row.result:
        return _BUILDERS[module.analysis](row, currency)
    if blocked is not None:
        reason = blocked
    elif row is not None and row.status == MLStatus.UNAVAILABLE and row.message:
        reason = row.message
    else:
        reason = "It has not been computed for this dataset yet."
    return [
        fact(f"{topic}.unavailable", topic, f"{name} is unavailable for this dataset. {reason}", module.label,
             available=False)  # fmt: skip
    ]


# --- Entry point --------------------------------------------------------------------------------


def build_evidence(db: Session, dataset: ResolvedDataset, results: dict[MLAnalysis, MLResult | None]) -> dict[str, Any]:
    """Everything the AI layer may know about ``dataset``. ``results`` holds the stored ML results."""
    stats = capability_service.dataset_stats(db, dataset)
    capabilities = capability_service.evaluate(dataset, stats)
    summary = dashboard_service.summary(db, dataset)
    currency = summary["currency"]

    facts = _sales_facts(db, dataset, summary)
    facts += _ranked_facts(dashboard_service.categories(db, dataset, MAX_RANKED), "category", currency)
    facts += _ranked_facts(dashboard_service.locations(db, dataset, MAX_RANKED), "location", currency)
    facts.append(_quality_fact(dataset))
    for module in ml_service.MODULES:
        facts += _module_facts(module, capabilities, results.get(module.analysis), currency)

    return {
        "version": EVIDENCE_VERSION,
        "dataset": {
            "spreadsheet": dataset.data_source.spreadsheet_name,
            "sheet": dataset.data_source.sheet_name,
            "currency": currency,
            "date_range": summary["date_range"],
            "detected_fields": [f["label"] for f in capability_service.detected_fields(dataset) if f["detected"]],
            "missing_fields": [f["label"] for f in capability_service.detected_fields(dataset) if not f["detected"]],
        },
        "capabilities": {
            "available": [c["label"] for c in capabilities if c["available"]],
            "unavailable": [{"label": c["label"], "reason": c["reason"]} for c in capabilities if not c["available"]],
        },
        "facts": facts,
    }
