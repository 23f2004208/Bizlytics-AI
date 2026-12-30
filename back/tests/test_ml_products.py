"""Product analytics: revenue, contribution, ranking, growth and trend, against hand totals."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from app.services import product_analysis_service as products
from app.services.feature_engineering_service import InsufficientData

START = date(2026, 1, 5)  # a Monday
NAMES = {
    1: {"name": "Steady", "category": "A"},
    2: {"name": "Rising", "category": "A"},
    3: {"name": "Falling", "category": "B"},
    4: {"name": "Newcomer", "category": "B"},
}


def sales(days: int = 84) -> pd.DataFrame:
    """Steady sells 100 a day; Rising grows by 2 a day; Falling shrinks by 2 a day; Newcomer starts on day 60."""
    rows = []
    for offset in range(days):
        current = pd.Timestamp(START + timedelta(days=offset))
        rows.append({"product_id": 1, "date": current, "revenue": 100.0, "quantity": 10.0, "records": 5})
        rows.append({"product_id": 2, "date": current, "revenue": 20.0 + 2 * offset, "quantity": 2.0, "records": 2})
        rows.append({"product_id": 3, "date": current, "revenue": 200.0 - 2 * offset, "quantity": 4.0, "records": 3})
        if offset >= 60:
            rows.append({"product_id": 4, "date": current, "revenue": 50.0, "quantity": 1.0, "records": 1})
    return pd.DataFrame(rows)


def run(frame: pd.DataFrame | None = None, **options) -> products.ProductOutcome:
    frame = sales() if frame is None else frame
    options.setdefault("total_revenue", float(frame["revenue"].sum()))
    options.setdefault("has_quantity", True)
    return products.run(frame, NAMES, **options)


def by_name(outcome: products.ProductOutcome) -> dict[str, dict]:
    return {item["name"]: item for item in outcome.result["products"]}


class TestRevenueContributionAndRanking:
    def test_totals_shares_and_ranks(self):
        frame = sales()
        outcome = run(frame)
        items = by_name(outcome)
        total = float(frame["revenue"].sum())
        expected = {
            "Steady": 100.0 * 84,
            "Rising": sum(20.0 + 2 * o for o in range(84)),
            "Falling": sum(200.0 - 2 * o for o in range(84)),
            "Newcomer": 50.0 * 24,
        }
        for name, revenue in expected.items():
            assert items[name]["revenue"] == pytest.approx(revenue)
            assert items[name]["share"] == pytest.approx(revenue / total, abs=1e-4)
        ranking = sorted(expected, key=expected.get, reverse=True)
        assert [item["name"] for item in outcome.result["products"]] == ranking
        assert [item["rank"] for item in outcome.result["products"]] == [1, 2, 3, 4]
        assert outcome.result["products"][-1]["cumulative_share"] == pytest.approx(1.0, abs=1e-4)
        cumulative = [item["cumulative_share"] for item in outcome.result["products"]]
        assert cumulative == sorted(cumulative)

    def test_units_price_and_activity(self):
        steady = by_name(run())["Steady"]
        assert steady["quantity"] == 840.0 and steady["average_price"] == 10.0
        assert steady["records"] == 5 * 84 and steady["active_days"] == 84
        assert (steady["first_sale"], steady["last_sale"]) == (START.isoformat(), (START + timedelta(days=83)).isoformat())
        assert steady["category"] == "A"
        newcomer = by_name(run())["Newcomer"]
        assert newcomer["active_days"] == 24 and newcomer["first_sale"] == (START + timedelta(days=60)).isoformat()

    def test_without_a_quantity_column_units_are_not_invented(self):
        steady = by_name(run(has_quantity=False))["Steady"]
        assert steady["quantity"] is None and steady["average_price"] is None

    def test_sales_without_a_product_count_towards_the_total_only(self):
        frame = sales()
        outcome = run(frame, total_revenue=float(frame["revenue"].sum()) + 1000.0)
        assert outcome.result["unassigned_revenue"] == 1000.0
        assert sum(item["share"] for item in outcome.result["products"]) < 1.0
        assert any("no product" in note for note in outcome.result["notes"])

    def test_limit_keeps_ranks_over_all_products(self):
        outcome = run(limit=2)
        assert [item["rank"] for item in outcome.result["products"]] == [1, 2]
        assert outcome.result["total_products"] == 4 and outcome.metrics["products_shown"] == 2
        assert "Showing the top 2 of 4 products by revenue; ranks cover all products." in outcome.result["notes"]

    def test_no_product_sales(self):
        with pytest.raises(InsufficientData):
            products.run(sales().iloc[0:0], NAMES, total_revenue=0.0, has_quantity=True)


class TestGrowth:
    def test_window_follows_the_length_of_history(self):
        long_window, _ = products.growth_windows(START, START + timedelta(days=83))
        assert long_window == {
            "days": 30,
            "current": {"start": (START + timedelta(days=54)).isoformat(), "end": (START + timedelta(days=83)).isoformat()},
            "previous": {"start": (START + timedelta(days=24)).isoformat(), "end": (START + timedelta(days=53)).isoformat()},
        }
        assert products.growth_windows(START, START + timedelta(days=20))[0]["days"] == 7
        window, reason = products.growth_windows(START, START + timedelta(days=9))
        assert window is None and reason == "Needs at least 14 days of sales history to compare periods; this dataset covers 10."

    def test_growth_compares_the_last_30_days_with_the_30_before(self):
        items = by_name(run())
        assert items["Steady"]["growth"] == {"available": True, "value": 0.0, "reason": None, "current": 3000.0, "previous": 3000.0}
        current = sum(20.0 + 2 * o for o in range(54, 84))
        previous = sum(20.0 + 2 * o for o in range(24, 54))
        rising = items["Rising"]["growth"]
        assert (rising["current"], rising["previous"]) == (current, previous)
        assert rising["value"] == pytest.approx((current - previous) / previous, abs=1e-4)
        assert items["Falling"]["growth"]["value"] < 0

    def test_a_new_product_has_no_growth_rate(self):
        """Its earlier window is empty: a percentage would mean dividing by zero."""
        newcomer = by_name(run())["Newcomer"]["growth"]
        assert newcomer["available"] is False and newcomer["value"] is None
        assert newcomer["previous"] == 0.0 and newcomer["current"] == 50.0 * 24
        assert "new or returning product" in newcomer["reason"]

    def test_short_history_has_no_growth_at_all(self):
        outcome = run(sales(10))
        assert outcome.result["growth_window"] is None
        assert all(item["growth"]["available"] is False for item in outcome.result["products"])

    def test_highlights(self):
        highlights = run().result["highlights"]
        assert highlights["top_seller"]["name"] == "Falling"
        assert highlights["biggest_gain"]["name"] == "Rising" and highlights["biggest_gain"]["change"] > 0
        assert highlights["biggest_decline"]["name"] == "Falling" and highlights["biggest_decline"]["change"] < 0


class TestTrend:
    def test_direction_needs_a_significant_trend(self):
        items = by_name(run())
        assert items["Rising"]["trend"]["direction"] == "rising" and items["Rising"]["trend"]["p_value"] < 0.05
        assert items["Falling"]["trend"]["direction"] == "falling" and items["Falling"]["trend"]["tau"] < 0
        assert items["Steady"]["trend"]["direction"] == "steady"

    def test_noise_is_not_called_a_trend(self):
        rng = np.random.default_rng(1)
        frame = pd.DataFrame(
            {"product_id": 1, "date": [pd.Timestamp(START + timedelta(days=o)) for o in range(84)],
             "revenue": 100 + rng.normal(0, 10, 84), "quantity": 1.0, "records": 1}
        )  # fmt: skip
        assert by_name(run(frame))["Steady"]["trend"]["direction"] == "steady"

    def test_trend_uses_complete_weeks_when_there_are_enough(self):
        outcome = run()
        assert outcome.result["trend_bucket"] == "week"
        series = by_name(outcome)["Steady"]["series"]
        assert len(series) == 12 and {point["revenue"] for point in series} == {700.0}
        assert all(pd.Timestamp(point["period"]).dayofweek == 0 for point in series)

    def test_trend_uses_days_for_short_histories_and_is_withheld_below_two_weeks(self):
        assert run(sales(30)).result["trend_bucket"] == "day"
        short = run(sales(10))
        assert short.result["trend_bucket"] is None
        assert all(item["trend"]["direction"] == "unknown" for item in short.result["products"])
        assert any("Trends are not shown" in note for note in short.result["notes"])


class TestForecastReadiness:
    def test_products_with_enough_history_can_be_forecast(self):
        items = by_name(run())
        assert items["Steady"]["forecast"] == {"available": True, "frequency": "day", "reason": None}
        assert items["Newcomer"]["forecast"]["available"] is True  # 24 days of sales
        # A product that went from no sales to steady sales has, truthfully, risen.
        assert items["Newcomer"]["trend"]["direction"] == "rising"
        outcome = run()
        assert outcome.metrics == {**outcome.metrics, "products": 4, "rising": 2, "falling": 1, "forecastable": 4}

    def test_a_product_with_too_little_history_says_why(self):
        frame = sales()
        frame = frame[(frame["product_id"] != 4) | (frame["date"] >= pd.Timestamp(START + timedelta(days=74)))]
        newcomer = by_name(run(frame))["Newcomer"]["forecast"]
        assert newcomer == {"available": False, "frequency": None, "reason": "Needs sales in at least 21 days; this dataset has 10."}

    def test_nothing_here_is_about_stock(self):
        """Scope guard: product analytics describes sales, never inventory."""
        text = str(run().result).lower() + run().selection_reason.lower()
        assert not any(word in text for word in ("stock", "inventory", "reorder", "restock", "supplier"))
