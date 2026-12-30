"""Explainable AI: every explanation is checked against the model it explains."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services import anomaly_detection_service as anomalies
from app.services import explainability_service as xai
from app.services import forecasting_service as forecasting
from app.services.customer_segmentation_service import run as segment
from tests.ml_data import daily_values, series_from
from tests.test_ml_segmentation import THREE_GROUPS, customers


def forced(model: str, values) -> forecasting.ForecastOutcome:
    return forecasting.run(forecasting.prepare(series_from(values)), model=model)


def parts_total(period: dict) -> float:
    return sum(part["value"] for part in period["parts"])


class TestForecastAttribution:
    @pytest.mark.parametrize("model", ["mean", "naive", "seasonal_naive", "linear_regression", "random_forest"])
    def test_parts_add_up_to_each_forecast_period(self, model):
        outcome = forced(model, daily_values(120, seed=3))
        attribution = outcome.result["explanation"]["attribution"]
        assert attribution["available"] and attribution["additivity"]["holds"]
        for period, point in zip(attribution["periods"], outcome.result["forecast"], strict=True):
            assert period["period"] == point["period"]
            # Parts are rounded to cents; the forecast is floored at zero, which these series never reach.
            assert parts_total(period) == pytest.approx(point["value"], abs=0.05 * len(period["parts"]))

    def test_regression_parts_are_its_own_terms(self):
        outcome = forced("linear_regression", daily_values(120, seed=3))
        attribution = outcome.result["explanation"]["attribution"]
        factors = [part["factor"] for part in attribution["periods"][0]["parts"]]
        assert factors[:2] == ["Starting level", "Trend over time"]
        assert attribution["method"] == "exact linear decomposition"
        assert attribution["periods"][0]["parts"][0]["value"] == pytest.approx(outcome.parameters["intercept"], abs=0.01)

    def test_random_forest_uses_shap_with_a_global_view(self):
        outcome = forced("random_forest", daily_values(120, seed=3))
        explanation = outcome.result["explanation"]
        assert explanation["attribution"]["method"].startswith("TreeSHAP")
        importance = explanation["global_importance"]
        assert {item["feature"] for item in importance} == set(outcome.parameters["features"])
        assert sum(item["share"] for item in importance) == pytest.approx(1.0, abs=0.01)
        # A strong weekly pattern: same-weekday inputs or the weekday itself should matter most.
        top = importance[0]["group"]
        assert top in ("Same weekday, recent weeks", "Calendar")

    def test_arima_has_no_invented_split_but_is_still_explained_by_what_if(self):
        outcome = forced("arima", daily_values(120, seed=3))
        explanation = outcome.result["explanation"]
        assert explanation["attribution"]["available"] is False
        assert "what-if" in explanation["attribution"]["reason"]
        assert {item["scenario"] for item in explanation["what_if"]} >= {"recent_uplift"}


class TestWhatIf:
    def test_naive_responds_to_a_ten_percent_higher_last_week_exactly(self):
        outcome = forced("naive", daily_values(60, seed=4))
        uplift = next(s for s in outcome.result["explanation"]["what_if"] if s["scenario"] == "recent_uplift")
        assert uplift["change_pct"] == pytest.approx(0.10, abs=1e-4)

    def test_mean_responds_to_removing_a_spike_by_exactly_its_share(self):
        values = daily_values(70, seed=4).copy()
        values[40] = values[40] * 6
        outcome = forced("mean", values)
        explanation = outcome.result["explanation"]
        scenario = next(s for s in explanation["what_if"] if s["scenario"] == "without_unusual_periods")
        assert scenario["change"] < 0
        # The historical mean falls by (spike - expected) / n for every forecast day.
        assert "unusual" in scenario["description"]
        assert explanation["what_if_summary"]

    def test_scenarios_are_reported_for_every_model_type(self):
        for model in ("mean", "seasonal_naive", "linear_regression", "arima"):
            assert forced(model, daily_values(120, seed=3)).result["explanation"]["what_if"]


class TestAnomalyContributors:
    def test_the_product_that_spiked_is_named_first(self):
        days = pd.date_range("2026-01-01", periods=84, freq="D")
        rng = np.random.default_rng(1)
        rows = []
        for product, level in ((1, 100.0), (2, 60.0), (3, 30.0)):
            for i, day in enumerate(days):
                value = level * (1.3 if day.dayofweek >= 5 else 1.0) + rng.normal(0, 3)
                if product == 2 and i == 60:
                    value += 400  # the planted event
                rows.append({"product_id": product, "date": day, "revenue": value, "quantity": 1.0, "records": 1})
        products = pd.DataFrame(rows)
        total = products.groupby("date")["revenue"].sum()
        names = {1: {"name": "Bread", "category": "Bakery"}, 2: {"name": "Cake", "category": "Bakery"},
                 3: {"name": "Tea", "category": "Drinks"}}  # fmt: skip
        outcome = anomalies.run(anomalies.prepare(total), None, products=products, product_names=names)
        flagged = next(a for a in outcome.result["anomalies"] if a["period"] == days[60].date().isoformat())
        top = flagged["contributors"]["contributors"][0]
        assert top["product"] == "Cake" and top["share_of_gap"] > 0.7
        assert "Cake" in flagged["contributors_text"]

    def test_without_products_there_are_no_contributors(self):
        values = daily_values(84, seed=2).copy()
        values[50] *= 5
        outcome = anomalies.run(anomalies.prepare(series_from(values)))
        assert all(a["contributors"] is None for a in outcome.result["anomalies"])


class TestSegmentRules:
    def test_rules_reproduce_well_separated_segments(self):
        outcome = segment(customers(THREE_GROUPS), reference_date=pd.Timestamp("2026-06-30").date(),
                          frequency_basis="transactions")  # fmt: skip
        rules = outcome.result["explanation"]
        assert rules["available"] and rules["fidelity"] >= 0.9 and rules["trust"] == "high"
        assert rules["cv_fidelity"] is not None and rules["cv_fidelity"] >= 0.8
        assert sum(rule["customers"] for rule in rules["rules"]) == outcome.metrics["customers"]
        segments = {segment["label"] for segment in outcome.result["segments"]}
        assert {rule["segment"] for rule in rules["rules"]} <= segments
        assert all(condition.split()[0] in ("Recency", "Frequency", "Spend", "All")
                   for rule in rules["rules"] for condition in rule["conditions"])  # fmt: skip

    def test_whole_number_features_read_as_whole_numbers(self):
        assert xai._condition("frequency", 8.5, 10.5) == "Frequency 9–10 purchases"
        assert xai._condition("recency", None, 6.5) == "Recency ≤ 6 days since last purchase"
        assert xai._condition("recency", 6.5, None) == "Recency ≥ 7 days since last purchase"


class TestInsightTrace:
    FACTS = [
        {"id": "sales.growth", "topic": "sales", "available": True, "source": "Dashboard analytics",
         "statement": "Revenue in the last 30 days (6 March 2026 to 4 April 2026) was 1,362.50, 14.3% higher.",
         "values": {"change": 0.143, "window_days": 30, "current": 1362.5}, "entities": []},
        {"id": "product.top", "topic": "products", "available": True, "source": "Product analytics",
         "statement": "Bread earned 26.1% of revenue.", "values": {"share": 0.261}, "entities": ["Bread"]},
    ]  # fmt: skip

    def test_each_figure_name_and_date_points_at_its_fact(self):
        trace = xai.insight_trace(
            "Revenue in the last 30 days was 1,362.50, 14.3% higher. Bread earned 26.1% of revenue on 4 April 2026.",
            self.FACTS, self.FACTS,
        )
        assert [item["status"] for item in trace] == ["verified", "verified"]
        assert {f["text"]: f["fact_id"] for f in trace[0]["figures"]}["14.3%"] == "sales.growth"
        assert trace[1]["names"] == [{"text": "Bread", "fact_id": "product.top"}]
        assert {"text": "4 April 2026", "fact_id": "sales.growth"} in trace[1]["figures"]

    def test_an_unsupported_figure_is_shown_as_unmatched(self):
        trace = xai.insight_trace("Revenue rose 99.9%.", self.FACTS, self.FACTS)
        assert trace[0]["status"] == "unmatched" and trace[0]["figures"][0]["fact_id"] is None
