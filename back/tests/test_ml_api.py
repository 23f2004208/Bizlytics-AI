"""Phase 3 through the HTTP API: capability gating, running, storage, caching, failures, isolation."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from datetime import date, timedelta

import numpy as np
import pytest
from sqlalchemy import func, select

from app.core.database import utcnow
from app.models import DataSource, MLAnalysis, MLResult, MLStatus, Product
from app.services import forecasting_service, ml_service
from app.services.ml_service import ThreadJobRunner, get_job_runner
from tests.conftest import connect_sheet, register
from tests.datasets import bakery_sheet
from tests.ml_data import PLANTED_PAIRS, SPIKE_DAY, START, retail_sheet

BAKERY = bakery_sheet()  # 45 days, products and transactions, no customers
RETAIL = retail_sheet()  # 90 days, products, baskets, customers, one spike
NOT_ENOUGH = "There is not enough historical data to produce a reliable forecast."


@pytest.fixture
def owner(client):
    return register(client)


def load(client, shared_sheets, key, rows, date_order="auto", **options) -> int:
    """Share ``rows`` by link and add them as a data source (imported at once); returns its id."""
    return connect_sheet(client, shared_sheets, key, rows, date_order=date_order, **options)["data_source"]["id"]


@pytest.fixture
def bakery(client, owner, shared_sheets) -> int:
    return load(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, "day_first")


@pytest.fixture
def retail(client, owner, shared_sheets) -> int:
    return load(client, shared_sheets, "1RetailSheet0001-shared", RETAIL)


def modules(client, source_id: int) -> dict[str, dict]:
    body = client.get("/api/ml/capabilities", params={"data_source_id": source_id}).json()
    return {module["key"]: module for module in body["modules"]}


class TestCapabilityDetection:
    def test_a_full_dataset_supports_every_module(self, client, retail):
        found = modules(client, retail)
        assert list(found) == ["forecast", "anomalies", "products", "market_basket", "customer_segmentation"]
        assert all(module["available"] and module["reason"] is None for module in found.values())

        forecast_models = {m["key"]: m for m in found["forecast"]["models"]}
        assert forecast_models["arima"]["applicable"] and forecast_models["linear_regression"]["applicable"]
        # 90 days minus a 7-day test window leaves 83; the forest needs 88.
        assert forecast_models["random_forest"]["applicable"] is False
        assert "Needs at least 88 days of history to train on; 83 are available" in forecast_models["random_forest"]["reason"]
        assert {m["key"] for m in found["anomalies"]["models"] if m["applicable"]} == {
            "isolation_forest", "rolling_baseline", "zscore", "iqr"
        }  # fmt: skip
        assert [m["key"] for m in found["market_basket"]["models"]] == ["apriori", "fpgrowth"]
        assert [m["key"] for m in found["customer_segmentation"]["models"]] == ["rfm", "kmeans"]

    def test_modules_follow_the_columns_the_sheet_has(self, client, bakery):
        found = modules(client, bakery)
        assert [key for key, module in found.items() if module["available"]] == [
            "forecast", "anomalies", "products", "market_basket"
        ]  # fmt: skip
        segmentation = found["customer_segmentation"]
        assert segmentation == {**segmentation, "available": False, "reason": "Customer ID was not detected.", "models": []}
        # 45 days: enough for the simple models and ARIMA's rivals, not for ARIMA itself or Isolation Forest.
        assert {m["key"]: m["applicable"] for m in found["forecast"]["models"]}["arima"] is False
        assert {m["key"]: m["applicable"] for m in found["anomalies"]["models"]}["isolation_forest"] is False

    def test_date_and_sales_only_enable_forecasting_and_anomalies(self, client, owner, shared_sheets):
        rows = [["Date", "Sales"]] + [[(START + timedelta(days=i)).isoformat(), 100.0 + i % 7] for i in range(40)]
        found = modules(client, load(client, shared_sheets, "1DateSalesOnly01-shared", rows))
        assert {key: module["available"] for key, module in found.items()} == {
            "forecast": True, "anomalies": True, "products": False, "market_basket": False, "customer_segmentation": False,
        }  # fmt: skip
        assert found["products"]["reason"] == "Product was not detected."
        assert found["market_basket"]["reason"] == "Transaction ID and Product were not detected."
        assert found["customer_segmentation"]["reason"] == "Customer ID was not detected."

    def test_short_history_is_explained(self, client, owner, shared_sheets):
        found = modules(client, load(client, shared_sheets, "1ShortBakery0001-shared", bakery_sheet(days=10), "day_first"))
        assert found["forecast"]["available"] is False
        assert found["forecast"]["reason"] == f"{NOT_ENOUGH} Needs at least 21 dates with sales; this dataset has 10."
        assert found["anomalies"]["reason"].endswith("Needs at least 28 dates with sales; this dataset has 10.")
        assert found["products"]["available"] and found["market_basket"]["available"]

    def test_enough_dates_but_too_sparse_a_history_is_caught(self, client, owner, shared_sheets):
        """25 sale dates pass a simple count, but they are spread thinly over 10 weeks."""
        offsets = sorted(set(range(0, 70, 3)) | {1})
        rows = [["Date", "Sales"]] + [[(START + timedelta(days=o)).isoformat(), 100.0] for o in offsets]
        source_id = load(client, shared_sheets, "1SparseSheet0001-shared", rows)
        body = client.get("/api/ml/capabilities", params={"data_source_id": source_id}).json()
        assert body["stats"]["distinct_dates"] == 25
        assert body["flags"]["forecasting"] is False
        forecast = {module["key"]: module for module in body["modules"]}["forecast"]
        assert forecast["reason"].startswith(f"{NOT_ENOUGH} Sales are recorded on fewer than half of the days")
        assert "Needs sales in at least 12 weeks" in forecast["reason"]
        response = client.post("/api/ml/forecast", json={"data_source_id": source_id})
        assert (response.status_code, response.json()["status"]) == (200, "UNAVAILABLE")

    def test_flags_and_modules_never_disagree(self, client, retail, bakery):
        for source_id in (retail, bakery):
            body = client.get("/api/ml/capabilities", params={"data_source_id": source_id}).json()
            for module in body["modules"]:
                assert module["available"] == body["flags"][module["capability"]]


class TestForecast:
    def test_nothing_is_trained_until_asked(self, client, bakery, db):
        body = client.get("/api/ml/forecast").json()
        assert (body["status"], body["available"], body["model"], body["result"]) == ("NOT_RUN", True, None, None)
        assert db.scalar(select(func.count(MLResult.id))) == 0

    def test_run_then_fetch(self, client, bakery):
        response = client.post("/api/ml/forecast", json={})
        assert response.status_code == 202
        body = response.json()
        assert body["status"] == "COMPLETED" and body["analysis"] == "forecast" and body["scope"] == "overall"
        assert body["dataset"]["data_source_id"] == bakery

        model = body["model"]
        assert model["key"] in ("mean", "naive", "seasonal_naive", "linear_regression")
        assert model["name"] and model["reason"] and model["type"] in ("benchmark", "regression")
        metrics = body["metrics"]
        assert metrics["mae"] > 0 and metrics["rmse"] >= metrics["mae"] and metrics["observations"] == 7
        assert metrics["mape"] is not None and 0 < metrics["mape"] < 1

        result = body["result"]
        assert result["frequency"] == "day" and result["horizon"] == 7
        assert [p["period"] for p in result["forecast"]] == [(date(2026, 2, 15) + timedelta(days=i)).isoformat() for i in range(7)]
        assert len(result["history"]) == 45
        assert result["data_used"] == {"frequency": "day", "observations": 45, "start": "2026-01-01", "end": "2026-02-14", "measure": "revenue"}
        assert result["subject"] == {"kind": "overall"}
        assert body["completed_at"] and body["duration_ms"] >= 0

        assert client.get("/api/ml/forecast").json() == body

    def test_history_in_the_result_matches_the_sheet(self, client, bakery):
        expected: dict[str, float] = defaultdict(float)
        for row in BAKERY[1:]:
            day, month, year = row[0].split("/")
            expected[f"{year}-{month}-{day}"] += row[5]
        history = client.post("/api/ml/forecast", json={}).json()["result"]["history"]
        assert {p["period"]: p["value"] for p in history} == {k: round(v, 2) for k, v in expected.items()}

    def test_a_stored_forecast_is_reused_not_retrained(self, client, bakery, monkeypatch):
        first = client.post("/api/ml/forecast", json={}).json()
        monkeypatch.setattr(forecasting_service, "run", lambda *a, **k: pytest.fail("the model was retrained"))
        again = client.post("/api/ml/forecast", json={})
        assert again.status_code == 200  # answered from storage, nothing queued
        assert again.json() == first
        for _ in range(3):
            assert client.get("/api/ml/forecast").json()["completed_at"] == first["completed_at"]

    def test_force_and_new_options_retrain(self, client, bakery, db):
        first = client.post("/api/ml/forecast", json={}).json()
        forced = client.post("/api/ml/forecast", json={"force": True})
        assert forced.status_code == 202 and forced.json()["completed_at"] >= first["completed_at"]
        longer = client.post("/api/ml/forecast", json={"horizon": 14})
        assert longer.status_code == 202
        assert longer.json()["result"]["horizon"] == 14 and len(longer.json()["result"]["forecast"]) == 14
        assert longer.json()["request"] == {"horizon": 14, "model": "auto", "product_id": None}
        assert db.scalar(select(func.count(MLResult.id))) == 1  # one row per dataset and scope, replaced in place

    def test_a_chosen_model_is_used(self, client, bakery):
        body = client.post("/api/ml/forecast", json={"model": "naive"}).json()
        assert body["model"]["key"] == "naive" and body["model"]["reason"].startswith("You chose")

    def test_a_model_the_data_cannot_support_is_refused_with_the_reason(self, client, bakery):
        body = client.post("/api/ml/forecast", json={"model": "arima"}).json()
        assert (body["status"], body["available"], body["result"]) == ("UNAVAILABLE", False, None)
        assert body["message"].startswith("ARIMA cannot be used for this series. Needs at least 50 days")

    def test_short_history_gets_no_forecast(self, client, owner, shared_sheets, db):
        source_id = load(client, shared_sheets, "1ShortBakery0001-shared", bakery_sheet(days=10), "day_first")
        for response in (client.get("/api/ml/forecast"), client.post("/api/ml/forecast", json={"data_source_id": source_id})):
            body = response.json()
            assert response.status_code == 200
            assert (body["status"], body["available"], body["model"], body["result"]) == ("UNAVAILABLE", False, None, None)
            assert body["message"] == f"{NOT_ENOUGH} Needs at least 21 dates with sales; this dataset has 10."
        assert db.scalar(select(func.count(MLResult.id))) == 0  # nothing was run or stored

    def test_every_candidate_model_is_reported(self, client, retail):
        """A 90-day history lets ARIMA compete; whichever model wins, the comparison is shown."""
        body = client.post("/api/ml/forecast", json={}).json()
        assert body["status"] == "COMPLETED"
        candidates = {c["key"]: c for c in body["result"]["candidates"]}
        assert candidates["arima"]["status"] in ("evaluated", "selected") and candidates["arima"]["rmse"] > 0
        assert candidates["random_forest"]["status"] == "not_applicable"
        assert [c["key"] for c in candidates.values() if c["status"] == "selected"] == [body["model"]["key"]]
        selected = candidates[body["model"]["key"]]
        # Chosen on the selection windows; the final window is only reported.
        best = min(c["selection_rmse"] for c in candidates.values() if c.get("selection_rmse") is not None)
        assert selected["selection_rmse"] <= best * 1.05
        assert body["metrics"]["rmse"] == selected["rmse"]
        assert body["result"]["evaluation"]["benchmark"]["key"] == "seasonal_naive"

    def test_product_forecast(self, client, retail, db):
        product = db.scalar(select(Product).where(Product.name == "Coffee"))
        response = client.post("/api/ml/forecast", json={"product_id": product.id, "model": "seasonal_naive"})
        body = response.json()
        assert response.status_code == 202 and body["status"] == "COMPLETED"
        assert body["scope"] == f"product:{product.id}"
        assert body["result"]["subject"] == {"kind": "product", "product_id": product.id, "name": "Coffee"}
        coffee_revenue = round(sum(row[5] for row in RETAIL[1:] if row[2] == "Coffee"), 2)
        assert round(sum(p["value"] for p in body["result"]["history"]), 2) == coffee_revenue
        assert client.get("/api/ml/forecast", params={"product_id": product.id}).json() == body
        assert client.get("/api/ml/forecast").json()["status"] == "NOT_RUN"  # the overall forecast is separate

    def test_unknown_product(self, client, retail):
        response = client.post("/api/ml/forecast", json={"product_id": 999_999})
        assert response.status_code == 404 and response.json()["error"]["code"] == "NOT_FOUND"

    @pytest.mark.parametrize("payload", [{"horizon": 0}, {"horizon": 500}, {"model": "lstm"}, {"unexpected": 1}])
    def test_invalid_requests_are_rejected(self, client, bakery, payload):
        response = client.post("/api/ml/forecast", json=payload)
        assert response.status_code == 422 and response.json()["error"]["code"] == "VALIDATION_ERROR"

    def test_no_dataset_yet(self, client, owner):
        for response in (client.get("/api/ml/forecast"), client.post("/api/ml/forecast", json={})):
            assert response.status_code == 404 and response.json()["error"]["code"] == "NO_DATASET"

    def test_a_dataset_that_needs_mapping_is_explained(self, client, owner, shared_sheets):
        rows = [["Col A", "Takings"]] + [[f"{d:02d}/01/2026", 100 + d] for d in range(1, 29)]
        load(client, shared_sheets, "1UnmappedSheet01-shared", rows, "day_first")
        body = client.get("/api/ml/forecast").json()
        assert body["status"] == "UNAVAILABLE" and "Map a date and a sales amount column first" in body["message"]


class TestStorage:
    def test_model_metadata_is_stored(self, client, bakery, owner, db):
        client.post("/api/ml/forecast", json={})
        row = db.scalar(select(MLResult))
        assert (row.analysis, row.scope, row.status) == (MLAnalysis.FORECAST, "overall", MLStatus.COMPLETED)
        assert row.business_id == owner["business"]["id"] and row.data_source_id == bakery
        assert row.model_key and row.model_name and row.model_type and row.selection_reason
        assert row.request_params == {"horizon": None, "model": "auto", "product_id": None}
        assert isinstance(row.parameters, dict) and row.metrics["rmse"] > 0
        assert len(row.result["forecast"]) == 7
        assert row.created_at <= row.started_at <= row.completed_at and row.duration_ms >= 0

    def test_results_are_dropped_when_the_data_changes(self, client, bakery, db, shared_sheets):
        client.post("/api/ml/forecast", json={})
        client.get("/api/ml/anomalies")
        assert db.scalar(select(func.count(MLResult.id))) == 2
        # One more day of sales in the sheet: both results described the old records.
        shared_sheets.values[("1BakerySheet0001-shared", 0)] = [*BAKERY, ["15/02/2026", "T9999", "Baguette", "Bread", 2, 8.0]]
        assert client.post(f"/api/data-sources/{bakery}/import").status_code == 200
        assert db.scalar(select(func.count(MLResult.id))) == 0
        assert client.get("/api/ml/forecast").json()["status"] == "NOT_RUN"

    def test_results_are_kept_when_the_same_records_are_processed_again(self, client, bakery, db):
        """Phase 4: re-processing or re-importing an unchanged sheet does not throw valid results away."""
        first = client.post("/api/ml/forecast", json={}).json()
        client.get("/api/ml/anomalies")
        assert client.post(f"/api/data-sources/{bakery}/process").status_code == 200
        assert client.post(f"/api/data-sources/{bakery}/import").status_code == 200
        assert db.scalar(select(func.count(MLResult.id))) == 2
        again = client.get("/api/ml/forecast").json()
        assert again["dataset"]["import_id"] != first["dataset"]["import_id"]  # it now belongs to the new import
        assert (again["completed_at"], again["result"], again["model"]) == (
            first["completed_at"], first["result"], first["model"]
        )  # fmt: skip

    def test_results_are_dropped_with_the_data_source(self, client, bakery, db):
        client.post("/api/ml/forecast", json={})
        assert client.delete(f"/api/data-sources/{bakery}").status_code == 204
        assert db.scalar(select(func.count(MLResult.id))) == 0

    def test_stored_values_are_plain_json(self):
        cleaned = ml_service.jsonable(
            {"a": np.float64(1.5), "b": np.int64(3), "c": np.bool_(True), "d": float("nan"), "e": np.array([1.0, np.inf]),
             "f": (1, 2), "g": None, "h": "text", 5: 1}
        )  # fmt: skip
        assert cleaned == {"a": 1.5, "b": 3, "c": True, "d": None, "e": [1.0, None], "f": [1, 2], "g": None, "h": "text", "5": 1}
        assert type(cleaned["a"]) is float and type(cleaned["b"]) is int and type(cleaned["c"]) is bool


class TestFailuresAreContained:
    def test_a_crashing_model_fails_that_result_only(self, client, bakery, monkeypatch):
        def crash(*args, **kwargs):
            raise RuntimeError("singular matrix at 0x7ffd: internal detail")

        monkeypatch.setattr(forecasting_service, "run", crash)
        response = client.post("/api/ml/forecast", json={})
        body = response.json()
        assert response.status_code == 202
        assert (body["status"], body["result"], body["model"]) == ("FAILED", None, None)
        assert body["message"] == "The analysis could not be completed. Please try again."
        assert "singular" not in response.text and "0x7ffd" not in response.text
        # Everything else still works.
        assert client.get("/api/ml/anomalies").json()["status"] == "COMPLETED"
        assert client.get("/api/dashboard/summary").status_code == 200

    def test_a_failed_run_can_simply_be_run_again(self, client, bakery, monkeypatch):
        with monkeypatch.context() as patch:
            patch.setattr(forecasting_service, "run", lambda *a, **k: 1 / 0)
            assert client.post("/api/ml/forecast", json={}).json()["status"] == "FAILED"
        retry = client.post("/api/ml/forecast", json={})
        assert retry.status_code == 202 and retry.json()["status"] == "COMPLETED"

    def _row(self, db, source_id: int, status: MLStatus, started_minutes_ago: int) -> MLResult:
        source = db.get(DataSource, source_id)
        row = MLResult(
            business_id=source.business_id, data_source_id=source.id, data_import_id=source.imports[0].id,
            analysis=MLAnalysis.FORECAST, scope="overall", status=status,
            request_params={"horizon": None, "model": "auto", "product_id": None},
            created_at=utcnow() - timedelta(minutes=started_minutes_ago),
            started_at=utcnow() - timedelta(minutes=started_minutes_ago),
        )  # fmt: skip
        db.add(row)
        db.commit()
        return row

    def test_a_run_in_progress_is_not_started_twice(self, client, bakery, db, monkeypatch):
        self._row(db, bakery, MLStatus.RUNNING, started_minutes_ago=1)
        monkeypatch.setattr(forecasting_service, "run", lambda *a, **k: pytest.fail("a second run was started"))
        response = client.post("/api/ml/forecast", json={"force": True})
        assert (response.status_code, response.json()["status"]) == (200, "RUNNING")
        assert client.get("/api/ml/forecast").json()["status"] == "RUNNING"

    def test_a_run_abandoned_by_a_restart_is_reported_and_can_be_rerun(self, client, bakery, db):
        self._row(db, bakery, MLStatus.RUNNING, started_minutes_ago=60)
        body = client.get("/api/ml/forecast").json()
        assert (body["status"], body["message"]) == ("FAILED", "The analysis was interrupted before it finished. Run it again.")
        assert client.post("/api/ml/forecast", json={}).json()["status"] == "COMPLETED"


class TestAnomalies:
    def test_first_read_computes_then_storage_answers(self, client, retail, db, monkeypatch):
        first = client.get("/api/ml/anomalies")
        body = first.json()
        assert first.status_code == 200 and body["status"] == "COMPLETED" and body["scope"] == "method:auto"
        assert body["model"]["key"] == "isolation_forest" and body["model"]["type"] == "anomaly_detection"
        assert body["metrics"]["periods"] == 90

        monkeypatch.setattr(ml_service.anomaly_detection_service, "run", lambda *a, **k: pytest.fail("recomputed"))
        assert client.get("/api/ml/anomalies").json() == body
        assert db.scalar(select(func.count(MLResult.id))) == 1

    def test_the_planted_spike_is_found_with_all_the_required_fields(self, client, retail):
        body = client.get("/api/ml/anomalies").json()
        spike_date = (START + timedelta(days=SPIKE_DAY)).isoformat()
        found = {item["period"]: item for item in body["result"]["anomalies"]}
        assert spike_date in found and len(found) <= 3
        spike = found[spike_date]
        revenue = round(sum(row[5] for row in RETAIL[1:] if row[0] == spike_date), 2)
        assert spike["actual"] == revenue and 0 < spike["expected"] < revenue / 2
        assert spike["severity"] == "high" and spike["direction"] == "spike" and spike["score"] > 0.5
        assert spike["explanation"].startswith("Sales were ") and "higher than expected for a Saturday" in spike["explanation"]
        assert "close to expected" not in spike["explanation"]
        # The forest saw more than revenue: transactions and units were unusual that day too.
        assert {driver["measure"] for driver in spike["drivers"]} == {"revenue", "transactions", "quantity"}
        assert body["result"]["data_used"]["measures"] == ["revenue", "transactions", "quantity"]

    def test_each_method_is_stored_separately(self, client, retail, db):
        auto = client.get("/api/ml/anomalies").json()
        iqr = client.get("/api/ml/anomalies", params={"method": "iqr"}).json()
        assert iqr["model"]["key"] == "iqr" and iqr["scope"] == "method:iqr" and iqr["model"]["reason"].startswith("You chose")
        assert client.get("/api/ml/anomalies").json() == auto
        assert db.scalar(select(func.count(MLResult.id))) == 2

    def test_a_method_the_data_cannot_support(self, client, bakery):
        body = client.get("/api/ml/anomalies", params={"method": "isolation_forest"}).json()
        assert body["status"] == "UNAVAILABLE" and body["message"].startswith("Isolation Forest cannot be used here.")
        assert client.get("/api/ml/anomalies").json()["model"]["key"] in ("rolling_baseline", "zscore", "iqr")

    def test_unknown_method_is_rejected(self, client, retail):
        assert client.get("/api/ml/anomalies", params={"method": "magic"}).status_code == 422


class TestProducts:
    def test_ranking_and_contribution_match_the_sheet(self, client, retail):
        body = client.get("/api/ml/products").json()
        assert body["status"] == "COMPLETED" and body["model"]["key"] == "descriptive"
        revenue: dict[str, float] = defaultdict(float)
        for row in RETAIL[1:]:
            revenue[row[2]] += row[5]
        total = sum(revenue.values())
        ranking = sorted(revenue.items(), key=lambda item: (-item[1], item[0]))
        items = body["result"]["products"]
        assert [(item["name"], item["revenue"]) for item in items] == [(name, round(value, 2)) for name, value in ranking]
        assert [item["rank"] for item in items] == list(range(1, len(ranking) + 1))
        assert items[0]["share"] == pytest.approx(ranking[0][1] / total, abs=1e-4)
        assert items[-1]["cumulative_share"] == pytest.approx(1.0, abs=1e-4)
        assert body["result"]["total_revenue"] == round(total, 2) and body["result"]["unassigned_revenue"] == 0.0
        assert body["result"]["growth_window"]["days"] == 30
        assert all(item["growth"]["available"] and item["trend"]["direction"] in ("rising", "falling", "steady") for item in items)
        assert all(item["forecast"]["available"] for item in items[:2])

    def test_limit(self, client, retail):
        body = client.get("/api/ml/products", params={"limit": 3}).json()
        assert len(body["result"]["products"]) == 3 and body["result"]["total_products"] == 7
        assert client.get("/api/ml/products", params={"limit": 0}).status_code == 422

    def test_unavailable_without_a_product_column(self, client, owner, shared_sheets):
        rows = [["Date", "Sales"]] + [[(START + timedelta(days=i)).isoformat(), 100.0] for i in range(30)]
        load(client, shared_sheets, "1DateSalesOnly01-shared", rows)
        body = client.get("/api/ml/products").json()
        assert (body["status"], body["message"]) == ("UNAVAILABLE", "Product was not detected.")


class TestMarketBasket:
    def test_run_then_fetch(self, client, retail):
        assert client.get("/api/ml/market-basket").json()["status"] == "NOT_RUN"
        response = client.post("/api/ml/market-basket", json={})
        body = response.json()
        assert response.status_code == 202 and body["status"] == "COMPLETED"
        assert body["model"]["key"] == "apriori" and body["model"]["type"] == "association_rules"
        pairs = {frozenset(rule["antecedents"]) | frozenset(rule["consequents"]) for rule in body["result"]["rules"]}
        assert pairs == PLANTED_PAIRS
        transactions = len({row[1] for row in RETAIL[1:]})
        assert body["metrics"]["transactions"] == transactions == body["result"]["data_used"]["transactions"]
        rule = next(r for r in body["result"]["rules"] if r["antecedents"] == ["Coffee"])
        coffee = {row[1] for row in RETAIL[1:] if row[2] == "Coffee"}
        muffin = {row[1] for row in RETAIL[1:] if row[2] == "Muffin"}
        assert rule["support"] == pytest.approx(len(coffee & muffin) / transactions, abs=1e-4)
        assert rule["confidence"] == pytest.approx(len(coffee & muffin) / len(coffee), abs=1e-4)
        assert rule["lift"] == pytest.approx((len(coffee & muffin) / len(coffee)) / (len(muffin) / transactions), abs=1e-3)
        assert "does not show that buying one causes buying the other" in rule["explanation"]
        assert client.get("/api/ml/market-basket").json() == body
        assert client.post("/api/ml/market-basket", json={}).status_code == 200  # reused

    def test_thresholds_and_algorithm_can_be_set(self, client, retail):
        body = client.post("/api/ml/market-basket", json={"min_confidence": 0.75, "algorithm": "fpgrowth"}).json()
        assert body["model"]["name"] == "FP-Growth" and body["model"]["parameters"]["min_confidence"] == 0.75
        assert body["result"]["rules"] and all(rule["confidence"] >= 0.75 for rule in body["result"]["rules"])

    def test_randomly_filled_baskets_yield_no_rules(self, client, bakery):
        """The bakery sample picks products at random for each basket: there is nothing to find."""
        body = client.post("/api/ml/market-basket", json={}).json()
        assert body["status"] == "COMPLETED" and body["result"]["rules"] == []

    def test_unavailable_without_transaction_ids(self, client, owner, shared_sheets):
        rows = [["Date", "Product", "Sales"]] + [[(START + timedelta(days=i)).isoformat(), "Pen", 10.0] for i in range(30)]
        load(client, shared_sheets, "1NoTransactions1-shared", rows)
        for response in (client.get("/api/ml/market-basket"), client.post("/api/ml/market-basket", json={})):
            assert response.json()["status"] == "UNAVAILABLE"
            assert response.json()["message"] == "Transaction ID was not detected."

    @pytest.mark.parametrize("payload", [{"min_support": 0}, {"min_confidence": 1.5}, {"min_lift": 0.5}, {"algorithm": "eclat"}])
    def test_invalid_thresholds(self, client, retail, payload):
        assert client.post("/api/ml/market-basket", json=payload).status_code == 422


class TestCustomerSegmentation:
    def test_rfm_and_segments(self, client, retail):
        response = client.post("/api/ml/customer-segmentation", json={})
        body = response.json()
        assert response.status_code == 202 and body["status"] == "COMPLETED"
        result = body["result"]

        spend: dict[str, float] = defaultdict(float)
        last: dict[str, str] = {}
        orders: dict[str, set[str]] = defaultdict(set)
        for row in RETAIL[1:]:
            spend[row[6]] += row[5]
            last[row[6]] = max(last.get(row[6], ""), row[0])
            orders[row[6]].add(row[1])
        assert result["rfm"]["customers"] == len(spend) == body["metrics"]["customers"]
        assert result["rfm"]["reference_date"] == max(row[0] for row in RETAIL[1:])
        assert result["rfm"]["frequency_basis"] == "transactions"
        top = result["top_customers"][0]
        best = max(spend, key=spend.get)
        assert (top["customer"], top["monetary"]) == (best, round(spend[best], 2))
        assert top["frequency"] == len(orders[best]) and top["last_purchase"] == last[best]
        assert top["recency_days"] == (date.fromisoformat(result["rfm"]["reference_date"]) - date.fromisoformat(last[best])).days

        assert result["clustered"] is True and body["model"]["key"] == "kmeans"
        assert 2 <= body["metrics"]["clusters"] <= 6 and body["metrics"]["silhouette"] > 0.25
        assert sum(segment["customers"] for segment in result["segments"]) == len(spend)
        # The eight regulars buy far more often than anyone else, and the model puts them together
        # in a group whose name says what its numbers show.
        frequent = max(result["segments"], key=lambda segment: segment["median_frequency"])
        assert frequent["levels"] == {**frequent["levels"], "frequency": "high", "monetary": "high"}
        assert frequent["label"] == "High-value customers" and 8 <= frequent["customers"] < len(spend) / 2
        regulars = [row for row in result["top_customers"] if row["customer"].startswith("R")]
        assert len(regulars) == 8 and {row["segment"] for row in regulars} == {"High-value customers"}
        assert result["silhouette"]["quality"] in ("weak", "reasonable", "strong") and result["silhouette"]["interpretation"]
        assert client.get("/api/ml/customer-segmentation").json() == body

    def test_never_invented_without_customer_ids(self, client, bakery, db):
        for response in (client.get("/api/ml/customer-segmentation"), client.post("/api/ml/customer-segmentation", json={})):
            body = response.json()
            assert response.status_code == 200
            assert (body["status"], body["available"], body["result"]) == ("UNAVAILABLE", False, None)
            assert body["message"] == "Customer ID was not detected."
        assert db.scalar(select(func.count(MLResult.id))) == 0

    def test_too_few_customers(self, client, owner, shared_sheets):
        rows = [["Date", "Sales", "Customer_ID"]] + [
            [(START + timedelta(days=i)).isoformat(), 50.0, f"C{i % 4}"] for i in range(30)
        ]
        load(client, shared_sheets, "1FewCustomers001-shared", rows)
        body = client.post("/api/ml/customer-segmentation", json={}).json()
        assert (body["status"], body["message"]) == ("UNAVAILABLE", "Needs at least 10 customers; this dataset has 4.")

    def test_invalid_cluster_count(self, client, retail):
        assert client.post("/api/ml/customer-segmentation", json={"clusters": 1}).status_code == 422
        assert client.post("/api/ml/customer-segmentation", json={"clusters": 9}).status_code == 422


class TestBackgroundExecution:
    def test_thread_runner_runs_jobs_off_the_calling_thread(self):
        done, seen = threading.Event(), []
        runner = ThreadJobRunner(max_workers=1)
        runner.submit(lambda: (seen.append(threading.current_thread().name), done.set()))
        assert done.wait(timeout=5)
        assert seen[0].startswith("bizlytics-ml") and seen[0] != threading.current_thread().name

    def test_a_queued_run_returns_at_once_and_finishes_in_the_background(self, client, app, bakery, monkeypatch):
        release = threading.Event()
        original = forecasting_service.run

        def slow(*args, **kwargs):
            release.wait(timeout=10)  # the model is "training" until the test lets it finish
            return original(*args, **kwargs)

        monkeypatch.setattr(forecasting_service, "run", slow)
        runner = ThreadJobRunner(max_workers=1)
        app.dependency_overrides[get_job_runner] = lambda: runner

        started = time.perf_counter()
        response = client.post("/api/ml/forecast", json={})
        assert time.perf_counter() - started < 5  # did not wait for training
        assert response.status_code == 202 and response.json()["status"] in ("PENDING", "RUNNING")
        assert response.json()["result"] is None
        # The API stays responsive while the model trains.
        assert client.get("/api/dashboard/summary").status_code == 200
        assert client.get("/api/ml/forecast").json()["status"] in ("PENDING", "RUNNING")

        release.set()
        deadline = time.time() + 20
        while time.time() < deadline:
            body = client.get("/api/ml/forecast").json()
            if body["status"] == "COMPLETED":
                break
            time.sleep(0.05)
        assert body["status"] == "COMPLETED" and len(body["result"]["forecast"]) == 7


class TestTenantIsolation:
    @pytest.fixture
    def tenants(self, make_client, shared_sheets):
        alice, bob = make_client(), make_client()
        alice_session = register(alice, email="alice@example.com", business_name="Alice Retail")
        bob_session = register(bob, email="bob@example.com", business_name="Bob Bakery")
        return {
            "alice": alice,
            "bob": bob,
            "alice_source": load(alice, shared_sheets, "1AliceRetail0001-shared", RETAIL, name="Alice Retail sales"),
            "bob_source": load(bob, shared_sheets, "1BobBakery000001-shared", BAKERY, "day_first"),
            "alice_business": alice_session["business"]["id"],
            "bob_business": bob_session["business"]["id"],
        }

    GETS = ["/api/ml/forecast", "/api/ml/anomalies", "/api/ml/products", "/api/ml/market-basket", "/api/ml/customer-segmentation"]
    POSTS = ["/api/ml/forecast", "/api/ml/market-basket", "/api/ml/customer-segmentation"]

    def test_another_tenants_dataset_does_not_exist(self, tenants, db):
        for path in self.GETS:
            response = tenants["bob"].get(path, params={"data_source_id": tenants["alice_source"]})
            assert response.status_code == 404, path
            assert response.json()["error"]["code"] == "NOT_FOUND" and "Retail" not in response.text
        for path in self.POSTS:
            response = tenants["bob"].post(path, json={"data_source_id": tenants["alice_source"]})
            assert response.status_code == 404, path
        assert db.scalar(select(func.count(MLResult.id))) == 0  # nothing was computed on Alice's data

    def test_results_stay_with_their_owner(self, tenants, db):
        tenants["alice"].get("/api/ml/anomalies")
        tenants["alice"].post("/api/ml/market-basket", json={})
        rows = db.scalars(select(MLResult)).all()
        assert len(rows) == 2 and {row.business_id for row in rows} == {tenants["alice_business"]}
        # Bob's default dataset is his own, and he sees none of Alice's results.
        assert tenants["bob"].get("/api/ml/market-basket").json()["status"] == "NOT_RUN"
        bob_anomalies = tenants["bob"].get("/api/ml/anomalies").json()
        assert bob_anomalies["dataset"]["data_source_id"] == tenants["bob_source"]
        assert bob_anomalies["metrics"]["periods"] == 45

    def test_a_product_from_another_tenant_cannot_be_forecast(self, tenants, db):
        coffee = db.scalar(select(Product).where(Product.name == "Coffee"))
        assert coffee.business_id == tenants["alice_business"]
        response = tenants["bob"].post("/api/ml/forecast", json={"product_id": coffee.id})
        assert response.status_code == 404
        assert db.scalar(select(func.count(MLResult.id))) == 0

    def test_a_stored_result_with_a_foreign_owner_is_never_served(self, tenants, db):
        """Defence in depth: a row for Alice's dataset but tagged with Bob's business is ignored."""
        tenants["alice"].post("/api/ml/market-basket", json={})
        row = db.scalar(select(MLResult))
        row.business_id = tenants["bob_business"]
        db.commit()
        assert tenants["alice"].get("/api/ml/market-basket").json()["status"] == "NOT_RUN"

    def test_requires_sign_in(self, make_client):
        anonymous = make_client()
        for path in self.GETS:
            assert anonymous.get(path).status_code == 401
        for path in self.POSTS:
            assert anonymous.post(path, json={}).status_code == 401
