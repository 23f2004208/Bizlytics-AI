"""End-to-end Phase 2 pipeline through the HTTP API (sheets shared by link over a mocked transport, real database)."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

import pytest
from sqlalchemy import func, select

from app.models import Business, DataImport, DataSource, DataSourceProvider, ProcessingStatus, SalesTransaction
from app.services import data_source_service, ingestion_service
from app.services.source_gateway import source_gateway
from tests.conftest import connect_sheet, register
from tests.datasets import MESSY_EXPECTED, MESSY_SHEET, bakery_sheet, stationery_sheet, totals


@pytest.fixture
def owner(client):
    return register(client)


def load_sheet(client, shared_sheets, key, rows, *, date_order="auto"):
    """Share ``rows`` by link and add the sheet, which imports and processes it at once."""
    body = connect_sheet(client, shared_sheets, key, rows, date_order=date_order)
    return body["data_source"]["id"], body


BAKERY = bakery_sheet()
STATIONERY = stationery_sheet()


class TestImportRunsThePipeline:
    def test_import_returns_processing_summary(self, client, owner, shared_sheets):
        _, body = load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        assert body["processing"] == {
            "status": "COMPLETED",
            "rows_received": len(BAKERY) - 1,
            "rows_accepted": len(BAKERY) - 1,
            "rows_rejected": 0,
            "health_score": 100,
            "missing_fields": [],
            "dropped_overrides": [],
            "error": None,
        }
        assert body["data_source"]["latest_import"]["processing_status"] == "COMPLETED"

    def test_canonical_records_are_stored(self, client, owner, shared_sheets, db):
        source_id, _ = load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        rows = db.scalars(select(SalesTransaction).order_by(SalesTransaction.source_row_number)).all()
        assert len(rows) == len(BAKERY) - 1
        first = rows[0]
        raw = BAKERY[1]
        day, month, year = (int(part) for part in raw[0].split("/"))
        assert first.sale_date == date(year, month, day)
        assert first.transaction_ref == raw[1]
        assert first.category == raw[3]
        assert first.quantity == raw[4]
        assert first.sales_amount == raw[5]
        assert first.customer_id is None and first.location is None
        assert {r.business_id for r in rows} == {owner["business"]["id"]}
        assert {r.data_source_id for r in rows} == {source_id}

    def test_reimport_replaces_records_instead_of_duplicating(self, client, owner, shared_sheets, db):
        source_id, _ = load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        assert client.post(f"/api/data-sources/{source_id}/import").status_code == 200
        latest = db.scalar(select(func.max(DataImport.id)))
        assert db.scalar(select(func.count(SalesTransaction.id))) == len(BAKERY) - 1
        assert {r for r in db.scalars(select(SalesTransaction.data_import_id))} == {latest}


class TestAdaptiveCapabilities:
    def test_bakery_and_stationery_get_different_capabilities(self, client, owner, shared_sheets):
        bakery_id, _ = load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        stationery_id, _ = load_sheet(client, shared_sheets, "1StationerySheet-shared", STATIONERY)

        bakery = client.get("/api/ml/capabilities", params={"data_source_id": bakery_id}).json()
        stationery = client.get("/api/ml/capabilities", params={"data_source_id": stationery_id}).json()

        shared = ["revenue_analysis", "sales_trends", "forecasting", "anomaly_detection", "product_analysis",
                  "product_trends", "category_analysis", "market_basket"]  # fmt: skip
        assert all(bakery["flags"][key] and stationery["flags"][key] for key in shared)
        for key in ("customer_analytics", "customer_segmentation", "rfm_analysis"):
            assert stationery["flags"][key] is True
            assert bakery["flags"][key] is False

        reasons = {c["key"]: c["reason"] for c in bakery["capabilities"]}
        assert reasons["customer_segmentation"] == "Customer ID was not detected."
        assert reasons["discount_analysis"] == "Discount was not detected."
        assert reasons["location_analysis"] == "Location was not detected."
        assert reasons["sales_trends"] is None

        detected = {f["field"]: f["detected"] for f in bakery["detected_fields"]}
        assert detected == {
            "date": True, "sales_amount": True, "transaction_id": True, "product": True, "quantity": True,
            "unit_price": False, "category": True, "customer_id": False, "discount": False, "location": False,
        }  # fmt: skip
        assert {f["field"]: f["column"] for f in stationery["detected_fields"]}["customer_id"] == "Customer_ID"

    def test_data_sufficiency_is_explained(self, client, owner, shared_sheets):
        short = bakery_sheet(days=5)
        source_id, _ = load_sheet(client, shared_sheets, "1ShortBakerySheet-shared", short, date_order="day_first")
        capabilities = {c["key"]: c for c in client.get("/api/ml/capabilities", params={"data_source_id": source_id}).json()["capabilities"]}
        assert capabilities["sales_trends"]["available"]
        assert not capabilities["forecasting"]["available"]
        assert capabilities["forecasting"]["reason"] == "Needs at least 21 dates with sales; this dataset has 5."
        assert capabilities["forecasting"]["missing_fields"] == []

    def test_default_dataset_is_the_most_recently_analysed(self, client, owner, shared_sheets):
        load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        stationery_id, _ = load_sheet(client, shared_sheets, "1StationerySheet-shared", STATIONERY)
        assert client.get("/api/ml/capabilities").json()["dataset"]["data_source_id"] == stationery_id


class TestDashboard:
    def test_summary_matches_independent_totals(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        expected = totals(BAKERY, amount=5, transaction=1, quantity=4, product=2)
        body = client.get("/api/dashboard/summary", params={"data_source_id": source_id}).json()
        metrics = body["metrics"]

        assert metrics["total_revenue"]["value"] == expected["revenue"]
        assert metrics["total_transactions"]["value"] == expected["transactions"]
        assert metrics["total_quantity"]["value"] == expected["quantity"]
        assert metrics["product_count"]["value"] == expected["products"]
        assert metrics["sales_records"]["value"] == expected["records"]
        assert metrics["average_transaction_value"]["value"] == round(expected["revenue"] / expected["transactions"], 2)
        assert body["date_range"] == {"start": "2026-01-01", "end": "2026-02-14", "days_with_sales": 45, "span_days": 45}
        assert body["quality"]["health_score"] == 100

    def test_metrics_without_data_are_unavailable_not_invented(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        metrics = client.get("/api/dashboard/summary", params={"data_source_id": source_id}).json()["metrics"]
        assert metrics["customer_count"] == {"available": False, "value": None, "reason": "Customer ID was not detected."}
        assert metrics["location_count"]["available"] is False
        assert metrics["total_discount"]["available"] is False

    def test_transactions_fallback_is_labelled_when_no_transaction_id(self, client, owner, shared_sheets):
        rows = [["Date", "Product", "Sales"]] + [[f"2026-01-{d:02d}", "Pen", 10.0] for d in range(1, 11)]
        source_id, _ = load_sheet(client, shared_sheets, "1NoTransactions1-shared", rows)
        metrics = client.get("/api/dashboard/summary", params={"data_source_id": source_id}).json()["metrics"]
        assert metrics["total_transactions"]["available"] is False
        assert metrics["total_transactions"]["reason"] == "Transaction ID was not detected."
        assert metrics["average_transaction_value"]["fallback"] == {"label": "Average per sales record", "value": 10.0}

    def test_sales_trend_sums_to_total_revenue(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        expected = totals(BAKERY, amount=5, transaction=1)
        trend = client.get("/api/dashboard/sales-trend", params={"data_source_id": source_id}).json()
        assert trend["granularity"] == "day"
        assert len(trend["points"]) == 45
        assert round(sum(p["revenue"] for p in trend["points"]), 2) == expected["revenue"]
        assert sum(p["transactions"] for p in trend["points"]) == expected["transactions"]

        weekly = client.get("/api/dashboard/sales-trend", params={"data_source_id": source_id, "granularity": "week"}).json()
        assert weekly["granularity"] == "week"
        assert weekly["points"][0]["period"] == "2025-12-29"  # Monday of the week containing 1 Jan 2026
        assert round(sum(p["revenue"] for p in weekly["points"]), 2) == expected["revenue"]

        monthly = client.get("/api/dashboard/sales-trend", params={"data_source_id": source_id, "granularity": "month"}).json()
        assert [p["period"] for p in monthly["points"]] == ["2026-01-01", "2026-02-01"]

    def test_top_products_match_independent_ranking(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        revenue_by_product: dict[str, float] = defaultdict(float)
        for row in BAKERY[1:]:
            revenue_by_product[row[2]] += row[5]
        ranking = sorted(revenue_by_product.items(), key=lambda item: (-item[1], item[0]))

        body = client.get("/api/dashboard/products", params={"data_source_id": source_id, "limit": 3}).json()
        assert body["available"] is True
        assert [(i["name"], i["revenue"]) for i in body["items"]] == [(n, round(r, 2)) for n, r in ranking[:3]]
        assert body["total"] == 10
        assert body["others"]["count"] == 7
        assert round(sum(i["share"] for i in body["items"]) + body["others"]["share"], 2) == 1.0

    def test_categories_and_unavailable_breakdowns(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        categories = client.get("/api/dashboard/categories", params={"data_source_id": source_id}).json()
        assert [i["name"] for i in categories["items"]] and {i["name"] for i in categories["items"]} == {
            "Bread", "Pastry", "Cakes", "Beverages"
        }  # fmt: skip
        locations = client.get("/api/dashboard/locations", params={"data_source_id": source_id}).json()
        assert locations == {**locations, "available": False, "reason": "Location was not detected.", "items": []}
        customers = client.get("/api/dashboard/customers", params={"data_source_id": source_id}).json()
        assert customers["available"] is False

    def test_distribution_counts_every_transaction(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, date_order="day_first")
        body = client.get("/api/dashboard/distribution", params={"data_source_id": source_id}).json()
        expected = totals(BAKERY, amount=5, transaction=1)
        assert body["basis"] == "transaction"
        assert body["count"] == expected["transactions"]
        assert sum(b["count"] for b in body["bins"]) == expected["transactions"]
        assert body["bins"][0]["start"] <= body["min"] and body["bins"][-1]["end"] >= body["max"]

    def test_revenue_growth_compares_trailing_windows(self, client, owner, shared_sheets):
        start = date(2026, 1, 1)
        rows = [["Date", "Sales"]] + [
            [(start + timedelta(days=i)).isoformat(), 10.0 if i < 30 else 15.0] for i in range(60)
        ]
        source_id, _ = load_sheet(client, shared_sheets, "1GrowthSheet0001-shared", rows)
        growth = client.get("/api/dashboard/summary", params={"data_source_id": source_id}).json()["metrics"]["revenue_growth"]
        assert growth["available"] is True
        assert growth["window_days"] == 30
        assert growth["current_period"]["revenue"] == 450.0
        assert growth["previous_period"]["revenue"] == 300.0
        assert growth["value"] == 0.5

    def test_short_history_has_no_growth_metric(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1ShortBakerySheet-shared", bakery_sheet(days=5), date_order="day_first")
        growth = client.get("/api/dashboard/summary", params={"data_source_id": source_id}).json()["metrics"]["revenue_growth"]
        assert growth["available"] is False
        assert "at least 14 days" in growth["reason"]

    def test_no_dataset_yet(self, client, owner):
        response = client.get("/api/dashboard/summary")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "NO_DATASET"


class TestQualityProfileAndQuarantine:
    def test_quality_report_for_messy_sheet(self, client, owner, shared_sheets):
        source_id, body = load_sheet(client, shared_sheets, "1MessyCafeSheet1-shared", MESSY_SHEET)
        assert body["processing"]["rows_rejected"] == MESSY_EXPECTED["duplicates"] + MESSY_EXPECTED["invalid"]
        quality = client.get(f"/api/data-sources/{source_id}/quality").json()
        assert quality["rows_received"] == MESSY_EXPECTED["received"]
        assert quality["rows_accepted"] == MESSY_EXPECTED["accepted"]
        assert quality["duplicate_rows"] == 1
        assert quality["invalid_records"] == 4
        assert quality["health_label"] == "Fair"
        assert client.get("/api/data/quality").json()["health_score"] == quality["health_score"]
        summary = client.get("/api/dashboard/summary").json()
        assert summary["metrics"]["total_revenue"]["value"] == MESSY_EXPECTED["revenue"]
        assert summary["currency"] == "INR"

    def test_rejected_rows_endpoint(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1MessyCafeSheet1-shared", MESSY_SHEET)
        body = client.get(f"/api/data-sources/{source_id}/rejected-rows").json()
        assert body["total"] == 5
        assert body["columns"][0] == "Order Date"
        assert [(r["row_number"], r["reasons"][0]["code"]) for r in body["items"]] == [
            (4, "DUPLICATE_ROW"), (6, "INVALID_DATE"), (7, "MISSING_DATE"), (8, "MISSING_SALES_AMOUNT"),
            (12, "INVALID_SALES_AMOUNT"),
        ]  # fmt: skip

    def test_profile_endpoint(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1MessyCafeSheet1-shared", MESSY_SHEET)
        profile = client.get(f"/api/data-sources/{source_id}/profile").json()
        assert profile["row_count"] == 11 and profile["column_count"] == 8
        assert {m["field"]: m["column"] for m in profile["mapping"]}["sales_amount"] == "Total Amount (₹)"
        assert profile["date_parsing"]["order"] == "dmy"
        assert profile["currency"] == "INR"
        assert client.get("/api/data/profile").json()["dataset"]["data_source_id"] == source_id


class TestMappingCorrections:
    UNNAMED = [["Col A", "Takings", "Item"]] + [[f"0{d}/01/2026", 100 + d, "Bun"] for d in range(1, 8)]

    def test_dataset_without_sales_column_needs_mapping(self, client, owner, shared_sheets):
        source_id, body = load_sheet(client, shared_sheets, "1UnnamedSheet001-shared", self.UNNAMED, date_order="day_first")
        assert body["processing"]["status"] == "NEEDS_MAPPING"
        assert body["processing"]["missing_fields"] == ["Sales Amount"]

        response = client.get("/api/dashboard/summary", params={"data_source_id": source_id})
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "DATASET_NEEDS_MAPPING"
        capabilities = client.get("/api/ml/capabilities", params={"data_source_id": source_id}).json()
        assert not any(c["available"] for c in capabilities["capabilities"])
        assert {c["key"]: c["reason"] for c in capabilities["capabilities"]}["revenue_analysis"] == (
            "Sales Amount was not detected."
        )

    def test_manual_mapping_reprocesses_without_calling_google(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1UnnamedSheet001-shared", self.UNNAMED, date_order="day_first")
        requests_before = len(shared_sheets.requests)

        response = client.put(f"/api/data-sources/{source_id}/mapping", json={"overrides": {"sales_amount": "Takings"}})

        assert response.status_code == 200
        fields = {f["field"]: f for f in response.json()["fields"]}
        assert (fields["sales_amount"]["column"], fields["sales_amount"]["method"]) == ("Takings", "manual")
        assert fields["date"]["column"] == "Col A"
        assert response.json()["overrides"] == {"sales_amount": "Takings"}
        assert len(shared_sheets.requests) == requests_before  # the sheet was not read again
        summary = client.get("/api/dashboard/summary", params={"data_source_id": source_id}).json()
        assert summary["metrics"]["total_revenue"]["value"] == sum(100 + d for d in range(1, 8))
        assert summary["date_range"]["start"] == "2026-01-01"  # day-first

    def test_turning_off_a_field_updates_capabilities(self, client, owner, shared_sheets):
        source_id, _ = load_sheet(client, shared_sheets, "1MessyCafeSheet1-shared", MESSY_SHEET)
        assert client.get("/api/ml/capabilities").json()["flags"]["location_analysis"] is True
        client.put(f"/api/data-sources/{source_id}/mapping", json={"overrides": {"location": None}})
        capabilities = client.get("/api/ml/capabilities").json()
        assert capabilities["flags"]["location_analysis"] is False
        reason = {c["key"]: c["reason"] for c in capabilities["capabilities"]}["location_analysis"]
        assert reason == "Location is turned off in your column mapping."
        metrics = client.get("/api/dashboard/summary").json()["metrics"]
        assert metrics["location_count"]["reason"] == "Location is turned off in your column mapping."

    @pytest.mark.parametrize(
        ("overrides", "code"),
        [
            ({"sales_amount": "Nope"}, "INVALID_MAPPING"),
            ({"sales_amount": "Qty", "quantity": "Qty"}, "INVALID_MAPPING"),
            ({"profit": "Qty"}, "VALIDATION_ERROR"),
        ],
    )
    def test_invalid_mapping_is_rejected_and_nothing_saved(self, client, owner, shared_sheets, db, overrides, code):
        source_id, _ = load_sheet(client, shared_sheets, "1MessyCafeSheet1-shared", MESSY_SHEET)
        response = client.put(f"/api/data-sources/{source_id}/mapping", json={"overrides": overrides})
        assert response.json()["error"]["code"] == code
        assert db.get(DataSource, source_id).mapping_overrides is None


class TestPhase1Imports:
    def test_import_made_before_phase_2_can_be_processed(self, client, owner, shared_sheets, db, settings):
        url = shared_sheets.add("1BakerySheet0001-shared", BAKERY)
        source = data_source_service.create_simple_source(
            db, db.get(Business, owner["business"]["id"]), DataSourceProvider.SHEET_LINK,
            key="1BakerySheet0001-shared", name="Bakery", sheet_name="Sheet", locale="en_IN", url=url,
        )  # fmt: skip
        # Raw import only, exactly as Phase 1 did it.
        with source_gateway(source) as gateway:
            ingestion_service.run_import(db, source, gateway, settings)
        assert client.get("/api/dashboard/summary").json()["error"]["code"] == "NO_DATASET"

        response = client.post(f"/api/data-sources/{source.id}/process")
        assert response.status_code == 200
        assert response.json()["status"] == "COMPLETED"
        assert client.get("/api/dashboard/summary").status_code == 200
        data_import = db.scalar(select(DataImport))
        db.refresh(data_import)
        assert data_import.processing_status == ProcessingStatus.COMPLETED
