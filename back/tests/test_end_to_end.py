"""The whole product, start to finish, through the HTTP API — for two different businesses.

    register -> login -> paste a shared sheet link -> import -> profile -> clean -> store
        -> dashboard -> capability detection -> ML analytics -> AI insights -> ask -> sync
        -> dashboard refresh

Dataset A is a bakery whose sheet has no Customer ID; Dataset B is a stationery shop
whose sheet has one. The same code handles both, and each gets exactly the analytics
its columns support: "the system adapts to the data".

The Google Sheet shared "Anyone with the link" is the in-memory stand-in (see conftest:
``shared_sheets``), read by the app's real link reader; everything else — database,
pipeline, models, insight generation — is the real thing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
from sqlalchemy import func, select

from app.models import Customer, MLResult, SalesTransaction
from tests.conftest import STRONG_PASSWORD
from tests.datasets import bakery_sheet, stationery_sheet, totals

CUSTOMER_REASON = "Customer ID was not detected."


@dataclass
class Journey:
    name: str
    email: str
    business: str
    sheet_key: str
    # How the owner says dates like 03/04/2026 are to be read: "auto", "day_first" or "month_first".
    date_order: str
    rows: list[list[Any]]
    new_rows: list[list[Any]]
    has_customers: bool
    # A duplicate of an existing row and a row with no usable date, appended to the sheet before the import.
    messy: list[list[Any]] = field(default_factory=list)


BAKERY = bakery_sheet()
STATIONERY = stationery_sheet()
JOURNEYS = [
    Journey(
        name="Dataset A: bakery without Customer ID",
        email="olivia@bakery.example.com",
        business="Olivia's Bakery",
        sheet_key="1BakerySales2026-shared",
        date_order="day_first",
        rows=BAKERY,
        new_rows=[["15/02/2026", "T9001", "Baguette", "Bread", 3, 12.0], ["15/02/2026", "T9001", "Latte", "Beverages", 2, 8.5],
                  ["16/02/2026", "T9002", "Croissant", "Pastry", 4, 13.0]],
        has_customers=False,
        messy=[list(BAKERY[3]), ["someday", "T9999", "Baguette", "Bread", 1, 4.0]],
    ),
    Journey(
        name="Dataset B: stationery with Customer ID",
        email="sam@stationery.example.com",
        business="Sam's Stationery",
        sheet_key="1StationerySales1-shared",
        date_order="auto",
        rows=STATIONERY,
        new_rows=[["2026-03-02", "INV-9001", "Notebook A5", "Paper", 5, 16.0, "C001"],
                  ["2026-03-02", "INV-9001", "Gel Pen Blue", "Writing", 10, 12.0, "C001"],
                  ["2026-03-03", "INV-9002", "Stapler", "Office", 1, 8.75, "C031"]],
        has_customers=True,
        messy=[list(STATIONERY[3]), ["someday", "INV-9999", "Stapler", "Office", 1, 8.75, "C002"]],
    ),
]  # fmt: skip


@pytest.mark.parametrize("journey", JOURNEYS, ids=[journey.name for journey in JOURNEYS])
def test_a_real_user_can_go_from_sign_up_to_synchronised_insights(journey, make_client, shared_sheets, db):
    client = make_client()
    amount = 5
    sheet = [*journey.rows, *journey.messy]
    # The owner shares the sheet as "Anyone with the link" and copies its address.
    link = shared_sheets.add(journey.sheet_key, sheet)

    # --- Register, then sign in again on a fresh browser session ---------------------------------
    registered = client.post("/api/auth/register", json={
        "full_name": "Test Owner", "business_name": journey.business, "email": journey.email, "password": STRONG_PASSWORD,
    })  # fmt: skip
    assert registered.status_code == 201 and registered.json()["user"]["role"] == "USER"
    assert client.post("/api/auth/logout").status_code == 204
    assert client.get("/api/auth/me").status_code == 401
    session = client.post("/api/auth/login", json={"email": journey.email, "password": STRONG_PASSWORD}).json()
    assert session["business"]["business_name"] == journey.business
    assert session["onboarding"] == {
        "has_data_source": False, "has_successful_import": False, "latest_data_source_id": None,
    }  # fmt: skip

    # --- Paste the shared sheet link: the data source is created and imported at once -------------------
    response = client.post("/api/data-sources/link", json={"url": link, "name": "Sales 2026", "date_order": journey.date_order})
    assert response.status_code == 201, response.text
    imported = response.json()
    source = imported["data_source"]
    source_id = source["id"]
    assert (source["provider"], source["spreadsheet_id"], source["spreadsheet_name"], source["sheet_id"], source["sheet_name"]) == (
        "SHEET_LINK", journey.sheet_key, "Sales 2026", 0, "Sheet"
    )  # fmt: skip
    assert source["connection_status"] == "CONNECTED" and source["spreadsheet_url"] == link
    # Read once, over the public CSV export — no Google sign-in involved.
    assert shared_sheets.requests == [f"https://docs.google.com/spreadsheets/d/{journey.sheet_key}/export?format=csv&gid=0"]
    assert client.get("/api/auth/me").json()["onboarding"] == {
        "has_data_source": True, "has_successful_import": True, "latest_data_source_id": source_id,
    }  # fmt: skip

    # --- The import: read, profile, map, clean, store ---------------------------------------------------
    assert imported["processing"] == {
        "status": "COMPLETED", "rows_received": len(sheet) - 1, "rows_accepted": len(journey.rows) - 1, "rows_rejected": 2,
        "health_score": imported["processing"]["health_score"], "missing_fields": [], "dropped_overrides": [], "error": None,
    }  # fmt: skip

    profile = client.get(f"/api/data-sources/{source_id}/profile").json()
    mapped = {item["field"]: item["column"] for item in profile["mapping"] if item["method"] != "none"}
    assert mapped == {
        "date": "Date", "transaction_id": "Transaction_ID", "product": "Product", "category": "Category",
        "quantity": "Quantity", "sales_amount": "Sales_Amount", **({"customer_id": "Customer_ID"} if journey.has_customers else {}),
    }  # fmt: skip
    assert profile["row_count"] == len(sheet) - 1 and profile["duplicate_row_count"] == 1

    quality = client.get(f"/api/data-sources/{source_id}/quality").json()
    assert (quality["rows_accepted"], quality["duplicate_rows"], quality["invalid_records"]) == (len(journey.rows) - 1, 1, 1)
    set_aside = client.get(f"/api/data-sources/{source_id}/rejected-rows").json()
    assert set_aside["total"] == 2 and {row["row_number"] for row in set_aside["items"]} == {len(sheet) - 1, len(sheet)}
    assert db.scalar(select(func.count(SalesTransaction.id))) == len(journey.rows) - 1
    assert (db.scalar(select(func.count(Customer.id))) > 0) is journey.has_customers

    # --- Dashboard: "what happened?" -------------------------------------------------------------------
    expected = totals(journey.rows, amount=amount, transaction=1, quantity=4, product=2)
    summary = client.get("/api/dashboard/summary").json()
    assert summary["dataset"]["data_source_id"] == source_id
    assert summary["metrics"]["total_revenue"]["value"] == expected["revenue"]
    assert summary["metrics"]["total_transactions"]["value"] == expected["transactions"]
    assert summary["metrics"]["product_count"]["value"] == expected["products"]
    customers_metric = summary["metrics"]["customer_count"]
    customers_chart = client.get("/api/dashboard/customers").json()
    if journey.has_customers:
        assert customers_metric["available"] and customers_metric["value"] == len({row[6] for row in journey.rows[1:]})
        assert customers_chart["available"] and customers_chart["items"]
    else:
        assert customers_metric == {"available": False, "value": None, "reason": CUSTOMER_REASON}
        assert (customers_chart["available"], customers_chart["reason"], customers_chart["items"]) == (False, CUSTOMER_REASON, [])

    # --- Capability detection --------------------------------------------------------------------------
    capabilities = client.get("/api/ml/capabilities").json()
    flags = capabilities["flags"]
    assert all(flags[key] for key in ("revenue_analysis", "sales_trends", "forecasting", "anomaly_detection",
                                      "product_analysis", "category_analysis", "market_basket"))  # fmt: skip
    for key in ("customer_analytics", "customer_segmentation", "rfm_analysis"):
        assert flags[key] is journey.has_customers, key
    modules = {module["key"]: module for module in capabilities["modules"]}
    assert modules["customer_segmentation"]["available"] is journey.has_customers
    assert modules["customer_segmentation"]["reason"] == (None if journey.has_customers else CUSTOMER_REASON)

    # --- ML analytics: every applicable analysis runs; the inapplicable one says why --------------------
    forecast = client.post("/api/ml/forecast", json={}).json()
    assert forecast["status"] == "COMPLETED" and forecast["model"]["name"] and len(forecast["result"]["forecast"]) == 7
    assert forecast["metrics"]["rmse"] > 0
    assert client.get("/api/ml/anomalies").json()["status"] == "COMPLETED"
    products = client.get("/api/ml/products").json()
    assert products["status"] == "COMPLETED" and products["result"]["total_products"] == expected["products"]
    assert client.post("/api/ml/market-basket", json={}).json()["status"] == "COMPLETED"
    segmentation = client.post("/api/ml/customer-segmentation", json={}).json()
    if journey.has_customers:
        assert segmentation["status"] == "COMPLETED" and segmentation["result"]["rfm"]["customers"] == customers_metric["value"]
    else:
        assert (segmentation["status"], segmentation["available"], segmentation["result"]) == ("UNAVAILABLE", False, None)
        assert segmentation["message"] == CUSTOMER_REASON

    # --- AI insights: "what should the business consider doing?" ----------------------------------------
    insights = client.post("/api/ai/insights", json={}).json()
    assert insights["status"] == "COMPLETED" and insights["insights"]
    types = {insight["type"] for insight in insights["insights"]}
    assert {"FORECAST", "PRODUCT_PERFORMANCE"} <= types
    assert ("CUSTOMER_SEGMENT" in types) is journey.has_customers
    cannot = {item["type"]: item["reason"] for item in insights["unavailable"]}
    if journey.has_customers:
        assert "CUSTOMER_SEGMENT" not in cannot
    else:
        assert cannot == {"CUSTOMER_SEGMENT": f"Customer segmentation is unavailable for this dataset. {CUSTOMER_REASON}"}
    assert all(insight["evidence"] and insight["source"] for insight in insights["insights"])
    # The insights were written from the results computed above, not from retrained models.
    assert client.get("/api/ml/forecast").json()["completed_at"] == forecast["completed_at"]

    # --- Ask Bizlytics ---------------------------------------------------------------------------------
    answer = client.post("/api/ai/ask", json={"question": "What does the forecast indicate?"}).json()
    assert [item["id"] for item in answer["evidence"]][:1] == ["forecast.total"]
    assert f"{forecast['result']['total_forecast']:,.2f}" in answer["answer"]
    about_customers = client.post("/api/ai/ask", json={"question": "Who are my best customers?"}).json()
    if journey.has_customers:
        assert about_customers["insufficient"] is False and "customers were identified" in about_customers["answer"]
    else:
        assert about_customers["insufficient"] is True
        assert about_customers["answer"] == f"Customer segmentation is unavailable for this dataset. {CUSTOMER_REASON}"

    # --- Sync: new sales arrive in the sheet --------------------------------------------------------------
    unchanged = client.post(f"/api/data-sources/{source_id}/sync").json()
    assert (unchanged["status"], unchanged["latest"]["changed"]) == ("SUCCESS", False)

    shared_sheets.values[(journey.sheet_key, 0)] = [*sheet, *journey.new_rows]
    synced = client.post(f"/api/data-sources/{source_id}/sync").json()
    run = synced["latest"]
    assert (synced["status"], run["changed"], run["new_rows"], run["updated_rows"], run["removed_rows"]) == (
        "SUCCESS", True, len(journey.new_rows), 0, 0
    )  # fmt: skip
    assert (run["duplicate_rows"], run["failed_rows"]) == (1, 1)  # the two messy rows are still set aside
    assert "insights" in run["analytics"]["recalculated"] and "forecast" in run["analytics"]["recalculated"]

    # --- Dashboard refresh: every layer now describes the new data -----------------------------------------
    after = totals([*journey.rows, *journey.new_rows], amount=amount, transaction=1)
    refreshed = client.get("/api/dashboard/summary").json()
    assert refreshed["metrics"]["total_revenue"]["value"] == after["revenue"] > expected["revenue"]
    assert refreshed["metrics"]["total_transactions"]["value"] == after["transactions"]
    assert refreshed["date_range"]["end"] == ("2026-02-16" if not journey.has_customers else "2026-03-03")

    new_forecast = client.get("/api/ml/forecast").json()
    assert new_forecast["status"] == "COMPLETED" and new_forecast["completed_at"] > forecast["completed_at"]
    assert new_forecast["result"]["data_used"]["end"] == refreshed["date_range"]["end"]
    new_insights = client.get("/api/ai/insights").json()
    assert new_insights["status"] == "COMPLETED" and new_insights["generated_at"] > insights["generated_at"]
    assert f"{after['revenue']:,.2f}" in client.post("/api/ai/ask", json={"question": "What is my total revenue?"}).json()["answer"]

    # Nothing of this business is visible to another one.
    stranger = make_client()
    stranger.post("/api/auth/register", json={
        "full_name": "Someone Else", "business_name": "Another Shop", "email": "else@example.com", "password": STRONG_PASSWORD,
    })  # fmt: skip
    assert stranger.get("/api/data-sources").json() == []
    for path in (f"/api/data-sources/{source_id}", f"/api/dashboard/summary?data_source_id={source_id}",
                 f"/api/ml/forecast?data_source_id={source_id}", f"/api/ai/insights?data_source_id={source_id}",
                 f"/api/data-sources/{source_id}/sync"):  # fmt: skip
        assert stranger.get(path).status_code == 404, path
    assert db.scalar(select(func.count(MLResult.id))) >= 4
