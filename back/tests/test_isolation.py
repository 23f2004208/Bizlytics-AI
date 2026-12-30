"""User / business isolation: one account can never see or touch another's data."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select

from app.models import Business, ConnectionStatus, DataSource, RawDataRow
from tests.conftest import SALES_ROWS, connect_sheet, register

ALICE_SHEET = "1AliceSalesSheet-shared"
BOB_SHEET = "1BobSalesSheetXy-shared"


def export_url(key: str) -> str:
    return f"https://docs.google.com/spreadsheets/d/{key}/export?format=csv&gid=0"


@pytest.fixture
def two_tenants(make_client, shared_sheets):
    alice, bob = make_client(), make_client()
    register(alice, email="alice@example.com", business_name="Alice Apparel")
    register(bob, email="bob@example.com", business_name="Bob's Bikes")
    alice_source = connect_sheet(alice, shared_sheets, ALICE_SHEET, SALES_ROWS, name="Alice Sales")["data_source"]
    shared_sheets.add(BOB_SHEET, SALES_ROWS[:2])  # shared, but not added to Bizlytics yet
    return alice, bob, alice_source


def test_each_registration_gets_its_own_business(two_tenants, db):
    businesses = list(db.scalars(select(Business).order_by(Business.id)))
    assert [b.business_name for b in businesses] == ["Alice Apparel", "Bob's Bikes"]
    assert businesses[0].user_id != businesses[1].user_id


def test_other_users_data_source_looks_like_it_does_not_exist(two_tenants):
    _alice, bob, alice_source = two_tenants
    source_id = alice_source["id"]

    assert bob.get("/api/data-sources").json() == []
    for method, path in [
        ("GET", f"/api/data-sources/{source_id}"),
        ("GET", f"/api/data-sources/{source_id}/preview"),
        ("POST", f"/api/data-sources/{source_id}/import"),
        ("GET", f"/api/data-sources/{source_id}/sync"),
        ("POST", f"/api/data-sources/{source_id}/sync"),
        ("POST", f"/api/data-sources/{source_id}/disconnect"),
        ("POST", f"/api/data-sources/{source_id}/reconnect"),
        ("DELETE", f"/api/data-sources/{source_id}"),
    ]:
        response = bob.request(method, path)
        assert response.status_code == 404, (method, path)
        assert response.json()["error"]["code"] == "NOT_FOUND"
        assert "Alice" not in response.text


def test_failed_cross_tenant_requests_leave_data_untouched(two_tenants, db, shared_sheets):
    alice, bob, alice_source = two_tenants
    requests_before = list(shared_sheets.requests)
    bob.delete(f"/api/data-sources/{alice_source['id']}")
    bob.post(f"/api/data-sources/{alice_source['id']}/import")
    bob.post(f"/api/data-sources/{alice_source['id']}/sync")
    bob.post(f"/api/data-sources/{alice_source['id']}/disconnect")

    assert shared_sheets.requests == requests_before  # Alice's sheet was never even read on Bob's behalf
    assert db.scalar(select(func.count(DataSource.id))) == 1
    assert db.scalar(select(func.count(RawDataRow.id))) == 6
    assert db.get(DataSource, alice_source["id"]).connection_status == ConnectionStatus.CONNECTED
    preview = alice.get(f"/api/data-sources/{alice_source['id']}/preview").json()
    assert preview["row_count"] == 6
    assert alice.get(f"/api/data-sources/{alice_source['id']}/sync").json()["history"] == []


def test_each_business_reads_only_its_own_sheet(two_tenants, shared_sheets):
    alice, bob, alice_source = two_tenants
    shared_sheets.requests.clear()
    bob_source = connect_sheet(bob, shared_sheets, BOB_SHEET, SALES_ROWS[:2])["data_source"]
    bob.post(f"/api/data-sources/{bob_source['id']}/sync")
    assert shared_sheets.requests == [export_url(BOB_SHEET)] * 2

    shared_sheets.requests.clear()
    alice.post(f"/api/data-sources/{alice_source['id']}/sync")
    assert shared_sheets.requests == [export_url(ALICE_SHEET)]


def test_same_sheet_connected_by_two_businesses_stays_separate(two_tenants, db, shared_sheets):
    alice, bob, alice_source = two_tenants
    response = bob.post("/api/data-sources/link", json={"url": shared_sheets.url(ALICE_SHEET), "name": "Bob's copy"})
    assert response.status_code == 201, response.text
    bob_source = response.json()["data_source"]
    assert bob_source["id"] != alice_source["id"]
    assert [s["id"] for s in bob.get("/api/data-sources").json()] == [bob_source["id"]]
    assert [s["id"] for s in alice.get("/api/data-sources").json()] == [alice_source["id"]]
    assert alice.get(f"/api/data-sources/{alice_source['id']}").json()["spreadsheet_name"] == "Alice Sales"

    # Bob removing his copy leaves Alice's untouched.
    assert bob.delete(f"/api/data-sources/{bob_source['id']}").status_code == 204
    assert [s["id"] for s in alice.get("/api/data-sources").json()] == [alice_source["id"]]
    assert alice.get(f"/api/data-sources/{alice_source['id']}/preview").json()["row_count"] == 6


def test_onboarding_status_is_per_user(two_tenants):
    alice, bob, alice_source = two_tenants
    assert alice.get("/api/auth/me").json()["onboarding"] == {
        "has_data_source": True, "has_successful_import": True, "latest_data_source_id": alice_source["id"],
    }  # fmt: skip
    assert bob.get("/api/auth/me").json()["onboarding"] == {
        "has_data_source": False, "has_successful_import": False, "latest_data_source_id": None,
    }  # fmt: skip
