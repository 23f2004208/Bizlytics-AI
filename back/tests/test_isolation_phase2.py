"""Phase 2 multi-tenant isolation: sales, products, customers, analytics and datasets."""

from __future__ import annotations

from datetime import date

import pytest
from sqlalchemy import select

from app.core.errors import NotFoundError
from app.models import (
    Business,
    Customer,
    DataQualityReport,
    DatasetProfile,
    DataSource,
    Product,
    QuarantinedRow,
    SalesTransaction,
)
from app.services.dataset_service import resolve_dataset
from tests.conftest import connect_sheet, register
from tests.datasets import MESSY_SHEET, bakery_sheet, stationery_sheet, totals

BAKERY = bakery_sheet(days=20)
STATIONERY = stationery_sheet(days=20)


def load(client, shared_sheets, key, rows, date_order="auto"):
    """Paste the link of a shared sheet; it is imported at once."""
    return connect_sheet(client, shared_sheets, key, rows, name=key, date_order=date_order)["data_source"]["id"]


@pytest.fixture
def tenants(make_client, shared_sheets):
    alice, bob = make_client(), make_client()
    alice_session = register(alice, email="alice@example.com", business_name="Alice Bakery")
    bob_session = register(bob, email="bob@example.com", business_name="Bob Stationery")
    alice_source = load(alice, shared_sheets, "1AliceBakerySheet-shared", BAKERY, "day_first")
    alice_messy = load(alice, shared_sheets, "1AliceMessySheet1-shared", MESSY_SHEET)
    bob_source = load(bob, shared_sheets, "1BobStationeryXy-shared", STATIONERY)
    return {
        "alice": alice,
        "bob": bob,
        "alice_source": alice_source,
        "alice_messy": alice_messy,
        "bob_source": bob_source,
        "alice_business": alice_session["business"]["id"],
        "bob_business": bob_session["business"]["id"],
    }


ENDPOINTS = [
    "/api/data-sources/{id}/profile",
    "/api/data-sources/{id}/quality",
    "/api/data-sources/{id}/mapping",
    "/api/data-sources/{id}/rejected-rows",
    "/api/data/profile?data_source_id={id}",
    "/api/data/quality?data_source_id={id}",
    "/api/ml/capabilities?data_source_id={id}",
    "/api/dashboard/summary?data_source_id={id}",
    "/api/dashboard/sales-trend?data_source_id={id}",
    "/api/dashboard/products?data_source_id={id}",
    "/api/dashboard/categories?data_source_id={id}",
    "/api/dashboard/locations?data_source_id={id}",
    "/api/dashboard/customers?data_source_id={id}",
    "/api/dashboard/distribution?data_source_id={id}",
]


@pytest.mark.parametrize("template", ENDPOINTS)
def test_other_tenants_dataset_is_not_found(tenants, template):
    response = tenants["bob"].get(template.format(id=tenants["alice_source"]))
    assert response.status_code == 404, template
    assert response.json()["error"]["code"] == "NOT_FOUND"
    assert "Bakery" not in response.text


def test_other_tenant_cannot_modify_mapping_or_reprocess(tenants, db):
    bob, source_id = tenants["bob"], tenants["alice_messy"]
    assert bob.put(f"/api/data-sources/{source_id}/mapping", json={"overrides": {"location": None}}).status_code == 404
    assert bob.post(f"/api/data-sources/{source_id}/process").status_code == 404
    assert db.get(DataSource, source_id).mapping_overrides is None


def test_default_dataset_is_always_your_own(tenants):
    expected = totals(STATIONERY, amount=5)
    summary = tenants["bob"].get("/api/dashboard/summary").json()
    assert summary["dataset"]["data_source_id"] == tenants["bob_source"]
    assert summary["metrics"]["total_revenue"]["value"] == expected["revenue"]
    products = tenants["bob"].get("/api/dashboard/products", params={"limit": 50}).json()
    bakery_products = {row[2] for row in BAKERY[1:]}
    assert not bakery_products & {item["name"] for item in products["items"]}


def test_every_stored_record_belongs_to_its_data_sources_business(tenants, db):
    owners = dict(db.execute(select(DataSource.id, DataSource.business_id)).all())
    for model in (SalesTransaction, Product, Customer, QuarantinedRow, DatasetProfile, DataQualityReport):
        rows = db.execute(select(model.data_source_id, model.business_id)).all()
        assert rows, model.__name__
        assert all(owners[source] == business for source, business in rows), model.__name__
    # Customers only exist for the dataset that has customer IDs.
    assert {row for row in db.scalars(select(Customer.data_source_id))} == {tenants["bob_source"]}


def test_service_layer_refuses_foreign_data_source(tenants, db):
    bob_business = db.get(Business, tenants["bob_business"])
    with pytest.raises(NotFoundError):
        resolve_dataset(db, bob_business, tenants["alice_source"])


def test_analytics_queries_filter_by_tenant_not_just_dataset(tenants, db):
    """Defense in depth: a row with a foreign business_id never leaks into another tenant's totals."""
    alice = tenants["alice"]
    before = alice.get("/api/dashboard/summary", params={"data_source_id": tenants["alice_source"]}).json()
    template = db.scalar(select(SalesTransaction).where(SalesTransaction.data_source_id == tenants["alice_source"]))
    db.add(
        SalesTransaction(
            business_id=tenants["bob_business"],  # wrong owner, same dataset/import
            data_source_id=template.data_source_id,
            data_import_id=template.data_import_id,
            source_row_number=99999,
            sale_date=date(2026, 1, 2),
            sales_amount=1_000_000.0,
        )
    )
    db.commit()
    after = alice.get("/api/dashboard/summary", params={"data_source_id": tenants["alice_source"]}).json()
    assert after["metrics"]["total_revenue"] == before["metrics"]["total_revenue"]
