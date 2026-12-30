"""Phase 4 admin dashboard: ADMIN-only access, overview, user management, sync health, no business data."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import func, select

from app.core.database import utcnow
from app.models import (
    AIInsightSet,
    Business,
    DataSource,
    MLResult,
    SalesTransaction,
    SyncRun,
    SyncStatus,
    User,
)
from app.services import sync_service
from app.services.auth_service import create_admin
from tests.conftest import STRONG_PASSWORD, connect_sheet, register
from tests.datasets import bakery_sheet, stationery_sheet

BAKERY = bakery_sheet(days=30)
STATIONERY = stationery_sheet(days=30)
ADMIN_EMAIL, ADMIN_PASSWORD = "admin@bizlytics.example.com", "AdminPass2026"
ALICE_SHEET = "1AliceBakerySheet-shared"
BOB_SHEET = "1BobStationeryXy-shared"
NOT_SHARED_REASON = (
    "The sheet is no longer shared with 'Anyone with the link'. "
    "In Google Sheets, click Share and set General access to 'Anyone with the link' (Viewer)."
)

ADMIN_ROUTES = [
    ("GET", "/api/admin/overview"),
    ("GET", "/api/admin/users"),
    ("GET", "/api/admin/users/1"),
    ("PATCH", "/api/admin/users/1"),
    ("DELETE", "/api/admin/users/1"),
    ("GET", "/api/admin/sync-health"),
]


def load(client, shared_sheets, key, rows, date_order="auto") -> int:
    """Paste the link of a shared sheet; it is imported at once."""
    preview = connect_sheet(client, shared_sheets, key, rows, name=f"{key} title", date_order=date_order)
    assert preview["processing"]["status"] == "COMPLETED"
    return preview["data_source"]["id"]


@pytest.fixture
def admin(make_client, db):
    create_admin(db, full_name="Ada Admin", email=ADMIN_EMAIL, password=ADMIN_PASSWORD)
    client = make_client()
    assert client.post("/api/auth/login", json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD}).status_code == 200
    return client


@pytest.fixture
def alice(make_client, shared_sheets):
    client = make_client()
    session = register(client, email="alice@example.com", full_name="Alice Baker", business_name="Alice's Bakery")
    client.source_id = load(client, shared_sheets, ALICE_SHEET, BAKERY, "day_first")
    client.user_id = session["user"]["id"]
    return client


@pytest.fixture
def bob(make_client, shared_sheets):
    client = make_client()
    session = register(client, email="bob@example.com", full_name="Bob Clerk", business_name="Bob's Stationery")
    client.source_id = load(client, shared_sheets, BOB_SHEET, STATIONERY)
    client.user_id = session["user"]["id"]
    return client


class TestAdminAuthorization:
    @pytest.mark.parametrize(("method", "path"), ADMIN_ROUTES)
    def test_every_admin_route_needs_a_session(self, client, method, path):
        response = client.request(method, path, json={"is_active": False} if method == "PATCH" else None)
        assert response.status_code == 401 and response.json()["error"]["code"] == "NOT_AUTHENTICATED"

    @pytest.mark.parametrize(("method", "path"), ADMIN_ROUTES)
    def test_a_normal_user_can_use_none_of_them(self, client, db, method, path):
        """Authenticated is not enough: the ADMIN role is required, and nothing happens without it."""
        register(client)
        response = client.request(method, path, json={"is_active": False} if method == "PATCH" else None)
        assert response.status_code == 403 and response.json()["error"]["code"] == "FORBIDDEN"
        user = db.scalar(select(User))
        assert user is not None and user.is_active  # the PATCH and DELETE aimed at this very user did nothing

    def test_a_user_cannot_make_themselves_an_admin(self, client, db):
        register(client)
        assert client.patch("/api/profile", json={"role": "ADMIN"}).status_code == 422
        assert client.post("/api/auth/register", json={
            "full_name": "M", "business_name": "E", "email": "m@example.com", "password": STRONG_PASSWORD, "role": "ADMIN",
        }).status_code == 422  # fmt: skip
        assert client.get("/api/admin/overview").status_code == 403

    def test_a_disabled_admin_loses_access_at_once(self, admin, db):
        assert admin.get("/api/admin/overview").status_code == 200
        db.scalar(select(User).where(User.email == ADMIN_EMAIL)).is_active = False
        db.commit()
        assert admin.get("/api/admin/overview").status_code == 401

    def test_an_admin_has_no_window_into_business_data(self, admin, alice):
        """The admin role opens the admin API only; tenant endpoints still need the tenant's own session."""
        for path in ("/api/data-sources", f"/api/data-sources/{alice.source_id}", "/api/dashboard/summary",
                     f"/api/dashboard/summary?data_source_id={alice.source_id}", "/api/ml/forecast", "/api/ai/insights",
                     f"/api/data-sources/{alice.source_id}/preview"):  # fmt: skip
            response = admin.get(path)
            assert response.status_code == 409 and response.json()["error"]["code"] == "BUSINESS_REQUIRED", path


class TestOverview:
    def test_counts_users_sheets_and_sync_failures(self, admin, alice, bob, shared_sheets, db, settings):
        assert admin.get("/api/admin/overview").json() == {
            "total_users": 3, "active_users": 3, "disabled_users": 0, "data_sources": 2, "connected_sheets": 2,
            "sync_failures": 0, "failed_syncs_24h": 0, "syncing_now": 0,
            "auto_sync": {"enabled": True, "interval_minutes": settings.sync_interval_minutes},
        }  # fmt: skip

        shared_sheets.status[ALICE_SHEET] = 403  # Alice stopped sharing her sheet
        alice.post(f"/api/data-sources/{alice.source_id}/sync")
        alice.post(f"/api/data-sources/{alice.source_id}/sync")
        shared_sheets.status.clear()
        bob.post(f"/api/data-sources/{bob.source_id}/disconnect")
        db.scalar(select(User).where(User.email == "bob@example.com")).is_active = False
        db.commit()

        overview = admin.get("/api/admin/overview").json()
        assert (overview["total_users"], overview["active_users"], overview["disabled_users"]) == (3, 2, 1)
        # Alice's sheet is in error and Bob's is disconnected, so none is "connected"; one source is failing.
        assert (overview["data_sources"], overview["connected_sheets"]) == (2, 0)
        assert (overview["sync_failures"], overview["failed_syncs_24h"]) == (1, 2)

    def test_old_failures_drop_out_of_the_24_hour_count(self, admin, alice, shared_sheets, db):
        shared_sheets.status[ALICE_SHEET] = 403
        alice.post(f"/api/data-sources/{alice.source_id}/sync")
        run = db.scalar(select(SyncRun))
        run.started_at = utcnow() - timedelta(hours=25)
        db.commit()
        overview = admin.get("/api/admin/overview").json()
        assert (overview["sync_failures"], overview["failed_syncs_24h"]) == (1, 0)  # still failing; the attempt is old


class TestUserManagement:
    def test_lists_name_email_business_status_joined_and_last_sync(self, admin, alice, bob):
        body = admin.get("/api/admin/users").json()
        assert (body["total"], body["page"], body["page_size"]) == (3, 1, 25)
        rows = {row["email"]: row for row in body["items"]}
        assert list(rows) == ["bob@example.com", "alice@example.com", ADMIN_EMAIL]  # newest first
        assert rows["alice@example.com"] == {
            "id": alice.user_id, "full_name": "Alice Baker", "email": "alice@example.com", "role": "USER",
            "is_active": True, "created_at": rows["alice@example.com"]["created_at"],
            "business_name": "Alice's Bakery", "data_sources": 1, "last_sync_at": rows["alice@example.com"]["last_sync_at"],
        }  # fmt: skip
        assert rows["alice@example.com"]["last_sync_at"] and rows["alice@example.com"]["created_at"]
        assert rows[ADMIN_EMAIL] == {**rows[ADMIN_EMAIL], "role": "ADMIN", "business_name": None, "data_sources": 0,
                                     "last_sync_at": None}  # fmt: skip

    def test_the_list_is_paginated(self, admin, alice, bob):
        first = admin.get("/api/admin/users", params={"page_size": 2}).json()
        second = admin.get("/api/admin/users", params={"page_size": 2, "page": 2}).json()
        assert (first["total"], len(first["items"]), len(second["items"])) == (3, 2, 1)
        assert {row["email"] for row in first["items"] + second["items"]} == {"alice@example.com", "bob@example.com", ADMIN_EMAIL}
        assert admin.get("/api/admin/users", params={"page": 9}).json()["items"] == []
        for bad in ({"page": 0}, {"page_size": 0}, {"page_size": 101}, {"page": "x"}):
            assert admin.get("/api/admin/users", params=bad).status_code == 422

    @pytest.mark.parametrize(
        ("search", "found"),
        [
            ("alice", ["alice@example.com"]),
            ("BAKER", ["alice@example.com"]),  # by name or business, whatever the case
            ("stationery", ["bob@example.com"]),
            ("@example.com", ["bob@example.com", "alice@example.com"]),
            ("nobody", []),
            ("%", []),  # a wildcard typed by the admin is searched for literally
            ("_", []),
            ("' OR 1=1 --", []),  # and SQL is only ever a search term
        ],
    )
    def test_search_by_name_email_or_business(self, admin, alice, bob, search, found):
        body = admin.get("/api/admin/users", params={"search": search}).json()
        assert [row["email"] for row in body["items"]] == found and body["total"] == len(found)

    def test_view_shows_the_account_and_its_data_sources(self, admin, alice):
        body = admin.get(f"/api/admin/users/{alice.user_id}").json()
        assert (body["full_name"], body["business_name"], body["business_type"]) == ("Alice Baker", "Alice's Bakery", "Food & Beverage")
        assert body["sources"] == [
            {"id": alice.source_id, "spreadsheet_name": f"{ALICE_SHEET} title", "sheet_name": "Sheet",
             "connection_status": "CONNECTED", "sync_status": "CONNECTED", "last_sync_at": body["last_sync_at"], "error": None}
        ]  # fmt: skip
        assert body["last_sync_at"]
        assert admin.get("/api/admin/users/999999").status_code == 404

    def test_disable_signs_the_user_out_blocks_sign_in_and_stops_their_syncs(self, admin, alice, make_client, db, settings):
        db.execute(DataSource.__table__.update().values(last_sync_at=utcnow() - timedelta(days=2)))
        db.commit()
        assert [source.id for source in sync_service.due_sources(db, settings)] == [alice.source_id]

        response = admin.patch(f"/api/admin/users/{alice.user_id}", json={"is_active": False})
        assert response.status_code == 200 and response.json()["is_active"] is False
        assert alice.get("/api/auth/me").status_code == 401  # the existing session stopped working
        login = make_client().post("/api/auth/login", json={"email": "alice@example.com", "password": STRONG_PASSWORD})
        assert login.status_code == 403 and login.json()["error"]["code"] == "ACCOUNT_DISABLED"
        db.expire_all()
        assert sync_service.due_sources(db, settings) == []
        assert db.scalar(select(func.count(SalesTransaction.id))) > 0  # disabling deletes nothing

        assert admin.patch(f"/api/admin/users/{alice.user_id}", json={"is_active": True}).json()["is_active"] is True
        assert make_client().post("/api/auth/login", json={"email": "alice@example.com", "password": STRONG_PASSWORD}).status_code == 200

    def test_delete_removes_the_account_and_everything_it_owns(self, admin, alice, bob, db):
        alice.post("/api/ml/forecast", json={})
        alice.post("/api/ai/insights", json={})
        alice.post(f"/api/data-sources/{alice.source_id}/sync")
        owned = (SalesTransaction, MLResult, AIInsightSet, SyncRun)
        assert all(db.scalar(select(func.count()).select_from(model).where(model.data_source_id == alice.source_id)) for model in owned)

        assert admin.delete(f"/api/admin/users/{alice.user_id}").status_code == 204
        db.expire_all()
        assert db.get(User, alice.user_id) is None
        assert db.scalar(select(func.count(Business.id))) == 1
        for model in (SalesTransaction, MLResult, AIInsightSet, SyncRun):
            assert db.scalar(select(func.count()).select_from(model).where(model.data_source_id == alice.source_id)) == 0
        assert db.get(DataSource, alice.source_id) is None
        assert alice.get("/api/auth/me").status_code == 401

        # Bob's account and data are untouched.
        assert db.scalar(select(func.count(SalesTransaction.id))) == len(STATIONERY) - 1
        assert bob.get("/api/dashboard/summary").status_code == 200
        assert admin.get("/api/admin/users").json()["total"] == 2

    def test_an_admin_cannot_disable_or_delete_themselves(self, admin, db):
        me = db.scalar(select(User.id).where(User.email == ADMIN_EMAIL))
        for response in (admin.patch(f"/api/admin/users/{me}", json={"is_active": False}), admin.delete(f"/api/admin/users/{me}")):
            assert response.status_code == 409 and response.json()["error"]["code"] == "CANNOT_MODIFY_SELF"
        assert admin.get("/api/admin/overview").status_code == 200

    def test_admin_accounts_can_only_be_changed_from_the_server(self, admin, db):
        other = create_admin(db, full_name="Second Admin", email="second@bizlytics.example.com", password=ADMIN_PASSWORD)
        for response in (admin.patch(f"/api/admin/users/{other.id}", json={"is_active": False}), admin.delete(f"/api/admin/users/{other.id}")):
            assert response.status_code == 403 and response.json()["error"]["code"] == "ADMIN_PROTECTED"
        db.expire_all()
        assert db.get(User, other.id).is_active

    @pytest.mark.parametrize("payload", [{}, {"is_active": "maybe"}, {"is_active": True, "role": "ADMIN"}, {"role": "ADMIN"}])
    def test_the_only_thing_an_admin_can_change_is_whether_an_account_is_active(self, admin, alice, db, payload):
        assert admin.patch(f"/api/admin/users/{alice.user_id}", json=payload).status_code == 422
        assert db.get(User, alice.user_id).role == "USER"


class TestSyncHealth:
    def test_lists_every_source_with_its_owner_and_puts_failures_first(self, admin, alice, bob, shared_sheets):
        shared_sheets.status[BOB_SHEET] = 403  # Bob stopped sharing his sheet
        bob.post(f"/api/data-sources/{bob.source_id}/sync")
        shared_sheets.status.clear()
        alice.post(f"/api/data-sources/{alice.source_id}/sync")

        body = admin.get("/api/admin/sync-health").json()
        assert (body["total"], [row["data_source_id"] for row in body["items"]]) == (2, [bob.source_id, alice.source_id])
        failing, healthy = body["items"]
        assert failing == {
            "data_source_id": bob.source_id, "user_id": bob.user_id, "user_name": "Bob Clerk", "user_email": "bob@example.com",
            "business_name": "Bob's Stationery", "spreadsheet_name": f"{BOB_SHEET} title", "sheet_name": "Sheet",
            "connection_status": "ERROR", "status": "FAILED", "last_sync_at": failing["last_sync_at"],
            "last_attempt_at": failing["last_attempt_at"], "consecutive_failures": 1,
            "error": NOT_SHARED_REASON,
        }  # fmt: skip
        assert failing["last_sync_at"] and failing["last_attempt_at"]
        assert (healthy["status"], healthy["error"], healthy["consecutive_failures"]) == ("SUCCESS", None, 0)

    def test_filter_by_status_and_paginate(self, admin, alice, bob, shared_sheets):
        shared_sheets.status[BOB_SHEET] = 403
        bob.post(f"/api/data-sources/{bob.source_id}/sync")
        failed = admin.get("/api/admin/sync-health", params={"status": "FAILED"}).json()
        assert (failed["total"], [row["user_email"] for row in failed["items"]]) == (1, ["bob@example.com"])
        assert admin.get("/api/admin/sync-health", params={"status": "SYNCING"}).json() == {
            "items": [], "total": 0, "page": 1, "page_size": 25,
        }  # fmt: skip
        page = admin.get("/api/admin/sync-health", params={"page_size": 1, "page": 2}).json()
        assert (page["total"], len(page["items"])) == (2, 1)
        assert admin.get("/api/admin/sync-health", params={"status": "BROKEN"}).status_code == 422

    def test_a_sync_stuck_in_progress_is_visible(self, admin, alice, db):
        source = db.get(DataSource, alice.source_id)
        source.sync_status, source.last_sync_attempt_at = SyncStatus.SYNCING, utcnow()
        db.commit()
        assert admin.get("/api/admin/overview").json()["syncing_now"] == 1
        assert admin.get("/api/admin/sync-health").json()["items"][0]["status"] == "SYNCING"


class TestNoBusinessDataForAdmins:
    FORBIDDEN_KEYS = {"revenue", "sales_amount", "total_revenue", "rows", "values", "products", "customers", "result",
                      "insights", "evidence", "row_count", "forecast", "metrics"}  # fmt: skip

    def keys(self, value) -> set[str]:
        if isinstance(value, dict):
            return set(value) | {key for item in value.values() for key in self.keys(item)}
        if isinstance(value, list):
            return {key for item in value for key in self.keys(item)}
        return set()

    def test_no_admin_response_carries_sales_data(self, admin, alice, bob):
        alice.post("/api/ml/forecast", json={})
        alice.post("/api/ai/insights", json={})
        revenue = alice.get("/api/dashboard/summary").json()["metrics"]["total_revenue"]["value"]
        product_names = {row[2] for row in BAKERY[1:]} | {row[2] for row in STATIONERY[1:]}
        customer_ids = {row[6] for row in STATIONERY[1:]}

        responses = [
            admin.get("/api/admin/overview"),
            admin.get("/api/admin/users"),
            admin.get(f"/api/admin/users/{alice.user_id}"),
            admin.get(f"/api/admin/users/{bob.user_id}"),
            admin.get("/api/admin/sync-health"),
        ]
        for response in responses:
            assert response.status_code == 200
            assert not self.keys(response.json()) & self.FORBIDDEN_KEYS, response.url
            assert not any(name in response.text for name in product_names | customer_ids), response.url
            assert f"{revenue:.2f}" not in response.text and str(revenue) not in response.text
