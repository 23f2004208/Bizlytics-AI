"""Registration, login, logout, protected routes, roles and request hardening."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.core.security import create_access_token, verify_password
from app.models import Business, User, UserRole
from app.services.auth_service import create_admin
from tests.conftest import FRONTEND, STRONG_PASSWORD, register


class TestRegistration:
    def test_creates_user_and_business_with_hashed_password(self, client, db):
        body = register(client, email="  Olivia@Bakery.EXAMPLE.COM ")

        user = db.scalar(select(User))
        assert user.email == "olivia@bakery.example.com"  # trimmed and lower-cased
        assert user.role == UserRole.USER
        assert user.is_active
        assert user.password_hash != STRONG_PASSWORD
        assert verify_password(STRONG_PASSWORD, user.password_hash)

        business = db.scalar(select(Business))
        assert business.user_id == user.id
        assert business.business_name == "Olivia's Bakery"
        assert business.business_type == "Food & Beverage"

        assert body["user"]["id"] == user.id
        assert "password" not in str(body).lower()
        assert body["onboarding"] == {
            "has_data_source": False,
            "has_successful_import": False,
            "latest_data_source_id": None,
        }

    def test_starts_an_httponly_lax_session(self, client):
        response = client.post(
            "/api/auth/register",
            json={
                "full_name": "A",
                "business_name": "B",
                "email": "a@b.example.com",
                "password": STRONG_PASSWORD,
            },
        )
        cookie = response.headers["set-cookie"]
        assert cookie.startswith("bizlytics_session=")
        assert "HttpOnly" in cookie
        assert "SameSite=lax" in cookie
        # The session is immediately usable (registration -> onboarding).
        assert client.get("/api/auth/me").status_code == 200

    def test_business_type_is_optional_and_blank_means_none(self, client, db):
        register(client, business_type="   ")
        assert db.scalar(select(Business)).business_type is None

    def test_cannot_self_assign_admin_role(self, client, db):
        response = client.post(
            "/api/auth/register",
            json={
                "full_name": "Mallory",
                "business_name": "Evil Corp",
                "email": "mallory@evil.example.com",
                "password": STRONG_PASSWORD,
                "role": "ADMIN",
            },
        )
        assert response.status_code == 422
        assert response.json()["error"]["fields"]["role"] == "This field is not allowed."
        assert db.scalar(select(func.count(User.id))) == 0

    def test_duplicate_email_is_rejected_case_insensitively(self, client, make_client, db):
        register(client, email="dup@bakery.example.com")
        response = make_client().post(
            "/api/auth/register",
            json={
                "full_name": "Other",
                "business_name": "Other Biz",
                "email": "DUP@Bakery.example.com",
                "password": STRONG_PASSWORD,
            },
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "EMAIL_ALREADY_REGISTERED"
        assert db.scalar(select(func.count(User.id))) == 1
        assert db.scalar(select(func.count(Business.id))) == 1

    @pytest.mark.parametrize(
        ("password", "message"),
        [
            ("short1", "Must be at least 8 characters."),
            ("onlyletters", "Password must contain at least one letter and one number."),
            ("1234567890", "Password must contain at least one letter and one number."),
        ],
    )
    def test_weak_passwords_are_rejected_with_field_message(self, client, password, message):
        response = client.post(
            "/api/auth/register",
            json={"full_name": "A", "business_name": "B", "email": "a@b.example.com", "password": password},
        )
        assert response.status_code == 422
        assert response.json()["error"]["fields"]["password"] == message

    def test_missing_and_invalid_fields_are_reported_per_field(self, client):
        response = client.post("/api/auth/register", json={"full_name": "  ", "email": "not-an-email"})
        fields = response.json()["error"]["fields"]
        assert fields["full_name"] == "This field is required."
        assert fields["business_name"] == "This field is required."
        assert fields["email"] == "Enter a valid email address."
        assert fields["password"] == "This field is required."


class TestLoginLogout:
    def test_login_with_correct_password_starts_session(self, client, make_client):
        register(client, email="owner@bakery.example.com")
        fresh = make_client()
        response = fresh.post("/api/auth/login", json={"email": "OWNER@bakery.example.com", "password": STRONG_PASSWORD})
        assert response.status_code == 200
        assert response.json()["user"]["email"] == "owner@bakery.example.com"
        assert response.json()["business"]["business_name"] == "Olivia's Bakery"
        assert fresh.get("/api/auth/me").status_code == 200

    def test_wrong_password_and_unknown_email_get_the_same_answer(self, client, make_client):
        register(client)
        wrong_password = make_client().post(
            "/api/auth/login", json={"email": "owner@bakery.example.com", "password": "Wrong2026!"}
        )
        unknown_email = make_client().post(
            "/api/auth/login", json={"email": "nobody@bakery.example.com", "password": STRONG_PASSWORD}
        )
        assert wrong_password.status_code == unknown_email.status_code == 401
        assert wrong_password.json() == unknown_email.json() == {
            "error": {"code": "INVALID_CREDENTIALS", "message": "Incorrect email or password."}
        }
        assert "set-cookie" not in wrong_password.headers

    def test_disabled_account_cannot_log_in_and_loses_existing_session(self, client, make_client, db):
        register(client)
        user = db.scalar(select(User))
        user.is_active = False
        db.commit()

        assert client.get("/api/auth/me").status_code == 401  # existing cookie no longer works
        response = make_client().post(
            "/api/auth/login", json={"email": "owner@bakery.example.com", "password": STRONG_PASSWORD}
        )
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "ACCOUNT_DISABLED"

    def test_logout_clears_the_session_cookie(self, client):
        register(client)
        response = client.post("/api/auth/logout")
        assert response.status_code == 204
        assert 'bizlytics_session=""' in response.headers["set-cookie"]
        assert "Max-Age=0" in response.headers["set-cookie"]
        assert client.get("/api/auth/me").status_code == 401


class TestProtectedRoutes:
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/api/auth/me"),
            ("PATCH", "/api/profile"),
            ("GET", "/api/data-sources"),
            ("POST", "/api/data-sources/link"),
            ("POST", "/api/data-sources/upload"),
            ("GET", "/api/data-sources/1"),
            ("POST", "/api/data-sources/1/import"),
            ("GET", "/api/data-sources/1/preview"),
            ("DELETE", "/api/data-sources/1"),
            ("GET", "/api/admin/users"),
        ],
    )
    def test_requires_a_session(self, client, method, path):
        response = client.request(method, path, json={} if method in ("POST", "PATCH") else None)
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "NOT_AUTHENTICATED"

    def test_forged_or_garbage_cookie_is_rejected(self, client, settings):
        register(client)
        client.cookies.set("bizlytics_session", "not-a-jwt")
        assert client.get("/api/auth/me").status_code == 401

    def test_token_for_deleted_user_is_rejected(self, client, settings):
        client.cookies.set("bizlytics_session", create_access_token(9999, settings))
        assert client.get("/api/auth/me").status_code == 401


class TestRoles:
    def test_regular_user_cannot_use_admin_endpoints(self, client):
        register(client)
        response = client.get("/api/admin/users")
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "FORBIDDEN"

    def test_admin_created_via_cli_service_can_list_users(self, client, make_client, db):
        register(client, email="owner@bakery.example.com")
        create_admin(db, full_name="Ada Admin", email="Admin@Bizlytics.example.com", password="AdminPass2026")
        admin_client = make_client()
        login = admin_client.post(
            "/api/auth/login", json={"email": "admin@bizlytics.example.com", "password": "AdminPass2026"}
        )
        assert login.json()["user"]["role"] == "ADMIN"
        assert login.json()["business"] is None

        users = admin_client.get("/api/admin/users").json()
        assert (users["total"], users["page"]) == (2, 1)
        assert {u["email"]: u["business_name"] for u in users["items"]} == {
            "owner@bakery.example.com": "Olivia's Bakery",
            "admin@bizlytics.example.com": None,
        }

    def test_admin_without_business_cannot_use_data_endpoints(self, make_client, db):
        create_admin(db, full_name="Ada", email="admin@bizlytics.example.com", password="AdminPass2026")
        admin_client = make_client()
        admin_client.post("/api/auth/login", json={"email": "admin@bizlytics.example.com", "password": "AdminPass2026"})
        response = admin_client.get("/api/data-sources")
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "BUSINESS_REQUIRED"


class TestProfile:
    def test_update_names_and_clear_business_type(self, client, db):
        register(client)
        response = client.patch(
            "/api/profile",
            json={"full_name": " Olivia O. ", "business_name": "Olivia's Bakery & Cafe", "business_type": None},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["user"]["full_name"] == "Olivia O."
        assert body["business"]["business_name"] == "Olivia's Bakery & Cafe"
        assert body["business"]["business_type"] is None

    def test_profile_cannot_change_role_or_email(self, client, db):
        register(client)
        response = client.patch("/api/profile", json={"role": "ADMIN", "email": "x@y.example.com"})
        assert response.status_code == 422
        assert db.scalar(select(User)).role == UserRole.USER


class TestRequestHardening:
    def test_state_changing_request_from_foreign_origin_is_blocked(self, client):
        register(client)
        response = client.post("/api/auth/logout", headers={"Origin": "https://evil.example"})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "ORIGIN_NOT_ALLOWED"
        assert client.get("/api/auth/me").status_code == 200  # session untouched

    def test_foreign_referer_is_blocked_when_origin_missing(self, client):
        register(client)
        response = client.post("/api/auth/logout", headers={"Referer": "https://evil.example/page"})
        assert response.status_code == 403

    def test_allowed_frontend_origin_passes(self, client):
        register(client)
        assert client.post("/api/auth/logout", headers={"Origin": FRONTEND}).status_code == 204

    def test_cors_allows_only_configured_origin_with_credentials(self, client):
        allowed = client.options(
            "/api/auth/login",
            headers={"Origin": FRONTEND, "Access-Control-Request-Method": "POST"},
        )
        assert allowed.headers["access-control-allow-origin"] == FRONTEND
        assert allowed.headers["access-control-allow-credentials"] == "true"

        denied = client.options(
            "/api/auth/login",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
        )
        assert "access-control-allow-origin" not in denied.headers

    def test_security_headers_are_set(self, client):
        headers = client.get("/api/health").headers
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"
        assert headers["cache-control"] == "no-store"

    def test_unexpected_errors_do_not_leak_details(self, app):
        @app.get("/api/test-crash")
        def crash() -> None:
            raise RuntimeError("database password is hunter2")

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/api/test-crash")
        assert response.status_code == 500
        assert response.json() == {
            "error": {"code": "INTERNAL_ERROR", "message": "Something went wrong on our side. Please try again."}
        }
        assert "hunter2" not in response.text
        assert "Traceback" not in response.text

    def test_database_errors_return_friendly_message(self, app):
        from sqlalchemy.exc import OperationalError

        @app.get("/api/test-db-down")
        def db_down() -> None:
            raise OperationalError("SELECT 1", {}, Exception("connection refused to 10.0.0.5"))

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/api/test-db-down")
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "DATABASE_ERROR"
        assert "10.0.0.5" not in response.text
