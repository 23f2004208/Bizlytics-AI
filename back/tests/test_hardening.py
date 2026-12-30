"""Phase 4 production hardening: rate limiting, security headers, serving the built frontend, safe errors."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.rate_limit import RateLimitedError, RateLimiter
from app.main import create_app
from app.services import ai_chat_service
from tests.conftest import STRONG_PASSWORD, connect_sheet, register
from tests.datasets import bakery_sheet


class TestRateLimiter:
    def test_allows_up_to_the_limit_then_says_how_long_to_wait(self):
        limiter = RateLimiter(window_seconds=60)
        assert [limiter.retry_after("k", 3, now=t) for t in (0.0, 1.0, 2.0)] == [None, None, None]
        assert limiter.retry_after("k", 3, now=10.0) == pytest.approx(50.0)  # the first request leaves the window at t=60
        assert limiter.retry_after("k", 3, now=59.9) == pytest.approx(0.1)

    def test_the_window_slides(self):
        limiter = RateLimiter(window_seconds=60)
        for t in (0.0, 30.0, 45.0):
            limiter.retry_after("k", 3, now=t)
        assert limiter.retry_after("k", 3, now=59.0) is not None
        assert limiter.retry_after("k", 3, now=60.5) is None  # the request from t=0 has expired
        assert limiter.retry_after("k", 3, now=61.0) is not None  # 30, 45 and 60.5 are still inside

    def test_a_refused_request_does_not_extend_the_wait(self):
        limiter = RateLimiter(window_seconds=60)
        limiter.retry_after("k", 1, now=0.0)
        for t in (10.0, 20.0, 30.0):
            assert limiter.retry_after("k", 1, now=t) == pytest.approx(60.0 - t)
        assert limiter.retry_after("k", 1, now=60.1) is None

    def test_keys_are_independent(self):
        limiter = RateLimiter()
        assert limiter.retry_after("auth:10.0.0.1", 1, now=0.0) is None
        assert limiter.retry_after("auth:10.0.0.1", 1, now=1.0) is not None
        assert limiter.retry_after("auth:10.0.0.2", 1, now=1.0) is None
        assert limiter.retry_after("ai:10.0.0.1", 1, now=1.0) is None

    def test_enforce_raises_a_429_with_retry_after(self):
        limiter = RateLimiter()
        limiter.enforce("k", 1)
        with pytest.raises(RateLimitedError) as raised:
            limiter.enforce("k", 1)
        assert (raised.value.status_code, raised.value.code) == (429, "RATE_LIMITED")
        assert 1 <= int(raised.value.headers["Retry-After"]) <= 60

    def test_idle_keys_are_swept_so_the_table_cannot_grow_without_bound(self, monkeypatch):
        import app.core.rate_limit as rate_limit

        monkeypatch.setattr(rate_limit, "MAX_KEYS", 50)
        limiter = RateLimiter(window_seconds=60)
        for n in range(200):
            limiter.retry_after(f"auth:10.0.{n}.1", 5, now=float(n))  # one request each, 1 s apart
        assert len(limiter._hits) <= 62  # only the keys seen in the last 60 s (plus the one that triggered the sweep)


class TestRateLimitedEndpoints:
    def login(self, client, password="Wrong2026!"):
        return client.post("/api/auth/login", json={"email": "owner@bakery.example.com", "password": password})

    def test_password_guessing_is_cut_off(self, client, make_client, settings):
        register(client)  # one attempt from this address
        attacker = make_client()
        statuses = [self.login(attacker).status_code for _ in range(settings.rate_limit_auth_per_minute + 2)]
        allowed = settings.rate_limit_auth_per_minute - 1
        assert statuses == [401] * allowed + [429] * 3
        limited = self.login(attacker, STRONG_PASSWORD)  # even the right password has to wait now
        assert limited.status_code == 429
        assert limited.json() == {"error": {"code": "RATE_LIMITED", "message": "Too many requests. Please wait a moment and try again."}}
        assert 1 <= int(limited.headers["retry-after"]) <= 60
        assert "set-cookie" not in limited.headers

    def test_account_creation_is_limited_too(self, make_client, settings):
        settings.rate_limit_auth_per_minute = 3
        client = make_client()
        statuses = [
            client.post("/api/auth/register", json={
                "full_name": "A", "business_name": "B", "email": f"user{n}@example.com", "password": STRONG_PASSWORD,
            }).status_code
            for n in range(5)
        ]  # fmt: skip
        assert statuses == [201, 201, 201, 429, 429]

    def test_an_established_session_is_not_affected(self, client, settings):
        register(client)
        settings.rate_limit_auth_per_minute = 1
        assert self.login(client).status_code == 429
        assert client.get("/api/auth/me").status_code == 200  # reading with a valid session is never limited
        assert client.post("/api/auth/logout").status_code == 204

    def test_rate_limiting_can_be_switched_off(self, client, settings):
        settings.rate_limit_enabled = False
        register(client)
        assert {self.login(client).status_code for _ in range(25)} == {401}

    def test_each_application_instance_has_its_own_counters(self, app, settings):
        other = create_app(settings)
        assert other.state.rate_limiter is not app.state.rate_limiter


class TestSecurityHeaders:
    def test_api_responses_are_never_cached_or_framed(self, client):
        response = client.get("/api/health")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"
        assert response.headers["cache-control"] == "no-store"

    def test_hsts_is_sent_only_when_the_deployment_is_https(self, client, settings):
        assert "strict-transport-security" not in client.get("/api/health").headers  # plain http in development
        secure = create_app(settings.model_copy(update={"cookie_secure": True}))
        with TestClient(secure) as https_client:
            response = https_client.get("/api/does-not-exist")
        assert response.headers["strict-transport-security"] == "max-age=31536000"

    def test_the_session_cookie_is_secure_when_configured(self, settings):
        from app.core.database import Base, create_db_engine, get_db
        from app.core.config import get_settings
        from sqlalchemy.orm import sessionmaker

        secure_settings = settings.model_copy(update={"cookie_secure": True})
        engine = create_db_engine(secure_settings.database_url)
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
        application = create_app(secure_settings)

        def override_db():
            with factory() as session:
                yield session

        application.dependency_overrides[get_db] = override_db
        application.dependency_overrides[get_settings] = lambda: secure_settings
        try:
            with TestClient(application, base_url="https://testserver") as https_client:
                response = https_client.post("/api/auth/register", json={
                    "full_name": "A", "business_name": "B", "email": "a@b.example.com", "password": STRONG_PASSWORD,
                })  # fmt: skip
            cookie = response.headers["set-cookie"]
            assert "Secure" in cookie and "HttpOnly" in cookie and "SameSite=lax" in cookie
        finally:
            Base.metadata.drop_all(engine)
            engine.dispose()

    def test_interactive_docs_are_off_in_production(self, settings):
        production = settings.model_copy(
            update={"environment": "production", "cookie_secure": True, "database_url": "postgresql+psycopg://u:p@db/x",
                    "sync_interval_minutes": 0}  # no background scheduler for this throwaway app
        )  # fmt: skip
        with TestClient(create_app(production)) as prod_client:
            assert prod_client.get("/api/docs").status_code == 404
            assert prod_client.get("/api/openapi.json").status_code == 404
        with TestClient(create_app(settings)) as dev_client:
            assert dev_client.get("/api/openapi.json").status_code == 200


class TestErrorsStaySafe:
    @pytest.fixture
    def owner(self, client, shared_sheets):
        session = register(client)
        connect_sheet(client, shared_sheets, "1BakerySheet0001-shared", bakery_sheet(), name="Bakery", date_order="day_first")
        assert client.post("/api/ai/insights", json={}).json()["status"] == "COMPLETED"
        return session

    def test_an_unexpected_error_in_a_new_endpoint_is_a_plain_500(self, app, owner, monkeypatch):
        def crash(*args, **kwargs):
            raise RuntimeError("secret internal detail at /srv/app/services/ai_chat_service.py:42")

        monkeypatch.setattr(ai_chat_service, "answer", crash)
        with TestClient(app, raise_server_exceptions=False, cookies=None) as crashing:
            crashing.post("/api/auth/login", json={"email": "owner@bakery.example.com", "password": STRONG_PASSWORD})
            response = crashing.post("/api/ai/ask", json={"question": "How are sales?"})
        assert response.status_code == 500
        assert response.json() == {"error": {"code": "INTERNAL_ERROR", "message": "Something went wrong on our side. Please try again."}}
        assert "secret internal detail" not in response.text and "/srv/app" not in response.text

    def test_new_state_changing_endpoints_reject_foreign_origins(self, client, owner):
        for path, body in (("/api/ai/insights", {}), ("/api/ai/ask", {"question": "How are sales?"}), ("/api/data-sources/1/sync", None)):
            response = client.post(path, json=body, headers={"Origin": "https://evil.example"})
            assert response.status_code == 403 and response.json()["error"]["code"] == "ORIGIN_NOT_ALLOWED", path
        assert client.post("/api/ai/ask", json={"question": "How are sales?"}, headers={"Origin": "http://localhost:5173"}).status_code == 200


class TestServingTheBuiltFrontend:
    @pytest.fixture
    def dist(self, tmp_path):
        root = tmp_path / "dist"
        (root / "assets").mkdir(parents=True)
        (root / "index.html").write_text("<!doctype html><title>Bizlytics AI</title><div id=root></div>", encoding="utf-8")
        (root / "assets" / "index-abc123.js").write_text("console.log('app')", encoding="utf-8")
        (root / "favicon.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
        (tmp_path / "secret.txt").write_text("outside the build", encoding="utf-8")
        return root

    @pytest.fixture
    def web(self, settings, dist):
        with TestClient(create_app(settings.model_copy(update={"frontend_dist_dir": str(dist)}))) as client:
            yield client

    def test_the_app_shell_is_served_for_client_side_routes(self, web):
        for path in ("/", "/dashboard", "/insights", "/data/7", "/admin/users", "/no/such/page"):
            response = web.get(path)
            assert response.status_code == 200 and "<title>Bizlytics AI</title>" in response.text, path
            assert response.headers["cache-control"] == "no-cache"  # a new deployment is picked up at once
            assert "script-src 'self'" in response.headers["content-security-policy"]
            assert "frame-ancestors 'none'" in response.headers["content-security-policy"]

    def test_hashed_assets_are_cached_for_a_year_and_other_files_served_as_they_are(self, web):
        asset = web.get("/assets/index-abc123.js")
        assert asset.status_code == 200 and asset.text == "console.log('app')"
        assert asset.headers["cache-control"] == "public, max-age=31536000, immutable"
        assert web.get("/assets/missing.js").status_code == 404
        icon = web.get("/favicon.svg")
        assert icon.status_code == 200 and icon.headers["content-type"].startswith("image/svg+xml")

    def test_the_api_still_answers_as_json(self, web):
        for path in ("/api/no-such-endpoint", "/api", "/api/"):
            missing = web.get(path)
            assert missing.status_code == 404 and missing.json()["error"]["code"] == "NOT_FOUND", path
        assert web.get("/api/auth/me").status_code == 401

    def test_files_outside_the_build_folder_cannot_be_read(self, web):
        for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt", "/assets/../../secret.txt",
                     "/assets/%2e%2e/%2e%2e/secret.txt", "/..%5csecret.txt"):  # fmt: skip
            response = web.get(path)
            assert "outside the build" not in response.text, path
            assert response.status_code in (200, 404), path  # the app shell or a 404, never the file

    def test_a_missing_build_is_reported_at_start_up(self, settings, tmp_path):
        with pytest.raises(RuntimeError, match="there is no index.html there"):
            create_app(settings.model_copy(update={"frontend_dist_dir": str(tmp_path / "nothing-here")}))

    def test_nothing_is_served_unless_configured(self, client):
        assert client.get("/dashboard").status_code == 404
