"""Shared fixtures.

Every test gets its own SQLite file, its own Settings (never read from .env) and
an in-memory stand-in for Google Sheets shared by link (a mocked HTTP transport) —
tests never touch the network or a developer's real database.

To run the same suite against PostgreSQL, point ``TEST_DATABASE_URL`` at an empty
*throwaway* database (every table in it is dropped after each test)::

    TEST_DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/bizlytics_test pytest
"""

from __future__ import annotations

import csv
import io
import os
import re
import secrets
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx2
import pytest
from cryptography.fernet import Fernet

# app.main builds an app at import time, which needs these; tests use their own Settings.
os.environ.setdefault("JWT_SECRET_KEY", secrets.token_urlsafe(48))
os.environ.setdefault("TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402

from app.api.deps import get_sync_runner  # noqa: E402
from app.core.config import Settings, get_settings  # noqa: E402
from app.core.database import Base, create_db_engine, get_db, get_session_factory  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services import simple_sources  # noqa: E402
from app.services.ml_service import InlineJobRunner, get_job_runner  # noqa: E402

FRONTEND = "http://localhost:5173"
STRONG_PASSWORD = "Sales2026!"
# Set to run the suite on another database (PostgreSQL); unset, each test gets a fresh SQLite file.
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL") or None


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        log_level="WARNING",
        database_url=TEST_DATABASE_URL or f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        jwt_secret_key=secrets.token_urlsafe(48),
        token_encryption_key=Fernet.generate_key().decode(),
        frontend_url=FRONTEND,
        cors_origins=FRONTEND,
        import_max_rows=1_000,
        import_max_columns=50,
        preview_row_limit=5,
    )


@pytest.fixture
def session_factory(settings) -> Iterator[sessionmaker[Session]]:
    engine = create_db_engine(settings.database_url)
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    if TEST_DATABASE_URL:
        # A shared server database, unlike a per-test SQLite file, has to be emptied for the next test.
        Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def db(session_factory) -> Iterator[Session]:
    with session_factory() as session:
        yield session


# --- Google Sheets shared "Anyone with the link" -------------------------------------

_EXPORT_PATH = re.compile(r"^/spreadsheets/d/(?P<key>[A-Za-z0-9_-]+)/export$")


def csv_bytes(rows: list[list[Any]]) -> bytes:
    buffer = io.StringIO()
    csv.writer(buffer).writerows(rows)
    return buffer.getvalue().encode()


@dataclass
class SharedSheets:
    """In-memory stand-in for Google Sheets shared as "Anyone with the link".

    It answers the CSV export requests the app's real link reader
    (``simple_sources.LinkedSheetGateway``) makes, so a test exercises the same code a
    user does. Rows go out as CSV: every cell reaches the app as text, as from a real
    shared sheet.
    """

    values: dict[tuple[str, int], list[list[Any]]] = field(default_factory=dict)
    # Per sheet key: answer with this HTTP status instead of the CSV
    # (403: sharing withdrawn, 404: sheet deleted, 500 or 429: Google is having trouble).
    status: dict[str, int] = field(default_factory=dict)
    # Sheet keys that answer with Google's sign-in page (HTML), as a sheet that was never shared does.
    not_shared: set[str] = field(default_factory=set)
    # Every URL requested, in order.
    requests: list[str] = field(default_factory=list)

    @staticmethod
    def url(key: str, gid: int = 0) -> str:
        """The link an owner copies from the browser's address bar."""
        return f"https://docs.google.com/spreadsheets/d/{key}/edit#gid={gid}"

    def add(self, key: str, rows: list[list[Any]], gid: int = 0) -> str:
        """Share ``rows`` as tab ``gid`` of the sheet ``key``. Returns the link to paste."""
        assert re.fullmatch(r"[A-Za-z0-9_-]{20,128}", key), f"a sheet key is 20-128 URL-safe characters: {key!r}"
        self.values[(key, gid)] = rows
        return self.url(key, gid)

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(str(request.url))
        match = _EXPORT_PATH.match(request.url.path)
        if request.url.host != "docs.google.com" or match is None:
            return httpx2.Response(404)
        key, gid = match.group("key"), int(request.url.params.get("gid") or 0)
        if key in self.not_shared:
            return httpx2.Response(200, text="<!DOCTYPE html><html>Sign in</html>", headers={"content-type": "text/html"})
        if key in self.status:
            return httpx2.Response(self.status[key])
        if (key, gid) not in self.values:
            return httpx2.Response(404)
        return httpx2.Response(200, content=csv_bytes(self.values[(key, gid)]), headers={"content-type": "text/csv"})


@pytest.fixture
def shared_sheets(monkeypatch) -> SharedSheets:
    sheets = SharedSheets()
    monkeypatch.setattr(simple_sources, "LINK_TRANSPORT", httpx2.MockTransport(sheets.handler))
    return sheets


# --- App & clients ----------------------------------------------------------------


@pytest.fixture
def app(settings, session_factory, shared_sheets) -> FastAPI:
    application = create_app(settings)

    def override_db() -> Iterator[Session]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    application.dependency_overrides[get_db] = override_db
    # Background jobs (ML, AI insights, syncs) use the test database and run before the request returns.
    application.dependency_overrides[get_session_factory] = lambda: session_factory
    application.dependency_overrides[get_job_runner] = InlineJobRunner
    application.dependency_overrides[get_sync_runner] = InlineJobRunner
    application.dependency_overrides[get_settings] = lambda: settings
    return application


@pytest.fixture
def make_client(app) -> Iterator[Callable[[], TestClient]]:
    """Each client has its own cookie jar, i.e. its own browser session."""
    clients: list[TestClient] = []

    def factory() -> TestClient:
        client = TestClient(app, follow_redirects=False)
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()


def register(client: TestClient, email: str = "owner@bakery.example.com", **overrides: Any) -> dict[str, Any]:
    payload = {
        "full_name": "Olivia Owner",
        "business_name": "Olivia's Bakery",
        "email": email,
        "password": STRONG_PASSWORD,
        "business_type": "Food & Beverage",
        **overrides,
    }
    response = client.post("/api/auth/register", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


def connect_sheet(
    client: TestClient,
    sheets: SharedSheets,
    key: str,
    rows: list[list[Any]],
    *,
    name: str | None = None,
    date_order: str = "auto",
    gid: int = 0,
) -> dict[str, Any]:
    """Share ``rows`` by link and add them as a data source, which imports them at once.

    Returns the import preview (``["data_source"]["id"]`` is the new data source).
    ``date_order`` is "auto", "day_first" (en_IN) or "month_first" (en_US).
    """
    url = sheets.add(key, rows, gid)
    response = client.post("/api/data-sources/link", json={"url": url, "name": name, "date_order": date_order})
    assert response.status_code == 201, response.text
    return response.json()


SALES_ROWS: list[list[Any]] = [
    ["Date", "Product", "Category", "Quantity", "Unit Price", "Sales", "Paid"],
    ["1/5/2026", "Sourdough Loaf", "Bread", 12, 6.5, "$78.00", True],
    ["1/5/2026", "Croissant", "Pastry", 30, 3.25, "$97.50", True],
    ["1/6/2026", "Baguette", "Bread", 18, 4, "$72.00", False],
    ["1/7/2026", "Cinnamon Roll", "Pastry", 22, 4.75, "$104.50", True],
    ["1/8/2026", "Rye Bread", "Bread", 7, 7.25, "$50.75"],
    ["1/9/2026", "Croissant", "Pastry", 41, 3.25, "$133.25", True],
]
