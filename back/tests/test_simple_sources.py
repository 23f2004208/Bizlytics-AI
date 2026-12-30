"""Bringing data in without Google sign-in: uploaded CSV/Excel files and shared-link Google Sheets."""

from __future__ import annotations

import base64
import csv
import io
from datetime import date, datetime, timedelta

import httpx2
import pytest
from openpyxl import Workbook

from app.core.database import utcnow
from app.models import DataSource, DataSourceProvider
from app.services import simple_sources, sync_service
from tests.conftest import register
from tests.datasets import bakery_sheet

SHEET_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"


def csv_bytes(rows) -> bytes:
    buffer = io.StringIO()
    csv.writer(buffer).writerows(rows)
    return buffer.getvalue().encode()


def upload_body(rows, filename="sales.csv", **extra) -> dict:
    return {"filename": filename, "content_base64": base64.b64encode(csv_bytes(rows)).decode(), **extra}


@pytest.fixture
def owner(client):
    return register(client)  # no Google connection at all


class LinkServer:
    def __init__(self, rows):
        self.rows = rows
        self.status = 200
        self.html = False
        self.urls: list[str] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.urls.append(str(request.url))
        if self.html:
            return httpx2.Response(200, text="<!DOCTYPE html><html>Sign in</html>", headers={"content-type": "text/html"})
        return httpx2.Response(self.status, content=csv_bytes(self.rows), headers={"content-type": "text/csv"})


@pytest.fixture
def link_server(monkeypatch):
    server = LinkServer(bakery_sheet(days=30))
    monkeypatch.setattr(simple_sources, "LINK_TRANSPORT", httpx2.MockTransport(server.handler))
    return server


class TestParsingLinks:
    @pytest.mark.parametrize(
        ("url", "key", "gid", "published"),
        [
            (f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/edit#gid=0", SHEET_ID, 0, False),
            (f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/edit?usp=sharing", SHEET_ID, 0, False),
            (f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/edit?gid=123456#gid=123456", SHEET_ID, 123456, False),
            (f"  https://docs.google.com/spreadsheets/u/1/d/{SHEET_ID}/htmlview  ", SHEET_ID, 0, False),
            ("https://docs.google.com/spreadsheets/d/e/2PACX-1vQabcdefghijklmnopqrstuvwxyz/pubhtml?gid=7", "e/2PACX-1vQabcdefghijklmnopqrstuvwxyz", 7, True),
        ],
    )  # fmt: skip
    def test_links_people_copy_are_understood(self, url, key, gid, published):
        link = simple_sources.parse_sheet_link(url)
        assert (link.key, link.gid, link.published) == (key, gid, published)
        assert link.csv_url.startswith("https://docs.google.com/spreadsheets/d/")
        assert "csv" in link.csv_url

    @pytest.mark.parametrize("url", ["", "https://example.com/sheet", "docs.google.com/document/d/abc", "not a link"])
    def test_other_links_are_refused_with_instructions(self, url):
        with pytest.raises(simple_sources.InvalidSheetLinkError) as error:
            simple_sources.parse_sheet_link(url)
        assert "docs.google.com/spreadsheets" in error.value.message


class TestReadingFiles:
    def test_csv_with_semicolons(self):
        rows = simple_sources.read_upload("sales.csv", b"Date;Product;Amount\n2026-01-05;Bread;12,50\n")
        assert rows == [["Date", "Product", "Amount"], ["2026-01-05", "Bread", "12,50"]]

    def test_excel_dates_and_numbers(self):
        book = Workbook()
        sheet = book.active
        sheet.append(["Date", "Product", "Amount"])
        sheet.append([datetime(2026, 1, 5), "Bread", 12.5])
        sheet.append([date(2026, 1, 6), "Butter", 3])
        buffer = io.BytesIO()
        book.save(buffer)
        rows = simple_sources.read_upload("sales.xlsx", buffer.getvalue())
        assert rows == [["Date", "Product", "Amount"], ["2026-01-05", "Bread", 12.5], ["2026-01-06", "Butter", 3]]

    @pytest.mark.parametrize(("name", "content", "code"), [
        ("sales.pdf", b"%PDF", "UNSUPPORTED_FILE"),
        ("sales.xls", b"\xd0\xcf", "UNSUPPORTED_FILE"),
        ("sales.xlsx", b"not a zip", "UNSUPPORTED_FILE"),
        ("sales.csv", b"", "EMPTY_SHEET"),
    ])  # fmt: skip
    def test_unusable_files_say_what_to_do(self, name, content, code):
        with pytest.raises(Exception) as error:
            simple_sources.read_upload(name, content)
        assert error.value.code == code


class TestUpload:
    def test_a_file_becomes_a_data_source_without_google(self, client, owner):
        response = client.post("/api/data-sources/upload", json=upload_body(bakery_sheet(days=30), date_order="day_first"))
        assert response.status_code == 201, response.text
        body = response.json()
        source = body["data_source"]
        assert source["provider"] == "FILE_UPLOAD" and source["spreadsheet_url"] is None
        assert source["connection_status"] == "CONNECTED"
        assert body["processing"]["status"] == "COMPLETED" and body["processing"]["rows_rejected"] == 0
        summary = client.get("/api/dashboard/summary").json()
        assert summary["dataset"]["data_source_id"] == source["id"]

    def test_a_new_version_is_compared_like_a_sync(self, client, owner, db):
        rows = bakery_sheet(days=30)
        source_id = client.post("/api/data-sources/upload", json=upload_body(rows)).json()["data_source"]["id"]
        changed = [*rows, [rows[-1][0], "T99999", "Baguette", "Bread", 2, 8.0]]
        response = client.post(f"/api/data-sources/{source_id}/upload", json=upload_body(changed, "sales-v2.csv"))
        assert response.status_code == 200, response.text
        latest = client.get(f"/api/data-sources/{source_id}/sync").json()["latest"]
        assert (latest["status"], latest["new_rows"], latest["updated_rows"], latest["removed_rows"]) == ("SUCCESS", 1, 0, 0)
        assert response.json()["data_source"]["sheet_name"] == "sales-v2.csv"

        again = client.post(f"/api/data-sources/{source_id}/upload", json=upload_body(changed, "sales-v2.csv"))
        assert again.status_code == 200
        assert client.get(f"/api/data-sources/{source_id}/sync").json()["latest"]["changed"] is False

    def test_sync_now_asks_for_a_new_file_instead(self, client, owner):
        source_id = client.post("/api/data-sources/upload", json=upload_body(bakery_sheet(days=10))).json()["data_source"]["id"]
        response = client.post(f"/api/data-sources/{source_id}/sync")
        assert response.status_code == 409 and response.json()["error"]["code"] == "UPLOAD_REQUIRED"

    def test_a_bad_file_leaves_nothing_behind(self, client, owner, db):
        body = {"filename": "sales.pdf", "content_base64": base64.b64encode(b"%PDF-1.7").decode()}
        assert client.post("/api/data-sources/upload", json=body).status_code == 422
        assert client.get("/api/data-sources").json() == []

    def test_another_business_cannot_replace_the_file(self, client, owner, make_client):
        source_id = client.post("/api/data-sources/upload", json=upload_body(bakery_sheet(days=10))).json()["data_source"]["id"]
        other = make_client()
        register(other, email="someone@else.example.com")
        assert other.post(f"/api/data-sources/{source_id}/upload", json=upload_body(bakery_sheet(days=12))).status_code == 404


class TestSheetLink:
    URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/edit#gid=0"

    def test_a_shared_sheet_is_imported_without_google_sign_in(self, client, owner, link_server):
        response = client.post("/api/data-sources/link", json={"url": self.URL, "name": "Shop sales"})
        assert response.status_code == 201, response.text
        source = response.json()["data_source"]
        assert source["provider"] == "SHEET_LINK" and source["spreadsheet_name"] == "Shop sales"
        assert source["spreadsheet_url"].endswith("/edit#gid=0")
        assert link_server.urls == [f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid=0"]
        assert response.json()["processing"]["status"] == "COMPLETED"

    def test_a_sheet_that_is_not_shared_explains_how_to_share_it(self, client, owner, link_server):
        link_server.html = True
        response = client.post("/api/data-sources/link", json={"url": self.URL})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "SHEET_NOT_SHARED"
        assert "Anyone with the link" in response.json()["error"]["message"]
        assert client.get("/api/data-sources").json() == []

    def test_sync_now_reads_the_link_again_and_finds_changes(self, client, owner, link_server):
        source_id = client.post("/api/data-sources/link", json={"url": self.URL}).json()["data_source"]["id"]
        link_server.rows = [*link_server.rows, [link_server.rows[-1][0], "T99999", "Baguette", "Bread", 1, 4.0]]
        assert client.post(f"/api/data-sources/{source_id}/sync").status_code == 202
        latest = client.get(f"/api/data-sources/{source_id}/sync").json()["latest"]
        assert (latest["status"], latest["new_rows"]) == ("SUCCESS", 1)

    def test_unsharing_the_sheet_fails_the_sync_and_keeps_the_data(self, client, owner, link_server):
        source_id = client.post("/api/data-sources/link", json={"url": self.URL}).json()["data_source"]["id"]
        link_server.status = 403
        client.post(f"/api/data-sources/{source_id}/sync")
        state = client.get(f"/api/data-sources/{source_id}/sync").json()
        assert state["status"] == "FAILED" and state["connection_status"] == "ERROR"
        assert "Anyone with the link" in state["latest"]["error_message"]
        assert client.get("/api/dashboard/summary").status_code == 200

    def test_the_scheduler_includes_links_but_not_uploads(self, client, owner, link_server, db, settings):
        client.post("/api/data-sources/link", json={"url": self.URL})
        client.post("/api/data-sources/upload", json=upload_body(bakery_sheet(days=10)))
        due = sync_service.due_sources(db, settings, now=utcnow() + timedelta(days=1))
        assert [source.provider for source in due] == [DataSourceProvider.SHEET_LINK]
        assert db.query(DataSource).count() == 2
