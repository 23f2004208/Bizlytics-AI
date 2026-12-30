"""Adding a sheet shared by link through the API: link -> import -> preview, then managing the data source."""

from __future__ import annotations

from sqlalchemy import func, select

from app.models import DataImport, DataSource, RawDataRow
from tests.conftest import SALES_ROWS, connect_sheet, register

SHEET_KEY = "1SalesSpreadsheetId-shared"


class TestOnboardingFlow:
    def test_full_flow_from_link_to_preview(self, client, settings, shared_sheets):
        register(client)
        url = shared_sheets.add(SHEET_KEY, SALES_ROWS)

        created = client.post("/api/data-sources/link", json={"url": url, "name": "Sales 2026"})
        assert created.status_code == 201, created.text
        preview = created.json()
        source = preview["data_source"]
        assert source["provider"] == "SHEET_LINK"
        assert source["spreadsheet_id"] == SHEET_KEY
        assert source["spreadsheet_name"] == "Sales 2026"
        assert (source["sheet_id"], source["sheet_name"]) == (0, "Sheet")
        assert source["spreadsheet_url"] == f"https://docs.google.com/spreadsheets/d/{SHEET_KEY}/edit#gid=0"
        assert len(shared_sheets.requests) == 1  # adding the link read the sheet once

        assert (preview["row_count"], preview["column_count"]) == (6, 7)
        assert [c["name"] for c in preview["columns"]] == [
            "Date", "Product", "Category", "Quantity", "Unit Price", "Sales", "Paid",
        ]
        assert [c["inferred_type"] for c in preview["columns"]] == [
            "date", "text", "text", "integer", "decimal", "decimal", "boolean",
        ]
        assert len(preview["rows"]) == settings.preview_row_limit == 5
        # A shared sheet arrives as CSV: every cell is text, exactly as the sheet displays it.
        assert preview["rows"][0] == {
            "row_number": 2,
            "values": ["1/5/2026", "Sourdough Loaf", "Bread", "12", "6.5", "$78.00", "True"],
        }
        assert source["connection_status"] == "CONNECTED"
        assert source["latest_import"]["status"] == "SUCCEEDED"
        assert source["last_sync_at"] is not None

        # Importing again reads the sheet again and serves the same data.
        imported = client.post(f"/api/data-sources/{source['id']}/import")
        assert imported.status_code == 200, imported.text
        assert len(shared_sheets.requests) == 2
        assert imported.json()["import_id"] != preview["import_id"]
        assert imported.json()["rows"] == preview["rows"]

        onboarding = client.get("/api/auth/me").json()["onboarding"]
        assert onboarding == {
            "has_data_source": True,
            "has_successful_import": True,
            "latest_data_source_id": source["id"],
        }

    def test_preview_is_served_from_the_database(self, client, shared_sheets):
        register(client)
        source_id = connect_sheet(client, shared_sheets, SHEET_KEY, SALES_ROWS)["data_source"]["id"]
        requests_before = len(shared_sheets.requests)

        preview = client.get(f"/api/data-sources/{source_id}/preview", params={"limit": 2}).json()

        assert len(shared_sheets.requests) == requests_before  # the sheet was not read again
        assert [r["row_number"] for r in preview["rows"]] == [2, 3]
        assert preview["preview_limit"] == 2

    def test_adding_the_same_link_twice_reuses_the_data_source(self, client, db, shared_sheets):
        register(client)
        first = connect_sheet(client, shared_sheets, SHEET_KEY, SALES_ROWS)["data_source"]
        second = connect_sheet(client, shared_sheets, SHEET_KEY, SALES_ROWS)["data_source"]
        assert first["id"] == second["id"]
        assert db.scalar(select(func.count(DataSource.id))) == 1


class TestValidationErrors:
    def test_unknown_sheet(self, client, db, shared_sheets):
        register(client)
        response = client.post("/api/data-sources/link", json={"url": shared_sheets.url("1DoesNotExist0000000123")})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "SHEET_NOT_SHARED"
        assert "could not be found" in response.json()["error"]["message"]
        assert db.scalar(select(func.count(DataSource.id))) == 0

    def test_malformed_link_is_rejected_before_reading_anything(self, client, db, shared_sheets):
        register(client)
        response = client.post("/api/data-sources/link", json={"url": "https://docs.google.com/spreadsheets/d/../../etc"})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "INVALID_SHEET_LINK"
        assert shared_sheets.requests == []
        assert db.scalar(select(func.count(DataSource.id))) == 0

    def test_empty_sheet_on_first_import_leaves_nothing_behind(self, client, db, shared_sheets):
        register(client)
        response = client.post("/api/data-sources/link", json={"url": shared_sheets.add(SHEET_KEY, [])})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "EMPTY_SHEET"
        assert db.scalar(select(func.count(DataSource.id))) == 0
        assert client.get("/api/data-sources").json() == []

    def test_empty_sheet_import_reports_error_and_records_failure(self, client, shared_sheets):
        register(client)
        first = connect_sheet(client, shared_sheets, SHEET_KEY, SALES_ROWS)
        source_id = first["data_source"]["id"]
        shared_sheets.values[(SHEET_KEY, 0)] = []

        response = client.post(f"/api/data-sources/{source_id}/import")
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "EMPTY_SHEET"

        source = client.get(f"/api/data-sources/{source_id}").json()
        assert source["connection_status"] == "ERROR"
        assert source["latest_import"]["status"] == "FAILED"
        assert source["latest_import"]["error_code"] == "EMPTY_SHEET"
        assert "empty" in source["last_error"]
        # The preview still shows the last import that succeeded.
        preview = client.get(f"/api/data-sources/{source_id}/preview")
        assert preview.status_code == 200
        assert preview.json()["import_id"] == first["import_id"]


class TestDeletion:
    def test_delete_removes_source_imports_and_rows(self, client, db, shared_sheets):
        register(client)
        source_id = connect_sheet(client, shared_sheets, SHEET_KEY, SALES_ROWS)["data_source"]["id"]
        assert db.scalar(select(func.count(RawDataRow.id))) == 6

        assert client.delete(f"/api/data-sources/{source_id}").status_code == 204
        assert db.scalar(select(func.count(DataSource.id))) == 0
        assert db.scalar(select(func.count(DataImport.id))) == 0
        assert db.scalar(select(func.count(RawDataRow.id))) == 0
        assert client.get("/api/data-sources").json() == []

    def test_reconnecting_a_disconnected_source_resets_status(self, client, shared_sheets):
        register(client)
        source_id = connect_sheet(client, shared_sheets, SHEET_KEY, SALES_ROWS)["data_source"]["id"]
        disconnected = client.post(f"/api/data-sources/{source_id}/disconnect").json()
        assert disconnected["connection_status"] == "DISCONNECTED"

        again = connect_sheet(client, shared_sheets, SHEET_KEY, SALES_ROWS)["data_source"]
        assert again["id"] == source_id
        assert again["connection_status"] == "CONNECTED"
        assert again["last_error"] is None
