"""Structure detection and the import lifecycle (with an in-memory sheet reader)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import func, select

from app.core.database import utcnow
from app.core.errors import DatasetTooLargeError, EmptySheetError, InvalidWorksheetError
from app.models import (
    Business,
    ConnectionStatus,
    DataImport,
    DataSource,
    DataSourceProvider,
    ImportStatus,
    RawDataRow,
    User,
)
from app.services.ingestion_service import (
    ImportInProgressError,
    analyze_sheet_values,
    classify_date_text,
    classify_number_text,
    classify_value,
    column_letter,
    run_import,
)
from app.services.sheet_types import SheetTab, SpreadsheetMetadata
from app.services.simple_sources import SheetLinkUnavailableError
from app.services.source_gateway import source_gateway
from tests.conftest import SALES_ROWS, SharedSheets

LIMITS = {"max_rows": 1_000, "max_columns": 50}
SHEET_KEY = "1SalesSheetId-shared-link"


class FakeGateway:
    """A sheet reader serving typed values (as an Excel upload would) from tabs keyed by sheet id."""

    def __init__(self, title: str, tabs: dict[int, tuple[str, list[list[Any]]]]):
        self.title = title
        self.tabs = tabs
        self.calls: list[tuple[str, Any]] = []

    def get_spreadsheet(self, spreadsheet_id: str) -> SpreadsheetMetadata:
        self.calls.append(("get_spreadsheet", spreadsheet_id))
        sheets = [
            SheetTab(sheet_id=sheet_id, title=title, index=index, grid_row_count=len(values),
                     grid_column_count=max((len(row) for row in values), default=0), hidden=False)  # fmt: skip
            for index, (sheet_id, (title, values)) in enumerate(self.tabs.items())
        ]
        return SpreadsheetMetadata(id=spreadsheet_id, title=self.title, url=None, sheets=sheets)

    def get_sheet_values(self, spreadsheet_id: str, sheet_title: str) -> list[list[Any]]:
        self.calls.append(("get_sheet_values", (spreadsheet_id, sheet_title)))
        return next(values for title, values in self.tabs.values() if title == sheet_title)


def analyze(values):
    return analyze_sheet_values(values, **LIMITS)


class TestValueClassification:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("1234", "integer"),
            ("1,234", "integer"),
            ("1,234,567.89", "decimal"),
            ("$78.00", "decimal"),
            ("-$12.50", "decimal"),
            ("(45)", "integer"),
            ("12.5%", "decimal"),
            ("€1,200", "integer"),
            ("00123", None),  # identifier with leading zeros
            ("12,34", None),  # not a valid thousands grouping
            ("SKU-123", None),
            ("", None),
        ],
    )
    def test_numbers_in_text(self, text, expected):
        assert classify_number_text(text) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("2026-01-05", "date"),
            ("1/5/2026", "date"),
            ("31/01/2026", "date"),
            ("31.01.2026", "date"),
            ("Jan 5, 2026", "date"),
            ("Sept. 5, 2026", "date"),
            ("5-Jan-26", "date"),
            ("2026-01-05T14:30:00Z", "datetime"),
            ("1/5/2026 14:30:00", "datetime"),
            ("1/5/2026 2:30 PM", "datetime"),
            ("13/45/2026", None),
            ("1/5/2026 25:00", None),
            ("Q1 2026", None),
            ("Sourdough Loaf", None),
        ],
    )
    def test_dates_in_text(self, text, expected):
        assert classify_date_text(text) == expected

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(True, "boolean"), ("FALSE", "boolean"), (12, "integer"), (12.0, "integer"), (6.5, "decimal"), ("Bread", "text")],
    )
    def test_typed_values(self, value, expected):
        assert classify_value(value) == expected

    def test_column_letters(self):
        assert [column_letter(i) for i in (0, 25, 26, 51, 701, 702)] == ["A", "Z", "AA", "AZ", "ZZ", "AAA"]


class TestStructureDetection:
    def test_realistic_sales_sheet(self):
        structure = analyze(SALES_ROWS)

        assert structure.header_row_number == 1
        assert structure.row_count == 6
        assert structure.column_count == 7
        assert [(c.name, c.inferred_type) for c in structure.columns] == [
            ("Date", "date"),
            ("Product", "text"),
            ("Category", "text"),
            ("Quantity", "integer"),
            ("Unit Price", "decimal"),
            ("Sales", "decimal"),
            ("Paid", "boolean"),
        ]
        paid = structure.columns[6]
        assert (paid.non_empty_count, paid.empty_count) == (5, 1)  # short row padded with None
        assert structure.columns[1].sample_values == ["Sourdough Loaf", "Croissant", "Baguette"]
        # Raw values are kept exactly as they were read.
        assert structure.rows[0].values == ["1/5/2026", "Sourdough Loaf", "Bread", 12, 6.5, "$78.00", True]
        assert structure.rows[4].values[-1] is None
        assert [r.row_number for r in structure.rows] == [2, 3, 4, 5, 6, 7]
        assert structure.warnings == []

    def test_blank_and_duplicate_headers_are_named_and_reported(self):
        structure = analyze([["Product", "", "product", "Sales"], ["A", "x", "B", 10]])
        assert [c.name for c in structure.columns] == ["Product", "Column B", "product (2)", "Sales"]
        assert any("no header" in w for w in structure.warnings)
        assert any("Duplicate column names" in w for w in structure.warnings)

    def test_leading_blank_rows_and_interior_blank_rows(self):
        structure = analyze([[], ["", "  "], ["Date", "Sales"], ["1/5/2026", 10], [], ["", None], ["1/6/2026", 12]])
        assert structure.header_row_number == 3
        assert [r.row_number for r in structure.rows] == [4, 7]
        assert structure.skipped_empty_rows == 2
        assert any("row 3 was used as the header row" in w for w in structure.warnings)
        assert any("Skipped 2 empty row" in w for w in structure.warnings)

    def test_data_right_of_the_last_header_gets_a_column(self):
        structure = analyze([["Date", "Sales"], ["1/5/2026", 10, "note"]])
        assert [c.name for c in structure.columns] == ["Date", "Sales", "Column C"]
        assert any("right of the last header" in w for w in structure.warnings)

    def test_mostly_numeric_column_with_text_is_flagged(self):
        rows = [["Sales"]] + [[v] for v in (10, 12, 14, 9, "N/A")]
        structure = analyze(rows)
        assert structure.columns[0].inferred_type == "text"
        assert any("mostly numbers" in w for w in structure.warnings)

    def test_mixed_integer_and_decimal_is_decimal_and_all_empty_is_empty(self):
        structure = analyze([["Amount", "Notes", "Key"], [1, None, "x"], [2.5, "", "y"]])
        assert [c.inferred_type for c in structure.columns] == ["decimal", "empty", "text"]

    @pytest.mark.parametrize("values", [[], [[]], [["", None], ["   "]]])
    def test_empty_sheet_is_rejected(self, values):
        with pytest.raises(EmptySheetError):
            analyze(values)

    def test_header_only_sheet_is_rejected_with_specific_message(self):
        with pytest.raises(EmptySheetError, match="only has a header row"):
            analyze([["Date", "Sales"], [], [""]])

    def test_row_and_column_limits(self):
        with pytest.raises(DatasetTooLargeError, match="3 data rows"):
            analyze_sheet_values([["A"], [1], [2], [3]], max_rows=2, max_columns=10)
        with pytest.raises(DatasetTooLargeError, match="4 columns"):
            analyze_sheet_values([["A", "B", "C", "D"], [1, 2, 3, 4]], max_rows=10, max_columns=3)


@pytest.fixture
def data_source(db) -> DataSource:
    user = User(full_name="Olivia", email="olivia@example.com", password_hash="x")
    user.business = Business(business_name="Olivia's Bakery")
    db.add(user)
    db.flush()
    source = DataSource(
        business_id=user.business.id,
        provider=DataSourceProvider.SHEET_LINK,
        spreadsheet_id=SHEET_KEY,
        spreadsheet_name="Sales (old name)",
        sheet_id=0,
        sheet_name="Sheet1",
        source_url=SharedSheets.url(SHEET_KEY),
        connection_status=ConnectionStatus.PENDING,
    )
    db.add(source)
    db.commit()
    return source


class TestRunImport:
    def test_success_stores_raw_rows_and_updates_source(self, db, settings, data_source):
        # The tab was renamed; it is found by its stable sheet id.
        gateway = FakeGateway("Sales 2026", {0: ("Sales", SALES_ROWS)})

        data_import = run_import(db, data_source, gateway, settings)

        assert data_import.status == ImportStatus.SUCCEEDED
        assert (data_import.row_count, data_import.column_count) == (6, 7)
        assert data_import.columns[3] == {
            "index": 3,
            "name": "Quantity",
            "inferred_type": "integer",
            "non_empty_count": 6,
            "empty_count": 0,
            "sample_values": [12, 30, 18],
        }
        assert data_import.completed_at is not None

        rows = list(db.scalars(select(RawDataRow).order_by(RawDataRow.row_number)))
        assert [r.row_number for r in rows] == [2, 3, 4, 5, 6, 7]
        assert rows[1].values == ["1/5/2026", "Croissant", "Pastry", 30, 3.25, "$97.50", True]

        db.refresh(data_source)
        assert data_source.connection_status == ConnectionStatus.CONNECTED
        assert (data_source.row_count, data_source.column_count) == (6, 7)
        assert data_source.spreadsheet_name == "Sales 2026"
        assert data_source.sheet_name == "Sales"
        assert data_source.last_sync_at is not None
        assert data_source.last_error is None
        assert ("get_sheet_values", (SHEET_KEY, "Sales")) in gateway.calls

    def test_empty_sheet_fails_with_recorded_status(self, db, settings, data_source):
        gateway = FakeGateway("Sales 2026", {0: ("Sales", [])})

        with pytest.raises(EmptySheetError):
            run_import(db, data_source, gateway, settings)

        data_import = db.scalar(select(DataImport))
        assert data_import.status == ImportStatus.FAILED
        assert data_import.error_code == "EMPTY_SHEET"
        assert data_import.completed_at is not None
        assert db.scalar(select(func.count(RawDataRow.id))) == 0
        db.refresh(data_source)
        assert data_source.connection_status == ConnectionStatus.ERROR
        assert "empty" in data_source.last_error

    def test_deleted_worksheet_fails_cleanly(self, db, settings, data_source):
        gateway = FakeGateway("Sales 2026", {5: ("Other tab", [])})
        with pytest.raises(InvalidWorksheetError):
            run_import(db, data_source, gateway, settings)
        assert db.scalar(select(DataImport)).error_code == "INVALID_WORKSHEET"

    def test_read_failure_is_recorded(self, db, settings, shared_sheets, data_source):
        # Read through the real link reader while Google Sheets is answering with an error.
        shared_sheets.add(SHEET_KEY, SALES_ROWS)
        shared_sheets.status[SHEET_KEY] = 500
        with pytest.raises(SheetLinkUnavailableError), source_gateway(data_source) as gateway:
            run_import(db, data_source, gateway, settings)
        assert db.scalar(select(DataImport)).error_code == "SHEET_LINK_UNAVAILABLE"
        assert len(shared_sheets.requests) == 1
        db.refresh(data_source)
        assert data_source.connection_status == ConnectionStatus.ERROR

    def test_reimport_replaces_snapshot_but_keeps_history(self, db, settings, data_source):
        gateway = FakeGateway("Sales 2026", {0: ("Sales", SALES_ROWS)})
        first = run_import(db, data_source, gateway, settings)
        gateway.tabs[0] = ("Sales", SALES_ROWS[:3])
        second = run_import(db, data_source, gateway, settings)

        assert db.scalar(select(func.count(DataImport.id))) == 2
        assert {r.data_import_id for r in db.scalars(select(RawDataRow))} == {second.id}
        assert db.scalar(select(func.count(RawDataRow.id))) == 2
        assert first.id != second.id
        db.refresh(data_source)
        assert data_source.row_count == 2

    def test_concurrent_import_is_refused(self, db, settings, data_source):
        db.add(DataImport(data_source_id=data_source.id, status=ImportStatus.RUNNING))
        db.commit()
        gateway = FakeGateway("Sales 2026", {0: ("Sales", SALES_ROWS)})
        with pytest.raises(ImportInProgressError):
            run_import(db, data_source, gateway, settings)
        assert gateway.calls == []  # refused before the sheet is read

    def test_stale_running_import_does_not_block(self, db, settings, data_source):
        db.add(
            DataImport(
                data_source_id=data_source.id,
                status=ImportStatus.RUNNING,
                started_at=utcnow() - timedelta(hours=1),
            )
        )
        db.commit()
        gateway = FakeGateway("Sales 2026", {0: ("Sales", SALES_ROWS)})
        assert run_import(db, data_source, gateway, settings).status == ImportStatus.SUCCEEDED

        db.expire_all()
        stale = db.scalar(select(DataImport).order_by(DataImport.id).limit(1))
        assert stale.status == ImportStatus.FAILED
        assert stale.error_code == "IMPORT_INTERRUPTED"
        assert stale.completed_at is not None
