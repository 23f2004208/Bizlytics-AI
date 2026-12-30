"""Initial ingestion: read a worksheet, detect its basic structure, store it raw.

Phase 1 deliberately stops at structure: headers, rows, column counts and basic
types. Values are stored exactly as they were read (typed numbers and booleans
from Excel, text from CSV, dates as displayed text) so Phase 2 analytics can clean
and model them.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any

from sqlalchemy import delete, insert, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.database import utcnow
from app.core.errors import (
    AppError,
    DatasetTooLargeError,
    EmptySheetError,
    InvalidWorksheetError,
)
from app.models import ConnectionStatus, DataImport, DataSource, ImportStatus, RawDataRow
from app.services.sheet_types import SheetsGateway, SheetTab, SpreadsheetMetadata
from app.services.value_parsing import parse_date, parse_number

logger = logging.getLogger("bizlytics.ingestion")

# Basic column types reported in the preview.
INTEGER, DECIMAL, BOOLEAN, DATE, DATETIME, TEXT, EMPTY = (
    "integer",
    "decimal",
    "boolean",
    "date",
    "datetime",
    "text",
    "empty",
)

SAMPLE_SIZE = 3
# An import still RUNNING after this long is assumed to have crashed.
STALE_IMPORT_AFTER = timedelta(minutes=10)


class ImportInProgressError(AppError):
    status_code = 409
    code = "IMPORT_IN_PROGRESS"
    message = "An import for this data source is already running. Please wait for it to finish."


# --- Structure detection -------------------------------------------------------


@dataclass
class ColumnProfile:
    index: int
    name: str
    inferred_type: str
    non_empty_count: int
    empty_count: int
    sample_values: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedRow:
    row_number: int  # 1-based row number in the sheet
    values: list[Any]


@dataclass
class DatasetStructure:
    header_row_number: int
    columns: list[ColumnProfile]
    rows: list[ParsedRow]
    skipped_empty_rows: int
    warnings: list[str]

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        return len(self.columns)


def column_letter(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA (spreadsheet column naming)."""
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def normalize_cell(value: Any) -> Any:
    """Keep typed values; treat blank strings as missing (None)."""
    if value is None:
        return None
    if isinstance(value, bool | int | float):
        return value
    text = str(value)
    return text if text.strip() else None


def classify_number_text(text: str) -> str | None:
    """Return INTEGER/DECIMAL for numeric text like "1,234", "₹1,23,456", "$12.50", "(45)", "12%"."""
    parsed = parse_number(text)
    if parsed is None:
        return None
    digits = text.strip().lstrip("(+-$€£₹¥").strip()
    # Leading zeros ("00123") are identifiers such as ZIP codes or SKUs, not numbers.
    if len(digits) > 1 and digits[0] == "0" and digits[1] not in ".,":
        return None
    return DECIMAL if parsed.has_fraction_digits else INTEGER


def classify_date_text(text: str) -> str | None:
    """Return DATE/DATETIME for common date (and date-time) text, else None."""
    parsed = parse_date(text)
    if parsed is None:
        return None
    return DATETIME if parsed.has_time else DATE


def classify_value(value: Any) -> str:
    if isinstance(value, bool):
        return BOOLEAN
    if isinstance(value, int):
        return INTEGER
    if isinstance(value, float):
        return INTEGER if value.is_integer() else DECIMAL
    text = str(value)
    if text.strip().lower() in ("true", "false"):
        return BOOLEAN
    return classify_number_text(text) or classify_date_text(text) or TEXT


def infer_column_type(kinds: dict[str, int]) -> str:
    present = {kind for kind, count in kinds.items() if count}
    if not present:
        return EMPTY
    if present == {INTEGER}:
        return INTEGER
    if present <= {INTEGER, DECIMAL}:
        return DECIMAL
    if present == {BOOLEAN}:
        return BOOLEAN
    if present == {DATE}:
        return DATE
    if present <= {DATE, DATETIME}:
        return DATETIME
    return TEXT


def _unique_headers(raw_headers: list[Any], width: int, warnings: list[str]) -> list[str]:
    names: list[str] = []
    seen: dict[str, int] = {}
    blank_columns: list[str] = []
    renamed: list[str] = []
    for index in range(width):
        raw = raw_headers[index] if index < len(raw_headers) else None
        name = str(raw).strip() if raw is not None else ""
        if not name:
            name = f"Column {column_letter(index)}"
            blank_columns.append(column_letter(index))
        key = name.casefold()
        if key in seen:
            seen[key] += 1
            new_name = f"{name} ({seen[key]})"
            renamed.append(f"'{name}' → '{new_name}'")
            name = new_name
            key = name.casefold()
        seen.setdefault(key, 1)
        names.append(name)
    if blank_columns:
        warnings.append(
            f"{len(blank_columns)} column(s) had no header and were named by their letter "
            f"({', '.join(blank_columns[:5])}{'…' if len(blank_columns) > 5 else ''})."
        )
    if renamed:
        warnings.append(f"Duplicate column names were made unique: {', '.join(renamed[:5])}.")
    return names


def analyze_sheet_values(
    values: list[list[Any]], *, max_rows: int, max_columns: int
) -> DatasetStructure:
    """Detect header row, normalise rows and infer basic column types."""
    rows = [[normalize_cell(cell) for cell in row] for row in values]
    header_index = next((i for i, row in enumerate(rows) if any(c is not None for c in row)), None)
    if header_index is None:
        raise EmptySheetError()

    warnings: list[str] = []
    if header_index > 0:
        warnings.append(
            f"Rows 1–{header_index} are empty, so row {header_index + 1} was used as the header row."
        )

    header = rows[header_index]
    data = rows[header_index + 1 :]
    width = max([len(header), *(len(row) for row in data)])
    if width > max_columns:
        raise DatasetTooLargeError(
            f"This worksheet has {width:,} columns; the import limit is {max_columns:,}."
        )

    header_width = max((i + 1 for i, c in enumerate(header) if c is not None), default=0)
    if width > header_width:
        extra = width - header_width
        warnings.append(f"Found data in {extra} column(s) to the right of the last header.")
    names = _unique_headers(header, width, warnings)

    parsed: list[ParsedRow] = []
    skipped_empty = 0
    for offset, row in enumerate(data):
        if all(cell is None for cell in row):
            skipped_empty += 1
            continue
        # The API omits trailing empty cells, so rows can be shorter than the header.
        padded = row + [None] * (width - len(row))
        parsed.append(ParsedRow(row_number=header_index + 2 + offset, values=padded))

    if not parsed:
        raise EmptySheetError(
            "This worksheet only has a header row. Add at least one row of sales data below the headers."
        )
    if len(parsed) > max_rows:
        raise DatasetTooLargeError(
            f"This worksheet has {len(parsed):,} data rows; the current import limit is {max_rows:,}."
        )
    if skipped_empty:
        warnings.append(f"Skipped {skipped_empty} empty row(s) inside the data.")

    columns: list[ColumnProfile] = []
    for index, name in enumerate(names):
        kinds: dict[str, int] = {}
        samples: list[Any] = []
        non_empty = 0
        for row in parsed:
            value = row.values[index]
            if value is None:
                continue
            non_empty += 1
            kind = classify_value(value)
            kinds[kind] = kinds.get(kind, 0) + 1
            if len(samples) < SAMPLE_SIZE and value not in samples:
                samples.append(value)
        inferred = infer_column_type(kinds)
        numeric = kinds.get(INTEGER, 0) + kinds.get(DECIMAL, 0)
        text_count = kinds.get(TEXT, 0)
        if inferred == TEXT and text_count and numeric / non_empty >= 0.8:
            warnings.append(
                f"Column '{name}' is mostly numbers but has {text_count} non-numeric value(s)."
            )
        columns.append(
            ColumnProfile(
                index=index,
                name=name,
                inferred_type=inferred,
                non_empty_count=non_empty,
                empty_count=len(parsed) - non_empty,
                sample_values=samples,
            )
        )

    return DatasetStructure(
        header_row_number=header_index + 1,
        columns=columns,
        rows=parsed,
        skipped_empty_rows=skipped_empty,
        warnings=warnings,
    )


# --- Import orchestration ----------------------------------------------------------


def _ensure_no_running_import(db: Session, data_source: DataSource) -> None:
    cutoff = utcnow() - STALE_IMPORT_AFTER
    running = db.scalar(
        select(DataImport.id).where(
            DataImport.data_source_id == data_source.id,
            DataImport.status == ImportStatus.RUNNING,
            DataImport.started_at > cutoff,
        )
    )
    if running is not None:
        raise ImportInProgressError()
    # Close out imports that never finished (e.g. the server restarted mid-import).
    db.execute(
        update(DataImport)
        .where(
            DataImport.data_source_id == data_source.id,
            DataImport.status == ImportStatus.RUNNING,
            DataImport.started_at <= cutoff,
        )
        .values(
            status=ImportStatus.FAILED,
            error_code="IMPORT_INTERRUPTED",
            error_message="This import was interrupted before it finished.",
            completed_at=utcnow(),
        )
    )


def _mark_failed(db: Session, data_source: DataSource, data_import: DataImport, error: AppError) -> None:
    data_import.status = ImportStatus.FAILED
    data_import.error_code = error.code
    data_import.error_message = error.message[:500]
    data_import.completed_at = utcnow()
    data_source.connection_status = ConnectionStatus.ERROR
    data_source.last_error = error.message[:500]
    db.commit()


@dataclass
class FetchedSheet:
    """A worksheet as read from Google just now, with its detected structure."""

    metadata: SpreadsheetMetadata
    sheet: SheetTab
    structure: DatasetStructure


def fetch_sheet(data_source: DataSource, gateway: SheetsGateway, settings: Settings) -> FetchedSheet:
    """Read the worksheet and detect its structure. Writes nothing; raises ``AppError``."""
    metadata = gateway.get_spreadsheet(data_source.spreadsheet_id)
    # Look the tab up by its stable sheetId so renamed tabs keep working.
    sheet = metadata.find_sheet(data_source.sheet_id)
    if sheet is None:
        raise InvalidWorksheetError(
            "The selected worksheet no longer exists in this spreadsheet. Please choose another worksheet."
        )
    values = gateway.get_sheet_values(data_source.spreadsheet_id, sheet.title)
    structure = analyze_sheet_values(values, max_rows=settings.import_max_rows, max_columns=settings.import_max_columns)
    return FetchedSheet(metadata, sheet, structure)


def start_import(db: Session, data_source: DataSource) -> DataImport:
    """Record that an import is running (refused while another one is)."""
    _ensure_no_running_import(db, data_source)
    data_import = DataImport(data_source_id=data_source.id, status=ImportStatus.RUNNING)
    db.add(data_import)
    db.commit()
    return data_import


def fail_import(db: Session, data_source: DataSource, data_import: DataImport, error: AppError) -> None:
    db.rollback()
    _mark_failed(db, data_source, data_import, error)
    logger.info("Import %s failed: %s", data_import.id, error.code)


def run_import(
    db: Session, data_source: DataSource, gateway: SheetsGateway, settings: Settings
) -> DataImport:
    """Fetch the worksheet, analyse it and store a raw snapshot. Records real status."""
    data_import = start_import(db, data_source)
    try:
        fetched = fetch_sheet(data_source, gateway, settings)
    except AppError as exc:
        fail_import(db, data_source, data_import, exc)
        raise
    store_snapshot(db, data_source, data_import, fetched)
    return data_import


def store_snapshot(db: Session, data_source: DataSource, data_import: DataImport, fetched: FetchedSheet) -> None:
    """Replace the stored raw snapshot with this fetch and mark the import succeeded."""
    metadata, sheet, structure = fetched.metadata, fetched.sheet, fetched.structure
    try:
        db.execute(
            insert(RawDataRow),
            [
                {"data_import_id": data_import.id, "row_number": row.row_number, "values": row.values}
                for row in structure.rows
            ],
        )
        # Keep only the newest raw snapshot per data source; import history stays.
        previous_imports = select(DataImport.id).where(
            DataImport.data_source_id == data_source.id, DataImport.id != data_import.id
        )
        db.execute(delete(RawDataRow).where(RawDataRow.data_import_id.in_(previous_imports)))

        now = utcnow()
        data_import.status = ImportStatus.SUCCEEDED
        data_import.row_count = structure.row_count
        data_import.column_count = structure.column_count
        data_import.header_row_number = structure.header_row_number
        data_import.skipped_empty_rows = structure.skipped_empty_rows
        data_import.columns = [column.to_dict() for column in structure.columns]
        data_import.warnings = structure.warnings
        data_import.completed_at = now

        data_source.spreadsheet_name = metadata.title
        data_source.sheet_name = sheet.title
        data_source.spreadsheet_locale = metadata.locale
        data_source.connection_status = ConnectionStatus.CONNECTED
        data_source.row_count = structure.row_count
        data_source.column_count = structure.column_count
        data_source.last_sync_at = now
        data_source.last_error = None
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Could not store import %s", data_import.id)
        _mark_failed(
            db,
            data_source,
            data_import,
            AppError("The data could not be saved. Please try again.", code="DATABASE_ERROR"),
        )
        raise

    logger.info(
        "Import %s stored %s rows x %s columns", data_import.id, structure.row_count, structure.column_count
    )
