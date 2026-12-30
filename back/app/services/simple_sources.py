"""Bringing sales data in, without connecting a Google account.

Two providers feed exactly the same pipeline
(``ingestion_service.fetch_sheet`` -> snapshot -> processing -> analytics):

* **FILE_UPLOAD** — a CSV or Excel (.xlsx) file the owner uploads. A new version is
  uploaded the same way, and is compared with the stored copy row by row like a sync.
* **SHEET_LINK** — a Google Sheet the owner has shared as "Anyone with the link can
  view" (or "Published to the web"). Google serves such a sheet as CSV at a public
  export address, so no sign-in, consent screen or Google Cloud project is involved,
  and the sheet can still be re-read on the background schedule.

Both are read through a small object with the two methods ``fetch_sheet`` uses
(``get_spreadsheet`` and ``get_sheet_values``), so nothing downstream knows the difference.
"""

from __future__ import annotations

import base64
import binascii
import csv
import io
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any

import httpx2
from fastapi import status

from app.core.errors import AppError, EmptySheetError
from app.models import DataSource, DataSourceProvider
from app.services.sheet_types import SheetTab, SpreadsheetMetadata

logger = logging.getLogger("bizlytics.sources")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# Read the CSV of a linked sheet with at most this many bytes (a 50,000-row sheet is a few MB).
MAX_LINK_BYTES = 20 * 1024 * 1024
LINK_TIMEOUT_SECONDS = 30.0
# The tab of an uploaded file or a linked sheet: there is only one.
SINGLE_SHEET_ID = 0

# How dates like 03/04/2026 should be read when the values themselves don't say.
DATE_ORDER_LOCALES = {"auto": None, "day_first": "en_IN", "month_first": "en_US"}

# Tests (and anyone behind a proxy) can swap the transport used to read linked sheets.
LINK_TRANSPORT: httpx2.BaseTransport | None = None


# --- Errors --------------------------------------------------------------------------------------


class InvalidSheetLinkError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "INVALID_SHEET_LINK"
    message = (
        "That doesn't look like a Google Sheets link. Open the sheet in your browser and copy the address from the "
        "address bar (it starts with https://docs.google.com/spreadsheets/d/)."
    )


class SheetNotPublicError(AppError):
    status_code = status.HTTP_403_FORBIDDEN
    code = "SHEET_NOT_SHARED"
    message = (
        "Bizlytics can't open this sheet. In Google Sheets, click Share, set General access to "
        "'Anyone with the link' (Viewer), then try again."
    )


class SheetLinkUnavailableError(AppError):
    status_code = status.HTTP_502_BAD_GATEWAY
    code = "SHEET_LINK_UNAVAILABLE"
    message = "Google Sheets didn't answer just now. Please try again in a minute."


class UnsupportedFileError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "UNSUPPORTED_FILE"
    message = "Upload a .csv or .xlsx file (Excel: File > Save As > Excel Workbook or CSV)."


class UploadRequiredError(AppError):
    status_code = status.HTTP_409_CONFLICT
    code = "UPLOAD_REQUIRED"
    message = "This data came from an uploaded file. Upload a new version of the file to update it."


# --- Google Sheet links ----------------------------------------------------------------------------

_SHEET_ID = re.compile(r"docs\.google\.com/spreadsheets/(?:u/\d+/)?d/(?P<id>[A-Za-z0-9_-]{20,128})")
_PUBLISHED_ID = re.compile(r"docs\.google\.com/spreadsheets/(?:u/\d+/)?d/e/(?P<id>2PACX-[A-Za-z0-9_-]{20,200})")
_GID = re.compile(r"[#?&]gid=(?P<gid>\d+)")


@dataclass(frozen=True)
class SheetLink:
    """Where a shared Google Sheet's CSV can be read without signing in."""

    key: str  # the document id, or "e/<published id>" for a "Publish to the web" link
    gid: int
    published: bool

    @property
    def csv_url(self) -> str:
        if self.published:
            return f"https://docs.google.com/spreadsheets/d/{self.key}/pub?output=csv&single=true&gid={self.gid}"
        return f"https://docs.google.com/spreadsheets/d/{self.key}/export?format=csv&gid={self.gid}"

    @property
    def view_url(self) -> str:
        if self.published:
            return f"https://docs.google.com/spreadsheets/d/{self.key}/pubhtml?gid={self.gid}"
        return f"https://docs.google.com/spreadsheets/d/{self.key}/edit#gid={self.gid}"


def parse_sheet_link(url: str) -> SheetLink:
    """Read the document and tab from a pasted link; raises ``InvalidSheetLinkError``."""
    text = (url or "").strip()
    gid_match = _GID.search(text)
    gid = int(gid_match.group("gid")) if gid_match else 0
    if gid > 2**31 - 1:
        raise InvalidSheetLinkError()
    if published := _PUBLISHED_ID.search(text):
        return SheetLink(f"e/{published.group('id')}", gid, True)
    if plain := _SHEET_ID.search(text):
        return SheetLink(plain.group("id"), gid, False)
    raise InvalidSheetLinkError()


def link_of(data_source: DataSource) -> SheetLink:
    return parse_sheet_link(data_source.source_url or "")


def _decode(content: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _csv_rows(text: str) -> list[list[Any]]:
    sample = text[:4096]
    try:
        dialect: Any = csv.Sniffer().sniff(sample, delimiters=",;\t|") if sample.strip() else csv.excel
    except csv.Error:
        dialect = csv.excel
    return [[cell if cell != "" else None for cell in row] for row in csv.reader(io.StringIO(text), dialect)]


class LinkedSheetGateway:
    """Reads a shared Google Sheet as CSV over plain HTTPS (no Google account involved)."""

    def __init__(self, data_source: DataSource, http: httpx2.Client):
        self.data_source = data_source
        self.link = link_of(data_source)
        self.http = http

    def get_spreadsheet(self, spreadsheet_id: str) -> SpreadsheetMetadata:
        return _metadata(self.data_source, self.link.view_url)

    def get_sheet_values(self, spreadsheet_id: str, sheet_title: str) -> list[list[Any]]:
        try:
            response = self.http.get(self.link.csv_url)
        except httpx2.HTTPError as exc:
            logger.info("Reading linked sheet %s failed: %s", self.data_source.id, exc)
            raise SheetLinkUnavailableError() from exc
        if response.status_code in (401, 403):
            raise SheetNotPublicError()
        if response.status_code == 404:
            raise SheetNotPublicError(
                "That sheet could not be found. Check the link, and that the sheet hasn't been deleted."
            )
        if response.status_code >= 400:
            raise SheetLinkUnavailableError()
        # A sheet that is not shared answers with Google's sign-in page (HTML), not CSV.
        if "text/html" in response.headers.get("content-type", "") or response.text[:200].lstrip().lower().startswith(
            ("<!doctype html", "<html")
        ):
            raise SheetNotPublicError()
        if len(response.content) > MAX_LINK_BYTES:
            raise AppError("This sheet is larger than the import limit.", code="DATASET_TOO_LARGE",
                           status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)  # fmt: skip
        return _csv_rows(_decode(response.content))


@contextmanager
def link_http_client() -> Iterator[httpx2.Client]:
    with httpx2.Client(transport=LINK_TRANSPORT, timeout=LINK_TIMEOUT_SECONDS, follow_redirects=True,
                       headers={"User-Agent": "BizlyticsAI/1.0"}) as client:  # fmt: skip
        yield client


# --- Uploaded files --------------------------------------------------------------------------------


def _cell(value: Any) -> Any:
    """Excel cells as the pipeline expects them: text dates, plain numbers, None for blanks."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S") if value.time() != time(0) else value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, time):
        return value.isoformat()
    return value


def read_upload(filename: str, content: bytes, *, sheet: str | None = None) -> list[list[Any]]:
    """The file's first sheet (or ``sheet``) as rows of cells. Raises a user-facing error."""
    if not content:
        raise EmptySheetError("The file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise UnsupportedFileError(f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    name = filename.lower()
    if name.endswith((".csv", ".txt", ".tsv")):
        return _csv_rows(_decode(content))
    if name.endswith((".xlsx", ".xlsm")):
        try:
            from openpyxl import load_workbook
        except ImportError as exc:  # pragma: no cover - listed in requirements.txt
            raise UnsupportedFileError("Excel files need the openpyxl package on the server; upload a CSV.") from exc
        try:
            workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        except Exception as exc:  # noqa: BLE001 - any parse failure is the same answer to the user
            raise UnsupportedFileError("This Excel file could not be read. Save it again as .xlsx or .csv.") from exc
        try:
            worksheet = workbook[sheet] if sheet and sheet in workbook.sheetnames else workbook.worksheets[0]
            return [[_cell(value) for value in row] for row in worksheet.iter_rows(values_only=True)]
        finally:
            workbook.close()
    if name.endswith(".xls"):
        raise UnsupportedFileError("Old .xls files aren't supported. In Excel, save the file as .xlsx or .csv.")
    raise UnsupportedFileError()


def decode_upload(content_base64: str) -> bytes:
    try:
        return base64.b64decode(content_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise UnsupportedFileError("The file could not be read. Please choose it again.") from exc


class UploadedValuesGateway:
    """Serves values the owner just uploaded, in the shape ``fetch_sheet`` reads."""

    def __init__(self, data_source: DataSource, values: list[list[Any]]):
        self.data_source = data_source
        self.values = values

    def get_spreadsheet(self, spreadsheet_id: str) -> SpreadsheetMetadata:
        return _metadata(self.data_source, None)

    def get_sheet_values(self, spreadsheet_id: str, sheet_title: str) -> list[list[Any]]:
        return self.values


def _metadata(data_source: DataSource, url: str | None) -> SpreadsheetMetadata:
    # The locale is the date order the owner chose; keeping it stable means a re-read only
    # counts as a change when the rows themselves changed.
    return SpreadsheetMetadata(
        id=data_source.spreadsheet_id,
        title=data_source.spreadsheet_name,
        url=url,
        sheets=[SheetTab(sheet_id=SINGLE_SHEET_ID, title=data_source.sheet_name, index=0, grid_row_count=0,
                         grid_column_count=0, hidden=False)],  # fmt: skip
        locale=data_source.spreadsheet_locale,
    )


# --- Where the owner can open a data source ----------------------------------------------------------


def source_url(data_source: DataSource) -> str | None:
    """Where the owner can open the source: the sheet for a linked sheet, nothing for an upload."""
    if data_source.provider == DataSourceProvider.SHEET_LINK:
        try:
            return link_of(data_source).view_url
        except InvalidSheetLinkError:
            return data_source.source_url
    return None

