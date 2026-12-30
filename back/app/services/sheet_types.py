"""The shape every data source is read in, whatever it is (a shared sheet link or an uploaded file).

``ingestion_service.fetch_sheet`` only needs a reader with ``get_spreadsheet`` and
``get_sheet_values``; the readers live in ``simple_sources``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class SheetTab:
    sheet_id: int
    title: str
    index: int
    grid_row_count: int
    grid_column_count: int
    hidden: bool


@dataclass(frozen=True)
class SpreadsheetMetadata:
    id: str
    title: str
    url: str | None
    sheets: list[SheetTab]
    # e.g. "en_US", "en_IN": decides how dates such as 1/5/2026 read.
    locale: str | None = None

    def find_sheet(self, sheet_id: int) -> SheetTab | None:
        return next((sheet for sheet in self.sheets if sheet.sheet_id == sheet_id), None)


class SheetsGateway(Protocol):
    def get_spreadsheet(self, spreadsheet_id: str) -> SpreadsheetMetadata: ...

    def get_sheet_values(self, spreadsheet_id: str, sheet_title: str) -> list[list[Any]]: ...
