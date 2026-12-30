"""Shared helpers for the offline experiments.

The experiments run the application's own services on a sales file (CSV or Excel) —
exactly the code the web app runs — without Google, a browser or a server. Every
experiment writes plain CSV tables that go straight into the paper.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services import feature_engineering_service as features
from app.services.cleaning_service import CleaningResult, clean_dataset
from app.services.ingestion_service import analyze_sheet_values
from app.services.profiling_service import RawDataset, profile_dataset
from app.services.quality_service import summarize_quality
from app.services.schema_mapping import FieldMapping, resolve_mapping


def read_table(path: str | Path, sheet: str | int | None = None) -> list[list[Any]]:
    """The file as a grid of cells, first row = headers, values kept as text where the file has text.

    Reading everything as text mirrors what Google Sheets hands the app for a formatted
    sheet; the app's own parser then decides dates, numbers and currencies.
    """
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        frame = pd.read_excel(path, sheet_name=sheet or 0, dtype=str, header=None)
    else:
        frame = pd.read_csv(path, dtype=str, header=None, keep_default_na=False, encoding_errors="replace")
    frame = frame.where(pd.notna(frame), None)
    return [[None if cell in (None, "") else cell for cell in row] for row in frame.itertuples(index=False, name=None)]


@dataclass
class PipelineRun:
    values: list[list[Any]]
    raw: RawDataset
    mappings: dict[str, FieldMapping]
    cleaning: CleaningResult
    quality: dict[str, Any]
    seconds: float

    @property
    def mapped(self) -> dict[str, str | None]:
        return {name: mapping.column for name, mapping in self.mappings.items()}

    def frame(self) -> pd.DataFrame:
        """Accepted canonical rows as a DataFrame (one row per accepted sheet row)."""
        rows = [
            {
                "date": pd.Timestamp(row.sale_date),
                "amount": row.sales_amount,
                "transaction": row.transaction_ref,
                "product": row.product,
                "category": row.category,
                "quantity": row.quantity,
                "customer": row.customer,
                "location": row.location,
            }
            for row in self.cleaning.accepted
        ]
        return pd.DataFrame(rows)


def run_pipeline(
    values: list[list[Any]], *, locale: str | None = None, overrides: dict[str, str | None] | None = None,
    today: date | None = None, max_rows: int = 1_000_000, max_columns: int = 500,
) -> PipelineRun:
    """Ingestion structure -> profile -> schema mapping -> cleaning -> quality, as the app runs them."""
    started = time.perf_counter()
    structure = analyze_sheet_values(values, max_rows=max_rows, max_columns=max_columns)
    raw = RawDataset(
        headers=[column.name for column in structure.columns],
        rows=[(row.row_number, row.values) for row in structure.rows],
    )
    profile = profile_dataset(raw, locale)
    mappings = resolve_mapping([column.evidence() for column in profile.columns], overrides)
    cleaning = clean_dataset(raw, mappings, locale, today=today)
    quality = summarize_quality(cleaning, skipped_empty_rows=structure.skipped_empty_rows)
    return PipelineRun(values, raw, mappings, cleaning, _plain(quality), time.perf_counter() - started)


def _plain(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return asdict(value)
    return value


def daily_revenue(frame: pd.DataFrame, *, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> pd.Series:
    """Revenue per sale date (days without a sale are left out; ``prepare_series`` fills them)."""
    totals = frame.groupby(frame["date"].dt.normalize())["amount"].sum()
    series = features.daily_series((day.date(), float(total)) for day, total in totals.items())
    if start is not None or end is not None:
        full = pd.date_range(start or series.index.min(), end or series.index.max(), freq="D")
        series = series.reindex(full, fill_value=0.0)
    return series


def product_series(frame: pd.DataFrame, top: int) -> dict[str, pd.Series]:
    """Daily revenue of the ``top`` products by revenue, over the whole dataset's date range (unsold = 0)."""
    if frame["product"].isna().all():
        return {}
    start, end = frame["date"].min().normalize(), frame["date"].max().normalize()
    ranked = frame.groupby("product")["amount"].sum().sort_values(ascending=False).index[:top]
    return {
        str(name): daily_revenue(frame[frame["product"] == name], start=start, end=end)
        for name in ranked
    }


def write_table(rows: list[dict[str, Any]] | pd.DataFrame, path: Path) -> pd.DataFrame:
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def write_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def markdown_table(frame: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """A pipe table without the optional ``tabulate`` dependency."""
    def cell(value: Any) -> str:
        if isinstance(value, float | np.floating):
            return "" if np.isnan(value) else format(float(value), floatfmt)
        return "" if value is None else str(value)

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *body])
