"""Cleaning and validation: raw sheet rows -> canonical sales rows + quarantine.

Rules (never silently destroy data — every excluded row is kept with its reasons):

* A row is **accepted** when it has a valid date and a valid sales amount (or both
  quantity and unit price when the amount is derived).
* **Exact duplicate rows** (every cell identical to an earlier row) are excluded
  and quarantined with a pointer to the row they repeat.
* Rows with a missing/invalid date or sales amount are **quarantined** with reasons.
* Problems in optional fields (e.g. a quantity of "N/A") do not reject the row: the
  field is left empty and the problem is counted in the quality report.
* Text attributes are trimmed and spelling variants that differ only in case or
  spacing ("bread", "Bread ") are merged under the most common spelling.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from app.services.profiling_service import RawDataset
from app.services.schema_mapping import FieldMapping, missing_required
from app.services.value_parsing import (
    MIN_VALID_DATE,
    DateOrderDecision,
    ParsedDate,
    clean_text,
    detect_date_order,
    parse_date,
    parse_number,
)

TEXT_FIELDS = ("product", "category", "location")
ID_FIELDS = ("transaction_id", "customer_id")
NUMERIC_FIELDS = ("quantity", "unit_price", "discount")
MAX_EXAMPLES = 5
FUTURE_TOLERANCE = timedelta(days=365)


@dataclass
class CanonicalRow:
    row_number: int
    sale_date: date
    sales_amount: float
    sales_amount_derived: bool = False
    transaction_ref: str | None = None
    product: str | None = None
    category: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    customer: str | None = None
    discount: float | None = None
    location: str | None = None


@dataclass
class RejectedRow:
    row_number: int
    values: list[Any]
    reasons: list[dict[str, Any]]
    duplicate_of_row: int | None = None


@dataclass
class Issue:
    code: str
    field: str | None
    severity: str  # error | warning | info
    message: str
    count: int = 0
    examples: list[int] = field(default_factory=list)

    def add(self, row_number: int) -> None:
        self.count += 1
        if len(self.examples) < MAX_EXAMPLES:
            self.examples.append(row_number)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "field": self.field,
            "severity": self.severity,
            "message": self.message,
            "count": self.count,
            "examples": self.examples,
        }


@dataclass
class CleaningResult:
    rows_received: int
    accepted: list[CanonicalRow] = field(default_factory=list)
    rejected: list[RejectedRow] = field(default_factory=list)
    duplicate_rows: int = 0
    invalid_records: int = 0
    missing_values: int = 0
    checked_cells: int = 0
    field_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    date_decision: DateOrderDecision | None = None
    currency: str | None = None
    discount_kind: str | None = None  # "amount" | "percent"
    processed: bool = False

    @property
    def rows_accepted(self) -> int:
        return len(self.accepted)

    @property
    def rows_rejected(self) -> int:
        return len(self.rejected)


class _IssueLog:
    def __init__(self) -> None:
        self._issues: dict[tuple[str, str | None], Issue] = {}

    def record(self, code: str, field_name: str | None, severity: str, message: str, row_number: int) -> None:
        key = (code, field_name)
        if key not in self._issues:
            self._issues[key] = Issue(code, field_name, severity, message)
        self._issues[key].add(row_number)

    def add_summary(self, issue: Issue) -> None:
        self._issues[(issue.code, issue.field)] = issue

    def all(self) -> list[Issue]:
        order = {"error": 0, "warning": 1, "info": 2}
        return sorted(self._issues.values(), key=lambda i: (order[i.severity], -i.count))


def _row_key(values: list[Any]) -> tuple[Any, ...]:
    return tuple(clean_text(value) if isinstance(value, str) else value for value in values)


def _discount_kind(mapping: FieldMapping, values: list[Any]) -> str:
    name = (mapping.column or "").lower()
    if "%" in name or "pct" in name or "percent" in name:
        return "percent"
    parsed = [p for value in values if (p := parse_number(value)) is not None]
    if parsed and sum(p.is_percent for p in parsed) >= len(parsed) / 2:
        return "percent"
    return "amount"


def clean_dataset(
    dataset: RawDataset,
    mappings: dict[str, FieldMapping],
    locale: str | None,
    *,
    today: date | None = None,
) -> CleaningResult:
    today = today or date.today()
    result = CleaningResult(rows_received=len(dataset.rows))
    log = _IssueLog()

    absent = missing_required(mappings)
    for name, mapping in mappings.items():
        result.field_stats[name] = {
            "detected": mapping.detected,
            "column": mapping.column,
            "method": mapping.method,
            "present": 0,
            "missing": 0,
            "invalid": 0,
        }
    if absent:
        labels = " and ".join(mappings[name].label for name in absent)
        log.add_summary(
            Issue(
                "MISSING_REQUIRED_FIELDS",
                None,
                "error",
                f"{labels} could not be detected, so rows can't be turned into sales records. "
                "Map the columns manually to continue.",
                count=len(dataset.rows),
            )
        )
        result.issues = log.all()
        return result

    result.processed = True
    column = {name: m.column_index for name, m in mappings.items() if m.column_index is not None}
    sales_derived = mappings["sales_amount"].method == "derived"

    date_values = [values[column["date"]] for _, values in dataset.rows]
    result.date_decision = detect_date_order(date_values, locale)
    order = result.date_decision.order
    if "discount" in column:
        result.discount_kind = _discount_kind(mappings["discount"], [values[column["discount"]] for _, values in dataset.rows])

    latest_allowed = today + FUTURE_TOLERANCE
    currencies: Counter[str] = Counter()
    first_seen: dict[tuple[Any, ...], int] = {}
    text_variants: dict[str, Counter[str]] = defaultdict(Counter)
    pending: list[CanonicalRow] = []
    date_cache: dict[tuple[str, Any], ParsedDate | None] = {}

    def mark(field_name: str, kind: str) -> None:
        result.field_stats[field_name][kind] += 1

    for row_number, values in dataset.rows:
        key = _row_key(values)
        if key in first_seen:
            result.duplicate_rows += 1
            original = first_seen[key]
            result.rejected.append(
                RejectedRow(
                    row_number,
                    values,
                    [{"code": "DUPLICATE_ROW", "field": None, "message": f"Exact duplicate of row {original}."}],
                    duplicate_of_row=original,
                )
            )
            log.record("DUPLICATE_ROW", None, "warning", "Rows that exactly repeat an earlier row were excluded.", row_number)
            continue
        first_seen[key] = row_number

        reasons: list[dict[str, Any]] = []

        def reject(code: str, field_name: str, message: str) -> None:
            reasons.append({"code": code, "field": field_name, "message": message})

        # Count missing cells across every mapped column of this (unique) row.
        for name, index in column.items():
            result.checked_cells += 1
            if values[index] is None or (isinstance(values[index], str) and not values[index].strip()):
                result.missing_values += 1
                mark(name, "missing")
            else:
                mark(name, "present")

        # --- Date (required)
        raw_date = values[column["date"]]
        sale_date: date | None = None
        if clean_text(raw_date) is None:
            reject("MISSING_DATE", "date", "Date is empty.")
        else:
            date_key = (type(raw_date).__name__, raw_date)
            if date_key not in date_cache:  # dates repeat heavily; parse each distinct value once
                date_cache[date_key] = parse_date(raw_date, order, allow_serial=True)
            parsed_date = date_cache[date_key]
            if parsed_date is None:
                mark("date", "invalid")
                reject("INVALID_DATE", "date", f'"{raw_date}" is not a recognisable date.')
            elif not MIN_VALID_DATE <= parsed_date.value <= latest_allowed:
                mark("date", "invalid")
                reject("INVALID_DATE", "date", f"{parsed_date.value.isoformat()} is outside the plausible date range.")
            else:
                sale_date = parsed_date.value

        # --- Optional numbers
        numbers: dict[str, float | None] = {}
        for name in NUMERIC_FIELDS:
            if name not in column:
                continue
            raw = values[column[name]]
            numbers[name] = None
            if clean_text(raw) is None:
                continue
            parsed = parse_number(raw)
            if parsed is None:
                mark(name, "invalid")
                log.record(f"INVALID_{name.upper()}", name, "warning", f"{mappings[name].label} values that aren't numbers were left empty.", row_number)
                continue
            if parsed.currency:
                currencies[parsed.currency] += 1
            numbers[name] = parsed.value

        # --- Sales amount (required; possibly derived)
        sales_amount: float | None = None
        if sales_derived:
            quantity, price = numbers.get("quantity"), numbers.get("unit_price")
            if quantity is None or price is None:
                reject("MISSING_SALES_AMOUNT", "sales_amount", "Quantity and unit price are both needed to calculate the sales amount.")
            else:
                sales_amount = round(quantity * price, 4)
        else:
            raw_sales = values[column["sales_amount"]]
            if clean_text(raw_sales) is None:
                reject("MISSING_SALES_AMOUNT", "sales_amount", "Sales amount is empty.")
            else:
                parsed_sales = parse_number(raw_sales)
                if parsed_sales is None or parsed_sales.is_percent:
                    mark("sales_amount", "invalid")
                    reject("INVALID_SALES_AMOUNT", "sales_amount", f'"{raw_sales}" is not a valid amount.')
                else:
                    sales_amount = parsed_sales.value
                    if parsed_sales.currency:
                        currencies[parsed_sales.currency] += 1

        if reasons or sale_date is None or sales_amount is None:
            result.invalid_records += 1
            result.rejected.append(RejectedRow(row_number, values, reasons))
            for reason in reasons:
                log.record(reason["code"], reason["field"], "error", _REJECTION_MESSAGES[reason["code"]], row_number)
            continue

        row = CanonicalRow(
            row_number=row_number,
            sale_date=sale_date,
            sales_amount=sales_amount,
            sales_amount_derived=sales_derived,
            quantity=numbers.get("quantity"),
            unit_price=numbers.get("unit_price"),
            discount=numbers.get("discount"),
        )
        for name in ID_FIELDS:
            if name in column:
                setattr(row, "transaction_ref" if name == "transaction_id" else "customer", clean_text(values[column[name]]))
        for name in TEXT_FIELDS:
            if name in column:
                text = clean_text(values[column[name]])
                setattr(row, name, text)
                if text is not None:
                    text_variants[name][text] += 1

        if sales_amount < 0:
            log.record("NEGATIVE_SALES", "sales_amount", "info", "Negative amounts (refunds or returns) were kept.", row_number)
        if (
            not sales_derived
            and "discount" not in column
            and row.quantity is not None
            and row.unit_price is not None
            and abs(row.quantity * row.unit_price - sales_amount) > max(0.01, abs(sales_amount) * 0.01)
        ):
            log.record(
                "AMOUNT_MISMATCH",
                "sales_amount",
                "info",
                "Sales amount differs from quantity × unit price (the sales amount column was used).",
                row_number,
            )
        pending.append(row)

    # Merge spelling variants of text attributes under the most common spelling.
    for name, counter in text_variants.items():
        canonical: dict[str, str] = {}
        groups: dict[str, list[str]] = defaultdict(list)
        for text in counter:
            groups[text.casefold()].append(text)
        merged = 0
        for variants in groups.values():
            # Most common spelling; on a tie prefer one with capitals ("Bread" over "bread"), then the first seen.
            best = max(variants, key=lambda v: (counter[v], v != v.lower(), -variants.index(v)))
            for variant in variants:
                canonical[variant] = best
            merged += len(variants) - 1
        if merged:
            log.add_summary(
                Issue(
                    "VARIANTS_MERGED",
                    name,
                    "info",
                    f"{merged} spelling variant(s) of {mappings[name].label} were merged (case and spacing).",
                    count=merged,
                )
            )
        for row in pending:
            value = getattr(row, name)
            if value is not None:
                setattr(row, name, canonical[value])

    for name in ("transaction_id", "product", "category", "customer_id", "location", "quantity", "unit_price", "discount"):
        stats = result.field_stats[name]
        if stats["detected"] and stats["missing"]:
            log.add_summary(
                Issue(
                    f"MISSING_{name.upper()}",
                    name,
                    "info",
                    f"{stats['missing']} row(s) have no {mappings[name].label}; they still count toward totals.",
                    count=stats["missing"],
                )
            )

    if result.date_decision.source == "default" and result.date_decision.ambiguous_values:
        log.add_summary(
            Issue(
                "AMBIGUOUS_DATES",
                "date",
                "warning",
                "Dates like 03/04 could be day-first or month-first and the sheet doesn't say which; "
                "they were read month-first. Check the spreadsheet locale in Google Sheets if this is wrong.",
                count=result.date_decision.ambiguous_values,
            )
        )
    if mappings["sales_amount"].method == "derived":
        log.add_summary(Issue("SALES_DERIVED", "sales_amount", "info", mappings["sales_amount"].reason, count=len(pending)))

    result.accepted = pending
    result.currency = currencies.most_common(1)[0][0] if currencies else None
    result.issues = log.all()
    return result


_REJECTION_MESSAGES = {
    "MISSING_DATE": "Rows without a date were set aside.",
    "INVALID_DATE": "Rows with an unreadable or implausible date were set aside.",
    "MISSING_SALES_AMOUNT": "Rows without a sales amount were set aside.",
    "INVALID_SALES_AMOUNT": "Rows whose sales amount isn't a number were set aside.",
}
