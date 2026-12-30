"""Configurable schema mapping: sheet columns -> canonical sales fields.

"The system adapts to the data": no business has to use particular column names.
Each canonical field has a rule (synonyms, weaker synonyms, penalty words, the kind
of values it expects). A column's score for a field combines

* a **name score** on the normalised header — exact synonym (1.0), synonym phrase
  inside a longer header such as "net_sales_amount" (0.85), weak synonym (0.75 /
  0.6), typo-tolerant fuzzy match (0.7) — minus penalties ("Discount Amount" is
  not the sales amount), and
* a **value check** — e.g. a sales column must contain numbers; a date column must
  contain dates. A column named "Sales" full of text scores 0.

Columns are then assigned greedily from the highest score down, so each field gets
at most one column and each column feeds at most one field. User overrides
(``DataSource.mapping_overrides``) are applied first and always win.

To teach the system new header names, edit ``FIELD_RULES`` below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal

ValueKind = Literal["date", "numeric", "text", "identifier"]

CANONICAL_FIELDS: tuple[str, ...] = (
    "transaction_id",
    "date",
    "product",
    "category",
    "quantity",
    "unit_price",
    "sales_amount",
    "customer_id",
    "discount",
    "location",
)

REQUIRED_FIELDS: tuple[str, ...] = ("date", "sales_amount")

MATCH_THRESHOLD = 0.5
FUZZY_THRESHOLD = 0.88


@dataclass(frozen=True)
class FieldRule:
    field: str
    label: str
    kind: ValueKind
    synonyms: tuple[str, ...]
    weak_synonyms: tuple[str, ...] = ()
    # Words that make a header unlikely to be this field (subtracted from the score).
    penalty_tokens: tuple[str, ...] = ()
    # Lower wins ties between fields with the same score.
    priority: int = 50


FIELD_RULES: dict[str, FieldRule] = {
    rule.field: rule
    for rule in (
        FieldRule(
            "date", "Date", "date",
            synonyms=("date", "sale_date", "sales_date", "transaction_date", "txn_date", "order_date", "invoice_date",
                      "bill_date", "purchase_date", "datetime", "date_time", "timestamp", "sold_on", "sold_date",
                      "created_at", "order_datetime"),
            weak_synonyms=("day", "dt", "posting_date", "period"),
            penalty_tokens=("due", "delivery", "ship", "shipping", "expiry", "birth", "dob", "updated", "return"),
            priority=1,
        ),
        FieldRule(
            "sales_amount", "Sales Amount", "numeric",
            synonyms=("sales", "revenue", "amount", "total", "net_sales", "sales_amount", "total_amount",
                      "invoice_amount", "gross_sales", "sale_amount", "total_sales", "total_price", "line_total",
                      "net_amount", "bill_amount", "sales_value", "sale_value", "turnover", "total_revenue",
                      "order_total", "order_value", "grand_total", "net_revenue", "gross_amount"),
            weak_synonyms=("value", "subtotal", "sub_total", "net", "gross", "price_total"),
            penalty_tokens=("discount", "disc", "tax", "gst", "vat", "cost", "unit", "per", "id", "no", "count",
                            "qty", "quantity", "units", "date", "rate", "percent", "pct"),
            priority=2,
        ),
        FieldRule(
            "transaction_id", "Transaction ID", "identifier",
            synonyms=("transaction_id", "txn_id", "transaction_no", "transaction_number", "order_id", "order_no",
                      "order_number", "invoice_id", "invoice_no", "invoice_number", "receipt_id", "receipt_no",
                      "receipt_number", "bill_no", "bill_number", "bill_id", "sale_id", "sales_id", "ticket_no",
                      "voucher_no"),
            weak_synonyms=("transaction", "txn", "order", "invoice", "receipt", "bill", "ticket"),
            penalty_tokens=("amount", "total", "value", "date", "price", "qty", "quantity", "customer", "product",
                            "item"),
            priority=3,
        ),
        FieldRule(
            "product", "Product", "text",
            synonyms=("product", "product_name", "item", "item_name", "article", "article_name",
                      "product_description", "item_description", "product_title", "description", "goods"),
            weak_synonyms=("sku", "product_id", "product_code", "item_code", "item_id", "article_no", "model",
                           "service", "menu_item"),
            penalty_tokens=("category", "type", "group", "price", "qty", "quantity", "amount", "total", "count",
                            "class", "family"),
            priority=4,
        ),
        FieldRule(
            "quantity", "Quantity", "numeric",
            synonyms=("qty", "quantity", "units", "units_sold", "quantity_sold", "qty_sold", "no_of_units",
                      "number_of_units", "unit_count", "pieces", "pcs", "num_items", "no_of_items",
                      "items_sold", "volume"),
            weak_synonyms=("count", "items", "nos", "pack"),
            penalty_tokens=("price", "amount", "total_amount", "value", "rate", "cost", "id"),
            priority=5,
        ),
        FieldRule(
            "unit_price", "Unit Price", "numeric",
            synonyms=("unit_price", "price", "price_per_unit", "rate", "selling_price", "sale_price", "mrp",
                      "list_price", "item_price", "unit_rate", "price_each", "unit_selling_price"),
            weak_synonyms=("unit_cost", "each"),
            penalty_tokens=("total", "amount", "discount", "qty", "quantity"),
            priority=6,
        ),
        FieldRule(
            "category", "Category", "text",
            synonyms=("category", "product_category", "item_category", "category_name", "department",
                      "product_type", "item_type", "product_group", "item_group", "product_line"),
            weak_synonyms=("type", "group", "class", "family", "sub_category", "subcategory", "section"),
            priority=7,
        ),
        FieldRule(
            "customer_id", "Customer ID", "identifier",
            synonyms=("customer_id", "cust_id", "client_id", "customer_no", "customer_number", "customer_code",
                      "member_id", "loyalty_id", "account_id", "buyer_id", "customer_ref"),
            weak_synonyms=("customer", "customer_name", "client", "client_name", "buyer", "member", "patron"),
            penalty_tokens=("type", "segment", "category", "group", "count", "since", "age"),
            priority=8,
        ),
        FieldRule(
            "discount", "Discount", "numeric",
            synonyms=("discount", "discount_amount", "discount_amt", "discount_value", "discount_pct",
                      "discount_percent", "discount_percentage", "disc", "disc_amt", "markdown", "promo_discount"),
            weak_synonyms=("promo", "promotion", "coupon", "rebate", "offer", "savings"),
            priority=9,
        ),
        FieldRule(
            "location", "Location", "text",
            synonyms=("location", "store", "store_name", "store_location", "branch", "branch_name", "outlet",
                      "outlet_name", "shop", "shop_name", "city", "region", "area", "zone", "state", "country",
                      "territory", "site"),
            weak_synonyms=("market", "district", "town", "province", "address"),
            penalty_tokens=("id", "code", "no"),
            priority=10,
        ),
    )
}  # fmt: skip


def _compact(name: str) -> str:
    return name.replace("_", "")


def name_score(normalized_name: str, rule: FieldRule) -> tuple[float, str | None]:
    """Score how well a normalised header names ``rule.field``; returns (score, matched synonym)."""
    if not normalized_name:
        return 0.0, None
    padded = f"_{normalized_name}_"
    compact = _compact(normalized_name)
    tokens = set(normalized_name.split("_"))

    best, matched = 0.0, None
    for synonyms, exact, contained in ((rule.synonyms, 1.0, 0.85), (rule.weak_synonyms, 0.75, 0.6)):
        for synonym in synonyms:
            if normalized_name == synonym or compact == _compact(synonym):
                candidate = exact
            elif f"_{synonym}_" in padded:
                candidate = contained
            else:
                continue
            if candidate > best:
                best, matched = candidate, synonym
    if best == 0.0:
        # Typos and run-together words: "quantitiy", "salesamount".
        for synonym in rule.synonyms:
            ratio = SequenceMatcher(None, compact, _compact(synonym)).ratio()
            if ratio >= FUZZY_THRESHOLD and len(compact) >= 4:
                best, matched = 0.7, synonym
                break
    if best and matched:
        # Penalise words the matched synonym doesn't itself contain.
        matched_tokens = set(matched.split("_"))
        if any(token in tokens and token not in matched_tokens for token in rule.penalty_tokens):
            best -= 0.5
    return max(best, 0.0), matched


@dataclass
class ColumnEvidence:
    """What the values of one column look like (filled in by profiling)."""

    index: int
    name: str
    normalized_name: str
    non_empty: int
    numeric_ratio: float
    date_ratio: float
    text_ratio: float
    unique_ratio: float
    # Share of numeric values that are plausible Sheets serial dates or yyyymmdd numbers.
    serial_date_ratio: float = 0.0


def value_fit(evidence: ColumnEvidence, kind: ValueKind) -> float:
    """0..1: how well a column's values fit a field kind."""
    if evidence.non_empty == 0:
        return 0.0
    if kind == "date":
        if evidence.date_ratio >= 0.8:
            return 1.0
        # A date-named numeric column may hold Sheets serial dates / yyyymmdd —
        # but not day-of-month numbers like 1..31.
        if evidence.numeric_ratio >= 0.8 and evidence.serial_date_ratio >= 0.8:
            return 0.8
        return 0.3 if evidence.date_ratio >= 0.5 else 0.0
    if kind == "numeric":
        if evidence.numeric_ratio >= 0.8:
            return 1.0
        return 0.6 if evidence.numeric_ratio >= 0.5 else 0.0
    if kind == "text":
        # Product/category/location: anything but a column of dates or decimals.
        if evidence.date_ratio >= 0.8:
            return 0.0
        return 1.0
    # identifier: codes or names; never dates
    return 0.0 if evidence.date_ratio >= 0.8 else 1.0


def score_column(evidence: ColumnEvidence, rule: FieldRule) -> tuple[float, str]:
    """Combined score and a human-readable explanation."""
    score, matched = name_score(evidence.normalized_name, rule)
    fit = value_fit(evidence, rule.kind)
    if score > 0:
        total = round(score * fit, 3)
        if fit == 0:
            return 0.0, f"Header looks like {rule.label} but the values don't fit."
        return total, f'Header matches "{matched}"'
    # Content-only detection is limited to dates: a column of real dates is
    # unambiguous, whereas guessing money or IDs from values alone is not.
    if rule.kind == "date" and evidence.date_ratio >= 0.9:
        return 0.6, "Values are dates"
    return 0.0, "No match"


@dataclass
class FieldMapping:
    field: str
    label: str
    column_index: int | None = None
    column: str | None = None
    # auto | manual | derived | none
    method: str = "none"
    confidence: float = 0.0
    reason: str = ""
    candidates: list[dict[str, Any]] = field(default_factory=list)

    @property
    def detected(self) -> bool:
        return self.method in ("auto", "manual", "derived")

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "label": self.label,
            "column_index": self.column_index,
            "column": self.column,
            "method": self.method,
            "confidence": self.confidence,
            "reason": self.reason,
            "candidates": self.candidates,
        }


class MappingError(ValueError):
    """Invalid user override (unknown field/column, or one column used twice)."""


def validate_overrides(headers: list[str], overrides: dict[str, str | None]) -> None:
    for field_name, column_name in overrides.items():
        if field_name not in FIELD_RULES:
            raise MappingError(f"Unknown field '{field_name}'.")
        if column_name is not None and column_name not in headers:
            raise MappingError(f"Column '{column_name}' does not exist in this dataset.")
    chosen = [name for name in overrides.values() if name is not None]
    if len(chosen) != len(set(chosen)):
        raise MappingError("Each column can be mapped to only one field.")


def resolve_mapping(
    columns: list[ColumnEvidence], overrides: dict[str, str | None] | None = None
) -> dict[str, FieldMapping]:
    """Map columns to canonical fields. ``overrides``: field -> column name, or None to leave unmapped."""
    overrides = overrides or {}
    validate_overrides([column.name for column in columns], overrides)
    by_name = {column.name: column for column in columns}

    scored: dict[str, list[tuple[float, ColumnEvidence, str]]] = {}
    for field_name, rule in FIELD_RULES.items():
        results = [(*score_column(column, rule), column) for column in columns]
        scored[field_name] = sorted(
            ((score, column, why) for score, why, column in results if score > 0),
            key=lambda item: (-item[0], item[1].index),
        )

    mappings = {
        name: FieldMapping(
            field=name,
            label=rule.label,
            candidates=[
                {"column": column.name, "score": score, "reason": why}
                for score, column, why in scored[name][:3]
            ],
        )
        for name, rule in FIELD_RULES.items()
    }
    used_columns: set[int] = set()

    for field_name, column_name in overrides.items():
        mapping = mappings[field_name]
        if column_name is None:
            mapping.method, mapping.reason = "none", "Turned off manually."
            continue
        column = by_name[column_name]
        mapping.column_index, mapping.column = column.index, column.name
        mapping.method, mapping.confidence, mapping.reason = "manual", 1.0, "Chosen manually."
        used_columns.add(column.index)

    # Greedy assignment of the remaining fields, best score first.
    pairs = [
        (score, FIELD_RULES[field_name].priority, column.index, field_name, column, why)
        for field_name, ranked in scored.items()
        if field_name not in overrides
        for score, column, why in ranked
        if score >= MATCH_THRESHOLD
    ]
    for score, _priority, _index, field_name, column, why in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
        mapping = mappings[field_name]
        if mapping.detected or column.index in used_columns:
            continue
        mapping.column_index, mapping.column = column.index, column.name
        mapping.method, mapping.confidence, mapping.reason = "auto", score, why
        used_columns.add(column.index)

    for mapping in mappings.values():
        if not mapping.detected and mapping.method == "none" and not mapping.reason:
            mapping.reason = f"No column looks like {mapping.label}."

    # No sales column, but quantity and unit price exist: sales = quantity x unit price.
    sales = mappings["sales_amount"]
    if (
        not sales.detected
        and "sales_amount" not in overrides
        and mappings["quantity"].detected
        and mappings["unit_price"].detected
    ):
        sales.method, sales.confidence = "derived", 1.0
        sales.reason = "Calculated as Quantity × Unit Price (no sales amount column found)."
    return mappings


def missing_required(mappings: dict[str, FieldMapping]) -> list[str]:
    return [name for name in REQUIRED_FIELDS if not mappings[name].detected]
