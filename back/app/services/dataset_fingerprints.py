"""Which stored analytics still describe the data after it is processed again?

Every analysis reads only some fields of the sales records: market-basket rules
need the transaction and the product of each record, and nothing else. A
*fingerprint* is a hash of exactly the fields one analysis reads, taken over all
accepted records, plus the column-mapping decisions it depends on. When a sheet is
synchronised or re-mapped, an analysis whose fingerprint is unchanged would compute
the same result again — so its stored result is kept, and only the analyses whose
inputs changed are recalculated.

Being wrong in the safe direction matters more than being clever: each field list
below is a superset of what the analysis reads (see the loaders in
``feature_engineering_service``), and anything not recognised is recalculated.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any

from app.services.cleaning_service import CanonicalRow, CleaningResult
from app.services.quality_service import QualitySummary
from app.services.schema_mapping import CANONICAL_FIELDS, FieldMapping

MAPPED_METHODS = ("auto", "manual", "derived")
_MASK = (1 << 128) - 1

# Analysis -> the record fields it reads, and the mapped-or-not decisions it reads.
INPUTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "forecast": (("sale_date", "sales_amount"), ()),
    "anomalies": (("sale_date", "sales_amount", "transaction_ref", "quantity"), ("transaction_id", "quantity")),
    # Also the fingerprint of every product-level forecast.
    "products": (("sale_date", "sales_amount", "product", "category", "quantity"), ("quantity",)),
    "market_basket": (("transaction_ref", "product"), ()),
    "customer_segmentation": (("customer", "sale_date", "sales_amount", "transaction_ref"), ("transaction_id",)),
}
# AI insights are written from every analysis plus the descriptive and quality figures.
INSIGHTS = "insights"
ALL_RECORD_FIELDS = (
    "sale_date", "sales_amount", "sales_amount_derived", "transaction_ref", "product", "category", "quantity",
    "unit_price", "customer", "discount", "location",
)  # fmt: skip


def _digest(parts: Iterable[Any]) -> int:
    return int.from_bytes(hashlib.blake2b(repr(tuple(parts)).encode("utf-8"), digest_size=16).digest(), "big")


def records_hash(rows: list[CanonicalRow], fields: tuple[str, ...]) -> str:
    """An order-independent hash of ``fields`` over all rows (their sheet position does not matter)."""
    total = 0
    for row in rows:
        total = (total + _digest(getattr(row, name) for name in fields)) & _MASK
    return f"{len(rows)}:{total:032x}"


def compute(cleaning: CleaningResult, mappings: Mapping[str, FieldMapping], quality: QualitySummary) -> dict[str, str]:
    mapped = {name: name in mappings and mappings[name].method in MAPPED_METHODS for name in CANONICAL_FIELDS}
    fingerprints = {
        analysis: f"{records_hash(cleaning.accepted, fields)}:{''.join('1' if mapped[flag] else '0' for flag in flags)}"
        for analysis, (fields, flags) in INPUTS.items()
    }
    context = _digest(
        [
            sorted((name, mapping.column, mapping.method, mapping.reason) for name, mapping in mappings.items()),
            (quality.rows_received, quality.rows_accepted, quality.rows_rejected, quality.duplicate_rows,
             quality.invalid_records, quality.missing_values, quality.health_score),
            cleaning.currency,
            cleaning.discount_kind,
        ]
    )  # fmt: skip
    fingerprints[INSIGHTS] = f"{records_hash(cleaning.accepted, ALL_RECORD_FIELDS)}:{context:032x}"
    return fingerprints


def unchanged(previous: Mapping[str, str] | None, current: Mapping[str, str]) -> set[str]:
    """The analyses whose inputs are identical in both versions of the dataset."""
    if not previous:
        return set()
    return {name for name, value in current.items() if previous.get(name) == value}
