"""Data profiling: what is in each column of an imported sheet.

Works on the raw snapshot stored in Phase 1 (headers + rows exactly as Google
returned them), so profiles can be rebuilt at any time without calling Google.
Value classification is cached per distinct value, which keeps 50k-row sheets fast
(dates, products and categories repeat heavily).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app.services.ingestion_service import classify_value, infer_column_type
from app.services.schema_mapping import FIELD_RULES, ColumnEvidence, score_column
from app.services.value_parsing import (
    clean_text,
    detect_date_order,
    normalize_column_name,
    parse_date,
    parse_number,
)

TOP_VALUES = 5
SAMPLE_VALUES = 3
ROLE_CANDIDATE_MIN_SCORE = 0.3
IDENTIFIER_TOKENS = {"id", "no", "code", "number", "ref", "key", "sku"}


@dataclass
class RawDataset:
    headers: list[str]
    # (sheet row number, values padded to len(headers))
    rows: list[tuple[int, list[Any]]]


@dataclass
class ColumnProfile:
    index: int
    name: str
    normalized_name: str
    inferred_type: str
    non_empty: int
    missing: int
    missing_pct: float
    unique: int
    unique_ratio: float
    numeric_ratio: float
    date_ratio: float
    text_ratio: float
    serial_date_ratio: float
    sample_values: list[Any]
    top_values: list[dict[str, Any]] = field(default_factory=list)
    numeric_stats: dict[str, float] | None = None
    date_range: dict[str, str] | None = None
    is_identifier: bool = False
    is_categorical: bool = False
    role_candidates: list[dict[str, Any]] = field(default_factory=list)

    def evidence(self) -> ColumnEvidence:
        return ColumnEvidence(
            index=self.index,
            name=self.name,
            normalized_name=self.normalized_name,
            non_empty=self.non_empty,
            numeric_ratio=self.numeric_ratio,
            date_ratio=self.date_ratio,
            text_ratio=self.text_ratio,
            unique_ratio=self.unique_ratio,
            serial_date_ratio=self.serial_date_ratio,
        )

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items()}


@dataclass
class DatasetProfileResult:
    row_count: int
    column_count: int
    duplicate_row_count: int
    missing_cell_count: int
    columns: list[ColumnProfile]

    @property
    def missing_cell_pct(self) -> float:
        cells = self.row_count * self.column_count
        return round(self.missing_cell_count / cells * 100, 2) if cells else 0.0

    def columns_with_role(self, field_name: str) -> list[str]:
        return [
            column.name
            for column in self.columns
            if any(candidate["field"] == field_name for candidate in column.role_candidates)
        ]


def _is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _classify(value: Any) -> str:
    """numeric | date | text for one non-empty cell."""
    if isinstance(value, bool):
        return "text"
    if parse_number(value) is not None:
        return "numeric"
    if isinstance(value, str) and parse_date(value) is not None:
        return "date"
    return "text"


def _is_serial_date(value: Any) -> bool:
    """A plausible Sheets serial date (1980-2100) or a yyyymmdd number."""
    parsed = parse_number(value)
    return parsed is not None and parse_date(parsed.value, allow_serial=True) is not None


def profile_column(index: int, name: str, values: list[Any], locale: str | None) -> ColumnProfile:
    present = [value for value in values if not _is_empty(value)]
    non_empty = len(present)
    total = len(values)

    # (kind, Phase 1 preview type, plausible serial date) per distinct value.
    cache: dict[tuple[str, Any], tuple[str, str, bool]] = {}
    kinds: Counter[str] = Counter()
    phase1_kinds: Counter[str] = Counter()
    numbers: list[float] = []
    serial_hits = 0
    for value in present:
        key = (type(value).__name__, value)
        if key not in cache:
            kind = _classify(value)
            cache[key] = (kind, classify_value(value), kind == "numeric" and _is_serial_date(value))
        kind, phase1_kind, is_serial = cache[key]
        kinds[kind] += 1
        phase1_kinds[phase1_kind] += 1
        if kind == "numeric":
            parsed = parse_number(value)
            if parsed is not None:
                numbers.append(parsed.value)
            serial_hits += is_serial

    def ratio(kind: str) -> float:
        return round(kinds[kind] / non_empty, 4) if non_empty else 0.0

    distinct = Counter(clean_text(value) for value in present)

    profile = ColumnProfile(
        index=index,
        name=name,
        normalized_name=normalize_column_name(name),
        inferred_type=infer_column_type(dict(phase1_kinds)),
        non_empty=non_empty,
        missing=total - non_empty,
        missing_pct=round((total - non_empty) / total * 100, 2) if total else 0.0,
        unique=len(distinct),
        unique_ratio=round(len(distinct) / non_empty, 4) if non_empty else 0.0,
        numeric_ratio=ratio("numeric"),
        date_ratio=ratio("date"),
        text_ratio=ratio("text"),
        serial_date_ratio=round(serial_hits / len(numbers), 4) if numbers else 0.0,
        sample_values=list(dict.fromkeys(present))[:SAMPLE_VALUES],
    )

    if numbers and profile.numeric_ratio >= 0.8:
        profile.numeric_stats = {
            "min": min(numbers),
            "max": max(numbers),
            "mean": round(sum(numbers) / len(numbers), 4),
            "sum": round(sum(numbers), 4),
        }
    if profile.date_ratio >= 0.8:
        order = detect_date_order(present, locale).order
        dates = [parsed.value for value in present if (parsed := parse_date(value, order)) is not None]
        if dates:
            profile.date_range = {"min": min(dates).isoformat(), "max": max(dates).isoformat()}

    id_named = bool(set(profile.normalized_name.split("_")) & IDENTIFIER_TOKENS)
    unique_codes = profile.unique_ratio >= 0.9 and profile.numeric_stats is None
    profile.is_identifier = non_empty >= 5 and profile.date_ratio < 0.5 and (id_named or unique_codes)
    profile.is_categorical = (
        profile.text_ratio >= 0.8 and 0 < profile.unique <= 50 and profile.unique_ratio <= 0.5
    )
    if profile.is_categorical or profile.text_ratio >= 0.5:
        profile.top_values = [
            {"value": value, "count": count} for value, count in distinct.most_common(TOP_VALUES) if value is not None
        ]

    evidence = profile.evidence()
    candidates = []
    for field_name, rule in FIELD_RULES.items():
        score, reason = score_column(evidence, rule)
        if score >= ROLE_CANDIDATE_MIN_SCORE:
            candidates.append({"field": field_name, "score": score, "reason": reason})
    profile.role_candidates = sorted(candidates, key=lambda c: -c["score"])
    return profile


def count_duplicate_rows(rows: list[tuple[int, list[Any]]]) -> int:
    seen: set[tuple[Any, ...]] = set()
    duplicates = 0
    for _, values in rows:
        key = tuple(clean_text(value) if isinstance(value, str) else value for value in values)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates


def profile_dataset(dataset: RawDataset, locale: str | None) -> DatasetProfileResult:
    columns = [
        profile_column(index, name, [values[index] for _, values in dataset.rows], locale)
        for index, name in enumerate(dataset.headers)
    ]
    return DatasetProfileResult(
        row_count=len(dataset.rows),
        column_count=len(dataset.headers),
        duplicate_row_count=count_duplicate_rows(dataset.rows),
        missing_cell_count=sum(column.missing for column in columns),
        columns=columns,
    )
