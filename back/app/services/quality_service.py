"""Data-quality scoring.

Health score (0-100), shown with its components so it is never a black box:

    validity     = accepted rows / unique rows        (rows usable as sales records)
    completeness = 1 - missing cells / checked cells  (over the mapped columns)
    uniqueness   = 1 - duplicate rows / rows received
    health       = 100 x (0.6 x validity + 0.25 x completeness + 0.15 x uniqueness)

Validity carries most weight because rejected rows are missing from analytics,
while an empty optional cell (say, a missing category) only limits detail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.services.cleaning_service import CleaningResult

WEIGHTS = {"validity": 0.6, "completeness": 0.25, "uniqueness": 0.15}
HEALTHY_AT = 90
FAIR_AT = 70


@dataclass(frozen=True)
class QualitySummary:
    rows_received: int
    rows_processed: int
    rows_accepted: int
    rows_rejected: int
    duplicate_rows: int
    invalid_records: int
    missing_values: int
    missing_value_pct: float
    health_score: int
    components: dict[str, float]
    issues: list[dict[str, Any]]
    field_stats: dict[str, Any]


def health_label(score: int) -> str:
    if score >= HEALTHY_AT:
        return "Healthy"
    if score >= FAIR_AT:
        return "Fair"
    return "Poor"


def summarize_quality(result: CleaningResult, *, skipped_empty_rows: int = 0) -> QualitySummary:
    received = result.rows_received
    unique_rows = received - result.duplicate_rows
    validity = result.rows_accepted / unique_rows if unique_rows else 0.0
    completeness = 1 - (result.missing_values / result.checked_cells) if result.checked_cells else 0.0
    uniqueness = 1 - (result.duplicate_rows / received) if received else 0.0
    if not result.processed:
        validity = 0.0
    components = {
        "validity": round(validity, 4),
        "completeness": round(completeness, 4),
        "uniqueness": round(uniqueness, 4),
    }
    score = round(100 * sum(WEIGHTS[name] * value for name, value in components.items()))

    issues = [issue.to_dict() for issue in result.issues]
    if skipped_empty_rows:
        issues.append(
            {
                "code": "EMPTY_ROWS_SKIPPED",
                "field": None,
                "severity": "info",
                "message": f"{skipped_empty_rows} completely empty row(s) in the sheet were skipped during import.",
                "count": skipped_empty_rows,
                "examples": [],
            }
        )
    return QualitySummary(
        rows_received=received,
        rows_processed=received if result.processed else 0,
        rows_accepted=result.rows_accepted,
        rows_rejected=result.rows_rejected,
        duplicate_rows=result.duplicate_rows,
        invalid_records=result.invalid_records,
        missing_values=result.missing_values,
        missing_value_pct=round(result.missing_values / result.checked_cells * 100, 2) if result.checked_cells else 0.0,
        health_score=max(0, min(100, score)),
        components=components,
        issues=issues,
        field_stats=result.field_stats,
    )
