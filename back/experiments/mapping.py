"""Schema-mapping robustness and pipeline scalability.

Mapping: the dataset's real headers are perturbed the way real sheets differ (other synonyms,
case and spacing, typos, currency suffixes, column order, meaningless names) and the production
mapper must still find every field. Reference = the mapping you confirm for the original file
(``--truth field=Column,...``) or, if not given, the mapper's own mapping of the original headers.
A naive baseline (exact header match against the same synonym lists) shows what the scoring adds.

Scalability: the processing pipeline is timed on the dataset replicated to larger row counts.
"""

from __future__ import annotations

import logging
import random
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.ingestion_service import analyze_sheet_values
from app.services.profiling_service import RawDataset, profile_dataset
from app.services.schema_mapping import FIELD_RULES, resolve_mapping

from .common import markdown_table, run_pipeline, write_table

logger = logging.getLogger("experiments.mapping")


def _map(values: list[list[Any]], locale: str | None) -> dict[str, str | None]:
    structure = analyze_sheet_values(values, max_rows=1_000_000, max_columns=500)
    raw = RawDataset([c.name for c in structure.columns], [(r.row_number, r.values) for r in structure.rows])
    profile = profile_dataset(raw, locale)
    return {name: m.column for name, m in resolve_mapping([c.evidence() for c in profile.columns]).items()}


def _exact_baseline(headers: list[str]) -> dict[str, str | None]:
    normal = {h: str(h).strip().lower().replace(" ", "_").replace("-", "_") for h in headers}
    mapping: dict[str, str | None] = {}
    for field, rule in FIELD_RULES.items():
        mapping[field] = next((h for h in headers if normal[h] in rule.synonyms and h not in mapping.values()), None)
    return mapping


def _typo(name: str, rng: random.Random) -> str:
    letters = [i for i, ch in enumerate(name) if ch.isalpha()]
    if len(letters) < 4:
        return name
    i = rng.choice(letters[1:-2])
    chars = list(name)
    chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


def _synonym(field: str, current: str, rng: random.Random) -> str:
    options = [s for s in FIELD_RULES[field].synonyms if s != current.strip().lower().replace(" ", "_")]
    return rng.choice(options).replace("_", " ").title() if options else current


def perturb(headers: list[str], truth: dict[str, str], kind: str, rng: random.Random) -> list[str]:
    field_of = {column: field for field, column in truth.items()}
    out = []
    for position, header in enumerate(headers):
        field = field_of.get(header)
        if kind == "case_and_spacing":
            out.append(f"  {header.upper().replace('_', ' ')} ")
        elif kind == "typo" and field:
            out.append(_typo(header, rng))
        elif kind == "other_synonym" and field:
            out.append(_synonym(field, header, rng))
        elif kind == "currency_suffix" and field in ("sales_amount", "unit_price", "discount"):
            out.append(f"{header} (₹)")
        elif kind == "meaningless_names":
            out.append(f"Column {position + 1}")
        else:
            out.append(header)
    return out


KINDS = ("original", "case_and_spacing", "typo", "other_synonym", "currency_suffix", "column_order", "meaningless_names")


def mapping_robustness(values: list[list[Any]], out: Path, *, locale: str | None = None,
                       truth: dict[str, str] | None = None, seeds: int = 10) -> pd.DataFrame:
    headers = [str(h) for h in values[0]]
    reference = truth or {f: c for f, c in _map(values, locale).items() if c}
    rows = []
    for kind in KINDS:
        for seed in range(seeds if kind in ("typo", "other_synonym", "column_order") else 1):
            rng = random.Random(seed)
            order = list(range(len(headers)))
            if kind == "column_order":
                rng.shuffle(order)
            renamed = perturb(headers, reference, kind, rng) if kind not in ("original", "column_order") else list(headers)
            grid = [[row[i] if i < len(row) else None for i in order] for row in [renamed, *values[1:]]]
            expected = {field: renamed[headers.index(column)].strip() for field, column in reference.items()}
            for mapper, result in (("bizlytics", _map(grid, locale)), ("exact-match baseline", _exact_baseline(grid[0]))):
                found = {f: (c or "").strip() for f, c in result.items()}
                correct = sum(found.get(field) == column for field, column in expected.items())
                rows.append({"perturbation": kind, "seed": seed, "mapper": mapper, "fields": len(expected),
                             "correct": correct, "accuracy": correct / max(len(expected), 1)})
    raw = write_table(rows, out / "mapping_runs.csv")
    summary = raw.groupby(["perturbation", "mapper"], sort=False)["accuracy"].mean().unstack("mapper").reset_index()
    write_table(summary, out / "mapping_summary.csv")
    (out / "mapping_summary.md").write_text(
        f"## Schema mapping robustness\n\nReference mapping: {reference}\n\n" + markdown_table(summary), encoding="utf-8")
    return summary


def scalability(values: list[list[Any]], out: Path, *, locale: str | None = None,
                sizes: tuple[int, ...] = (1_000, 10_000, 50_000)) -> pd.DataFrame:
    header, body = values[0], values[1:]
    rows = []
    for size in sizes:
        # An unmapped "Notes" column keeps replicated rows from being exact duplicates.
        grid = [[*header, "Notes"]] + [[*body[i % len(body)], f"copy {i // len(body)}"] for i in range(size)]
        tracemalloc.start()
        started = time.perf_counter()
        run = run_pipeline(grid, locale=locale)
        seconds = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({"rows": size, "seconds": round(seconds, 2), "peak_memory_mb": round(peak / 2**20, 1),
                     "accepted": run.cleaning.rows_accepted, "rows_per_second": round(size / seconds)})
        logger.info("scalability: %d rows in %.1fs", size, seconds)
    summary = write_table(rows, out / "scalability.csv")
    (out / "scalability.md").write_text("## Pipeline scalability\n\n" + markdown_table(summary, ".2f"), encoding="utf-8")
    return summary
