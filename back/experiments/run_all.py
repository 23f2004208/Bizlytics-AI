"""Run every experiment on one sales file and write the paper's tables.

    cd back
    python -m experiments.run_all --data path/to/sales.csv --out results/my_shop --locale en_IN

Add ``--quick`` for a fast smoke run, ``--only forecasting,anomalies`` to pick experiments,
and set ``AI_PROVIDER`` / ``AI_MODEL`` (+ ``AI_API_KEY`` / ``AI_BASE_URL``) to also word the
insights with a language model for the human-labelled hallucination study.
"""

from __future__ import annotations

import argparse
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import anomalies, forecasting, grounding, mapping, patterns, xai
from .common import markdown_table, read_table, run_pipeline, write_json

REPORTS = {
    "forecasting": ("forecast_summary.md",), "anomalies": ("anomaly_summary.md",), "basket": ("basket_summary.md",),
    "segmentation": ("segmentation_summary.md",), "grounding": ("grounding_summary.md",),
    "mapping": ("mapping_summary.md",), "scalability": ("scalability.md",), "xai": ("xai_summary.md",),
}
CASE_STUDY_ENDPOINTS = (
    "/api/data/quality", "/api/dashboard/summary", "/api/dashboard/products", "/api/dashboard/categories",
    "/api/ml/capabilities", "/api/ml/forecast", "/api/ml/anomalies", "/api/ml/products", "/api/ml/market-basket",
    "/api/ml/customer-segmentation",
)
EXPERIMENTS = ("dataset", "forecasting", "anomalies", "basket", "segmentation", "xai", "grounding", "mapping", "scalability")


def describe(run, out: Path) -> pd.DataFrame:
    frame = run.frame()
    days = frame["date"].dt.normalize()
    rows = [
        ("rows received", run.cleaning.rows_received),
        ("rows accepted", run.cleaning.rows_accepted),
        ("rows set aside", run.cleaning.rows_rejected),
        ("duplicates", run.cleaning.duplicate_rows),
        ("first date", days.min().date()),
        ("last date", days.max().date()),
        ("calendar days", (days.max() - days.min()).days + 1),
        ("days with sales", days.nunique()),
        ("total revenue", round(float(frame["amount"].sum()), 2)),
        ("transactions", frame["transaction"].nunique() if frame["transaction"].notna().any() else "not in data"),
        ("products", frame["product"].nunique() if frame["product"].notna().any() else "not in data"),
        ("categories", frame["category"].nunique() if frame["category"].notna().any() else "not in data"),
        ("customers", frame["customer"].nunique() if frame["customer"].notna().any() else "not in data"),
        ("currency detected", run.cleaning.currency),
        ("data-quality health score", run.quality.get("health_score")),
        ("mapping", ", ".join(f"{k}={v}" for k, v in run.mapped.items() if v)),
        ("pipeline seconds", round(run.seconds, 2)),
    ]
    table = pd.DataFrame(rows, columns=["property", "value"])
    table.to_csv(out / "dataset_description.csv", index=False)
    (out / "dataset_description.md").write_text("## Dataset\n\n" + markdown_table(table), encoding="utf-8")
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="CSV or Excel file of sales rows (first row = headers)")
    parser.add_argument("--sheet", default=None, help="Excel sheet name (default: first)")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--locale", default=None, help="Spreadsheet locale for dates, e.g. en_IN (day-first) or en_US")
    parser.add_argument("--only", default=",".join(EXPERIMENTS))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--origins", type=int, default=4, help="rolling forecast origins (non-overlapping windows)")
    parser.add_argument("--top-products", type=int, default=10)
    parser.add_argument("--truth", default=None, help="confirmed mapping, e.g. date=Bill Date,sales_amount=Net Amt")
    parser.add_argument("--quick", action="store_true", help="few seeds, 2 origins, 3 products (smoke test)")
    parser.add_argument("--score-annotations", type=Path, default=None, help="score a labelled llm_outputs.csv and exit")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("bizlytics", "cmdstanpy", "prophet", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.score_annotations:
        print(grounding.score_annotations(args.score_annotations).to_string(index=False))
        return 0
    if not args.data:
        parser.error("--data is required")
    if args.quick:
        args.seeds, args.origins, args.top_products = 3, 2, 3

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    wanted = {name.strip() for name in args.only.split(",")}
    np.random.seed(0)
    started = time.time()

    values = read_table(args.data, args.sheet)
    truth = dict(pair.split("=", 1) for pair in args.truth.split(",")) if args.truth else None
    run = run_pipeline(values, locale=args.locale, overrides=truth)
    if not run.cleaning.processed:
        print("The file could not be processed: Date and Sales Amount were not both found. Pass --truth.", file=sys.stderr)
        return 2
    frame = run.frame()
    sections: list[str] = ["# Bizlytics AI — experiment results", "",
                           f"Data: `{args.data.name}` · Python {platform.python_version()} · seeds {args.seeds} · "
                           f"horizon {args.horizon} · origins {args.origins}", ""]
    describe(run, out)
    sections.append((out / "dataset_description.md").read_text(encoding="utf-8"))

    def step(name: str, function, *a, **kw):
        if name not in wanted:
            return None
        logging.info("=== %s ===", name)
        t = time.time()
        try:
            result = function(*a, **kw)
        except Exception:  # noqa: BLE001 - one failing experiment must not lose the others
            logging.exception("%s failed", name)
            sections.append(f"## {name}\n\nFailed — see the log.")
            return None
        logging.info("%s finished in %.0fs", name, time.time() - t)
        for file_name in REPORTS.get(name, ()):
            if (out / file_name).exists():
                sections.append((out / file_name).read_text(encoding="utf-8"))
        return result

    step("forecasting", forecasting.run, frame, out, horizon=args.horizon, origins=args.origins, top_products=args.top_products)
    step("anomalies", anomalies.run, frame, out, seeds=args.seeds)
    step("basket", patterns.market_basket, frame, out, seeds=args.seeds)
    step("segmentation", patterns.segmentation, frame, out)
    step("xai", xai.run, frame, out, seeds=args.seeds)
    if "grounding" in wanted:
        from .app_session import running_app

        with running_app(values, out / "app", locale=args.locale) as app:
            app.post("/api/ai/insights")
            case_study = {path: app.client.get(path).json() for path in CASE_STUDY_ENDPOINTS}
            write_json(case_study, out / "case_study_outputs.json")
            write_json(app.get("/api/ai/insights"), out / "case_study_insights.json")
            evidence = app.evidence()
        if evidence:
            write_json(evidence, out / "case_study_evidence.json")
            step("grounding", grounding.benchmark, evidence, out, seeds=min(args.seeds, 5))
            grounding.llm_outputs(evidence, out)
    step("mapping", mapping.mapping_robustness, values, out, locale=args.locale, truth=truth, seeds=min(args.seeds, 10))
    step("scalability", mapping.scalability, values, out, locale=args.locale,
         sizes=(1_000, 5_000) if args.quick else (1_000, 10_000, 50_000))

    sections.append(f"\n_Total run time: {time.time() - started:.0f} s._\n")
    (out / "RESULTS.md").write_text("\n\n".join(sections), encoding="utf-8")
    print(f"Done. Tables in {out}/, overview in {out / 'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
