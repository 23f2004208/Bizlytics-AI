"""Explainable-AI evaluation: are the explanations faithful to the models they explain?

Four measurable properties (the usual XAI evaluation criteria: local accuracy / additivity,
deletion-based faithfulness, surrogate fidelity, and correct attribution on planted ground truth):

1. **Additivity** — forecast parts must sum to the forecast (linear: exact terms; RF: TreeSHAP).
2. **Deletion test (SHAP)** — replacing the input SHAP ranks most important with its training
   mean must move the random forest's prediction more than replacing a random input does.
   The forest is fitted on the whole history: this tests the explanation, not forecast accuracy.
3. **Surrogate fidelity** — how often the segment rules give the K-Means segment, at tree depths 2-4,
   in-sample and 5-fold cross-validated.
4. **Planted contributor recovery** — a spike is added to one product on a random day; the anomaly
   explanation must name that product first (hit rate over seeds), and the share of the gap it
   explains is reported.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from app.services import anomaly_detection_service as ad
from app.services import customer_segmentation_service as seg
from app.services import explainability_service as xai
from app.services import feature_engineering_service as features
from app.services import forecasting_service as fc

from .common import daily_revenue, markdown_table, write_table
from .patterns import _rfm

logger = logging.getLogger("experiments.xai")


def additivity(frame: pd.DataFrame) -> list[dict[str, Any]]:
    prepared = fc.prepare(daily_revenue(frame))
    rows = []
    for key in ("mean", "naive", "seasonal_naive", "linear_regression", "random_forest"):
        try:
            outcome = fc.run(prepared, model=key)
        except features.InsufficientData as exc:
            rows.append({"test": "additivity", "model": key, "result": None, "detail": f"not applicable: {exc.reason[:80]}"})
            continue
        attribution = outcome.result["explanation"]["attribution"]
        rows.append({"test": "additivity", "model": key, "result": attribution["additivity"]["max_error"],
                     "detail": f"largest gap between sum(parts) and forecast over {len(attribution['periods'])} periods; "
                               f"holds={attribution['additivity']['holds']}"})  # fmt: skip
    return rows


def deletion_test(frame: pd.DataFrame, seeds: int) -> list[dict[str, Any]]:
    prepared = fc.prepare(daily_revenue(frame))
    values, index = prepared.array, pd.DatetimeIndex(prepared.values.index)
    design, target = features.lag_training_matrix(values, index, prepared.frequency)
    if len(target) < 30:
        return [{"test": "deletion", "model": "random_forest", "result": None, "detail": "too little history"}]
    model = RandomForestRegressor(n_estimators=200, max_features=1 / 3, min_samples_leaf=5, random_state=42, n_jobs=1)
    model.fit(design, target)
    shap_values = np.asarray(xai._shap_explainer(model).shap_values(design))  # noqa: SLF001
    means = design.mean(axis=0)
    rng = np.random.default_rng(0)
    top_effects, random_effects = [], []
    for i, row in enumerate(design):
        base = model.predict(row[None, :])[0]
        top = int(np.argmax(np.abs(shap_values[i])))
        changed = row.copy()
        changed[top] = means[top]
        top_effects.append(abs(model.predict(changed[None, :])[0] - base))
        for _ in range(seeds):
            other = int(rng.integers(design.shape[1]))
            changed = row.copy()
            changed[other] = means[other]
            random_effects.append(abs(model.predict(changed[None, :])[0] - base))
    top_mean, random_mean = float(np.mean(top_effects)), float(np.mean(random_effects))
    return [{"test": "deletion", "model": "random_forest", "result": round(top_mean / max(random_mean, 1e-9), 3),
             "detail": f"mean absolute change removing the top-SHAP input {top_mean:.3f} vs a random input {random_mean:.3f} "
                       f"over {len(design)} rows (ratio > 1 = SHAP finds the inputs that matter)"}]  # fmt: skip


def surrogate_fidelity(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame["customer"].isna().all():
        return [{"test": "surrogate_fidelity", "model": "segments", "result": None, "detail": "no Customer ID"}]
    rfm = _rfm(frame)
    outcome = seg.run(rfm, reference_date=frame["date"].max().date(),
                      frequency_basis="transactions" if frame["transaction"].notna().any() else "purchase days")  # fmt: skip
    if not outcome.result["clustered"]:
        return [{"test": "surrogate_fidelity", "model": "segments", "result": None, "detail": "no clear segments"}]
    matrix, used = seg.scale_features(rfm.reset_index(drop=True))
    labels, _, _ = seg.evaluate_k(matrix, outcome.metrics["clusters"])
    names = {segment["cluster"]: segment["label"] for segment in outcome.result["segments"]}
    rows = []
    for depth in (2, 3, 4):
        rules = xai.segment_rules(rfm.reset_index(drop=True), labels, names, used, max_depth=depth)
        rows.append({"test": "surrogate_fidelity", "model": f"tree depth {depth}", "result": rules["fidelity"],
                     "detail": f"cv fidelity {rules['cv_fidelity']}, {len(rules['rules'])} rules"})  # fmt: skip
    return rows


def contributor_recovery(frame: pd.DataFrame, seeds: int) -> list[dict[str, Any]]:
    if frame["product"].isna().all():
        return [{"test": "contributor_recovery", "model": "anomalies", "result": None, "detail": "no Product column"}]
    start, end = frame["date"].min().normalize(), frame["date"].max().normalize()
    days = pd.date_range(start, end, freq="D")
    top = frame.groupby("product")["amount"].sum().sort_values(ascending=False).index[:10]
    base = frame[frame["product"].isin(top)].groupby([frame["product"], frame["date"].dt.normalize()])["amount"].sum()
    ids = {name: i + 1 for i, name in enumerate(top)}
    names = {i: {"name": str(name), "category": None} for name, i in ids.items()}
    hits, shares, tested = 0, [], 0
    rng = np.random.default_rng(0)
    for _ in range(seeds):
        product = top[int(rng.integers(len(top)))]
        day = days[int(rng.integers(14, len(days) - 7))]
        rows = [{"product_id": ids[p], "date": d, "revenue": float(v), "quantity": 1.0, "records": 1}
                for (p, d), v in base.items()]  # fmt: skip
        frame_p = pd.DataFrame(rows)
        total = frame_p.groupby("date")["revenue"].sum().reindex(days, fill_value=0.0)
        typical = float(total.median())
        spike = 3 * typical
        frame_p = pd.concat([frame_p, pd.DataFrame([{"product_id": ids[product], "date": day, "revenue": spike,
                                                     "quantity": 1.0, "records": 1}])])  # fmt: skip
        total = frame_p.groupby("date")["revenue"].sum().reindex(days, fill_value=0.0)
        outcome = ad.run(ad.prepare(total), None, products=frame_p, product_names=names)
        flagged = next((a for a in outcome.result["anomalies"] if a["period"] == day.date().isoformat()), None)
        if flagged is None or not flagged["contributors"] or not flagged["contributors"]["contributors"]:
            continue
        tested += 1
        first = flagged["contributors"]["contributors"][0]
        hits += first["product"] == str(product)
        shares.append(first["share_of_gap"])
    return [{"test": "contributor_recovery", "model": "anomalies", "result": round(hits / tested, 3) if tested else None,
             "detail": f"planted product named first in {hits}/{tested} detected spikes; "
                       f"mean share of gap {np.mean(shares) if shares else float('nan'):.2f}"}]  # fmt: skip


def run(frame: pd.DataFrame, out: Path, *, seeds: int = 20) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for step in (lambda: additivity(frame), lambda: deletion_test(frame, min(seeds, 10)),
                 lambda: surrogate_fidelity(frame), lambda: contributor_recovery(frame, seeds)):  # fmt: skip
        try:
            rows.extend(step())
        except Exception as exc:  # noqa: BLE001 - one failing check must not lose the others
            logger.exception("XAI check failed")
            rows.append({"test": "error", "model": None, "result": None, "detail": str(exc)[:200]})
    summary = write_table(rows, out / "xai_summary.csv")
    (out / "xai_summary.md").write_text("## Explainable AI: faithfulness checks\n\n" + markdown_table(summary, ".4f"),
                                        encoding="utf-8")
    return summary
