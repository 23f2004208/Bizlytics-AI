"""Anomaly-detection benchmark by injection into the real series.

A sales sheet has no labelled anomalies, so (as is standard for unlabelled series) known
anomalies are planted into the real daily revenue and each method is scored on finding them.

* For each seed, ``k`` days are chosen at random (away from the first and last week) and
  shifted by ``size`` robust standard deviations of the week-on-week change (spikes and drops).
* Days a method already flags on the *unmodified* series are treated as unlabelled real
  anomalies: they count neither for nor against it.
* Precision, recall and F1 are pooled over seeds; the false-alarm rate is measured on the
  unmodified series.

Methods: the production selector (``auto``) and each production method forced, plus two
textbook baselines the production code deliberately departs from (README, Anomaly detection):
the classic mean/std z-score (|z| > 3) and scikit-learn's Isolation Forest with its default
``contamination="auto"`` cut-off on the raw values. The second is the ablation of the
"Isolation Forest must also exceed 3.5 robust SDs" condition.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from app.services import anomaly_detection_service as ad
from app.services import feature_engineering_service as features

from .common import daily_revenue, markdown_table, write_table

logger = logging.getLogger("experiments.anomalies")


def _production(method: str):
    def detect(series: pd.Series) -> set[pd.Timestamp]:
        outcome = ad.run(ad.prepare(series), None, method=method)
        return {pd.Timestamp(item["period"]) for item in outcome.result["anomalies"]}

    return detect


def _classic_z(series: pd.Series) -> set[pd.Timestamp]:
    values = series.to_numpy(dtype="float64")
    sd = values.std(ddof=1)
    if sd == 0:
        return set()
    z = (values - values.mean()) / sd
    return {series.index[i] for i in np.flatnonzero(np.abs(z) > 3)}


def _default_isolation_forest(series: pd.Series) -> set[pd.Timestamp]:
    values = series.to_numpy(dtype="float64").reshape(-1, 1)
    flags = IsolationForest(n_estimators=200, contamination="auto", random_state=0).fit_predict(values)
    return {series.index[i] for i in np.flatnonzero(flags == -1)}


METHODS = {
    "auto": _production("auto"),
    **{key: _production(key) for key in ad.METHOD_KEYS},
    "baseline_classic_zscore": _classic_z,
    "baseline_isolation_forest_default": _default_isolation_forest,
}


def inject(series: pd.Series, rng: np.random.Generator, k: int, size: float) -> tuple[pd.Series, set[pd.Timestamp]]:
    values = series.to_numpy(dtype="float64").copy()
    change = values[7:] - values[:-7]
    sigma = features.robust_sigma(change - np.median(change)) / np.sqrt(2) if len(change) > 7 else values.std()
    sigma = sigma if sigma and np.isfinite(sigma) and sigma > 0 else max(values.std(), 1.0)
    candidates = np.arange(7, len(values) - 7)
    chosen = rng.choice(candidates, size=min(k, len(candidates)), replace=False)
    for i in chosen:
        sign = rng.choice([1.0, -1.0])
        values[i] = max(values[i] + sign * size * sigma, 0.0)
    return pd.Series(values, index=series.index, name=series.name), {series.index[i] for i in chosen}


def run(frame: pd.DataFrame, out: Path, *, seeds: int = 20, k: int = 3, sizes: tuple[float, ...] = (3.0, 5.0, 8.0)
        ) -> dict[str, pd.DataFrame]:
    base = ad.prepare(daily_revenue(frame)).values.astype("float64")
    if len(base) < 28:
        logger.warning("Anomaly benchmark skipped: needs at least 28 days.")
        return {}
    clean_flags = {}
    rows: list[dict[str, Any]] = []
    for method, detect in METHODS.items():
        try:
            clean_flags[method] = detect(base)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s could not run on this series: %s", method, exc)
            continue
        rows.append({"method": method, "size_sd": 0.0, "seed": None, "tp": 0, "fp": len(clean_flags[method]),
                     "fn": 0, "false_alarm_rate_clean": len(clean_flags[method]) / len(base)})
    for size in sizes:
        for seed in range(seeds):
            injected, truth = inject(base, np.random.default_rng(seed), k, size)
            for method, detect in METHODS.items():
                if method not in clean_flags:
                    continue
                try:
                    flagged = detect(injected)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("%s failed: %s", method, exc)
                    continue
                ignore = clean_flags[method] - truth
                tp = len(flagged & truth)
                fp = len(flagged - truth - ignore)
                rows.append({"method": method, "size_sd": size, "seed": seed, "tp": tp, "fp": fp, "fn": len(truth) - tp,
                             "false_alarm_rate_clean": None})
    raw = write_table(rows, out / "anomaly_runs.csv")
    scored = raw[raw["size_sd"] > 0].groupby(["method", "size_sd"])[["tp", "fp", "fn"]].sum().reset_index()
    scored["precision"] = scored["tp"] / (scored["tp"] + scored["fp"]).replace(0, np.nan)
    scored["recall"] = scored["tp"] / (scored["tp"] + scored["fn"]).replace(0, np.nan)
    scored["f1"] = 2 * scored["precision"] * scored["recall"] / (scored["precision"] + scored["recall"]).replace(0, np.nan)
    alarms = raw[raw["size_sd"] == 0].set_index("method")["false_alarm_rate_clean"]
    scored["false_alarm_rate_clean"] = scored["method"].map(alarms)
    write_table(scored, out / "anomaly_summary.csv")
    (out / "anomaly_summary.md").write_text("## Anomaly detection (injected anomalies)\n\n" + markdown_table(scored),
                                            encoding="utf-8")
    return {"summary": scored}
