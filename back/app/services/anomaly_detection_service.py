"""Anomaly detection: which periods had unusually high or low sales?

Pipeline::

    regular series -> expected value per period -> method -> flagged periods
        -> severity -> plain-language explanation

Four methods are implemented and the data decides which one runs (``choose_method``):

==================  ==========================================================
Isolation Forest    Primary ML method (Liu, Ting & Zhou, 2008). Used when there
                    are at least 60 periods. Scores every period on its revenue
                    and — when the dataset has them — its transaction count and
                    units, each measured against its own expected value.
Rolling baseline    Each period against a local baseline: the median of the same
                    weekday in nearby weeks, or of the surrounding periods —
                    whichever predicts the series better. Used for shorter
                    series that have a trend or a repeating pattern.
Z-score             Modified z-score (Iglewicz & Hoaglin): distance from the
                    overall median in robust standard deviations. Only for
                    stable, roughly symmetric series of 30+ periods, because it
                    assumes one level and a symmetric spread.
IQR                 Tukey's fences (1.5 x IQR beyond the quartiles). Makes no
                    distribution assumption; the fallback for short or skewed
                    series.
==================  ==========================================================

Why Isolation Forest is not used on its own: its score ranks periods by how easily
they are isolated, but the original paper defines no cut-off, and scikit-learn's
default (score > 0.5) marked 10-27% of perfectly ordinary simulated days as outliers
in our tests. A fixed ``contamination`` is worse — it always flags that share of the
data, anomalies or not. So a period is reported only when the forest isolates it
**and** at least one measure is more than 3.5 robust standard deviations from its
expected value. Clean data therefore produces (almost) no anomalies.

There is no accuracy score for this module: a sales sheet has no labelled anomalies
to check against, and inventing one would be dishonest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from app.services import explainability_service as xai
from app.services import feature_engineering_service as features
from app.services.feature_engineering_service import (
    DAY,
    MONTH,
    PANDAS_FREQ,
    ROBUST_Z_THRESHOLD,
    WEEK,
    InsufficientData,
    PreparedSeries,
    plural,
)

NOT_ENOUGH_HISTORY = "There is not enough sales history to tell unusual periods from normal ones."
# Four full weeks of days: with fewer, a normal weekly rhythm (a regularly quiet
# Sunday) cannot be told apart from an unusual day, because each weekday has too few
# other observations to form a robust expected value.
MIN_PERIODS = {DAY: 28, WEEK: 12, MONTH: 12}

ISOLATION_FOREST_MIN_PERIODS = 60
ISOLATION_FOREST_TREES = 200
# The paper's anomaly score s(x) in (0, 1]; scikit-learn treats s > 0.5 as an outlier.
ISOLATION_SCORE_THRESHOLD = 0.5
ZSCORE_MIN_PERIODS = 30
# Largest (octile) skewness still treated as "roughly symmetric" for the z-score.
ZSCORE_MAX_SKEWNESS = 0.2
IQR_FENCE = 1.5
TREND_ALPHA = 0.05
RANDOM_STATE = 42

METHOD_KEYS = ("isolation_forest", "rolling_baseline", "zscore", "iqr")
METHOD_LABELS = {
    "isolation_forest": "Isolation Forest",
    "rolling_baseline": "Rolling baseline",
    "zscore": "Z-score (modified)",
    "iqr": "IQR (Tukey's fences)",
}
METHOD_DESCRIPTIONS = {
    "isolation_forest": (
        f"An ensemble of {ISOLATION_FOREST_TREES} random trees scores how easily each period can be isolated from "
        f"the rest. A period is reported when the forest isolates it and at least one measure is more than "
        f"{ROBUST_Z_THRESHOLD} robust standard deviations from its expected value."
    ),
    "rolling_baseline": (
        f"Each period is compared with its own expected value and reported when it is more than "
        f"{ROBUST_Z_THRESHOLD} robust standard deviations away."
    ),
    "zscore": (
        f"Each period is compared with the overall median and reported when it is more than "
        f"{ROBUST_Z_THRESHOLD} robust standard deviations away (the modified z-score, which a few extreme "
        "periods cannot distort the way they distort the ordinary z-score)."
    ),
    "iqr": (
        f"A period is reported when it lies more than {IQR_FENCE} times the interquartile range beyond the "
        "middle half of all values."
    ),
}
SCORE_LABELS = {
    "isolation_forest": "Isolation score (0-1)",
    "rolling_baseline": "Robust z-score",
    "zscore": "Modified z-score",
    "iqr": "IQRs beyond quartile",
}
MEASURE_NOUNS = {"revenue": "Sales", "transactions": "The number of transactions", "quantity": "Units sold"}
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


@dataclass
class AnomalyOutcome:
    model_key: str
    model_name: str
    selection_reason: str
    parameters: dict[str, Any]
    metrics: dict[str, Any]
    result: dict[str, Any]


def prepare(daily: pd.Series) -> PreparedSeries:
    return features.prepare_series(daily, MIN_PERIODS)


def severity_of(ratio: float) -> str:
    """How far past the reporting threshold a period is.

    Up to 1.5x the threshold is "low", up to 2x "medium", beyond that "high". For the
    IQR method 2x is exactly Tukey's outer fence (3 x IQR), where NIST's handbook
    starts calling a point an "extreme outlier".
    """
    if ratio >= 2.0:
        return "high"
    return "medium" if ratio >= 1.5 else "low"


# --- Method choice -------------------------------------------------------------------------


def method_applicability(observations: int, frequency: str) -> dict[str, str | None]:
    """For each method: None if it can run on this series, otherwise why not."""
    return {
        "isolation_forest": (
            None
            if observations >= ISOLATION_FOREST_MIN_PERIODS
            else f"Needs at least {plural(ISOLATION_FOREST_MIN_PERIODS, frequency)} of history; "
            f"this dataset has {observations}."
        ),
        "rolling_baseline": None,
        "zscore": None,
        "iqr": None,
    }


def choose_method(values: np.ndarray, frequency: str, profile: features.Deviations) -> tuple[str, str]:
    """Pick the method this series can support, and say why."""
    count = len(values)
    if count >= ISOLATION_FOREST_MIN_PERIODS:
        return "isolation_forest", (
            f"There are {plural(count, frequency)} of history, enough for Isolation Forest (the primary method) "
            "to learn what a normal period looks like."
        )
    shorter = f"With {plural(count, frequency)} of history there is too little for Isolation Forest"
    _, trend_p = features.trend_test(values)
    if profile.baseline == "seasonal" or trend_p < TREND_ALPHA:
        pattern = "a repeating pattern" if profile.baseline == "seasonal" else "a trend"
        return "rolling_baseline", (
            f"{shorter}, and sales show {pattern}, so each period is compared with its own local baseline "
            "instead of one overall average."
        )
    if count >= ZSCORE_MIN_PERIODS and abs(features.octile_skewness(values)) <= ZSCORE_MAX_SKEWNESS:
        return "zscore", (
            f"{shorter}. Sales have no trend or repeating pattern and are roughly symmetric, "
            "which is what the z-score assumes."
        )
    why = "skewed" if count >= ZSCORE_MIN_PERIODS else "few"
    return "iqr", (
        f"{shorter}. The values are {why}, so the IQR rule is used: it makes no assumption about how sales "
        "are distributed."
    )


# --- Detection -----------------------------------------------------------------------------


@dataclass
class Detection:
    expected: np.ndarray
    score: np.ndarray
    flagged: np.ndarray
    # |strength| / threshold for flagged periods: drives severity.
    ratio: np.ndarray
    parameters: dict[str, Any]
    notes: list[str]
    # Per-measure deviations for Isolation Forest explanations: measure -> (actual, expected, z).
    drivers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]


def classic_zscores(values: np.ndarray) -> np.ndarray:
    """(x - mean) / sample standard deviation — kept to show why it is not used for detection."""
    deviation = float(np.std(values, ddof=1))
    return (values - np.mean(values)) / deviation if deviation > 0 else np.zeros(len(values))


def detect_zscore(values: np.ndarray) -> Detection:
    """Modified z-score: M = (x - median) / (1.4826 x MAD), reported when |M| > 3.5.

    The textbook z-score uses the mean and standard deviation, which the anomalies
    themselves inflate: one large spike raises the standard deviation enough to hide
    a second anomaly ("masking"), and with n values no z-score can exceed
    (n - 1) / sqrt(n) at all. NIST's handbook therefore recommends Iglewicz &
    Hoaglin's modified z-score, built on the median and the MAD, with a cutoff of 3.5.
    """
    count = len(values)
    median = float(np.median(values))
    sigma = features.robust_sigma(values)
    z = (values - median) / sigma if sigma > 0 else np.zeros(count)
    return Detection(
        expected=np.full(count, median),
        score=z,
        flagged=np.abs(z) > ROBUST_Z_THRESHOLD,
        ratio=np.abs(z) / ROBUST_Z_THRESHOLD,
        parameters={"median": median, "robust_sd": sigma, "threshold": ROBUST_Z_THRESHOLD},
        notes=[],
        drivers={},
    )


def detect_iqr(values: np.ndarray) -> Detection:
    count = len(values)
    q1, median, q3 = (float(q) for q in np.percentile(values, [25, 50, 75]))
    iqr = q3 - q1
    parameters = {"q1": q1, "median": median, "q3": q3, "iqr": iqr, "fence": IQR_FENCE,
                  "lower_fence": q1 - IQR_FENCE * iqr, "upper_fence": q3 + IQR_FENCE * iqr}  # fmt: skip
    if iqr <= 0:
        return Detection(
            np.full(count, median), np.zeros(count), np.zeros(count, dtype=bool), np.zeros(count), parameters,
            ["The middle half of the values are identical, so the IQR rule cannot separate unusual periods here."], {},
        )  # fmt: skip
    # Signed distance beyond the nearest quartile, in IQR units (0 inside the box).
    score = np.where(values > q3, (values - q3) / iqr, np.where(values < q1, (values - q1) / iqr, 0.0))
    return Detection(
        np.full(count, median), score, np.abs(score) > IQR_FENCE, np.abs(score) / IQR_FENCE, parameters, [], {}
    )


def detect_rolling_baseline(values: np.ndarray, profile: features.Deviations) -> Detection:
    return Detection(
        expected=profile.expected,
        score=profile.z,
        flagged=np.abs(profile.z) > ROBUST_Z_THRESHOLD,
        ratio=np.abs(profile.z) / ROBUST_Z_THRESHOLD,
        parameters={"threshold": ROBUST_Z_THRESHOLD, "robust_sd": profile.sigma, "baseline": profile.baseline,
                    "scale": profile.scale},  # fmt: skip
        notes=[],
        drivers={},
    )


def detect_isolation_forest(
    values: np.ndarray, frequency: str, profile: features.Deviations, extra: dict[str, np.ndarray]
) -> Detection:
    """Isolation Forest on how far each measure is from its own expected value."""
    drivers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {"revenue": (values, profile.expected, profile.z)}
    for name, series in extra.items():
        if np.ptp(series) == 0:
            continue  # a measure that never changes carries no information
        deviation = features.deviations(series, frequency)
        drivers[name] = (series, deviation.expected, deviation.z)
    matrix = np.column_stack([z for _, _, z in drivers.values()])

    forest = IsolationForest(
        n_estimators=ISOLATION_FOREST_TREES, max_samples="auto", contamination="auto", random_state=RANDOM_STATE
    ).fit(matrix)
    score = -forest.score_samples(matrix)  # the paper's s(x): close to 1 = easily isolated
    isolated = score > ISOLATION_SCORE_THRESHOLD
    largest = np.max(np.abs(matrix), axis=1)
    return Detection(
        expected=profile.expected,
        score=score,
        flagged=isolated & (largest > ROBUST_Z_THRESHOLD),
        ratio=largest / ROBUST_Z_THRESHOLD,
        parameters={
            "trees": ISOLATION_FOREST_TREES,
            "max_samples": int(min(256, len(values))),
            "contamination": "auto",
            "isolation_threshold": ISOLATION_SCORE_THRESHOLD,
            "materiality_threshold": ROBUST_Z_THRESHOLD,
            "measures": list(drivers),
            "isolated_by_forest": int(isolated.sum()),
            "baseline": profile.baseline,
            "scale": profile.scale,
        },
        notes=[
            f"The forest alone isolated {int(isolated.sum())} of {len(values)} periods; only those that are also far "
            "from their expected value are reported, because isolation by itself marks many ordinary periods."
        ],
        drivers=drivers,
    )


# --- Explanations ----------------------------------------------------------------------------


def _percent(actual: float, expected: float) -> float | None:
    return (actual - expected) / abs(expected) if abs(expected) > 1e-9 else None


def _compared_with(measure: str, actual: float, expected: float, context: str) -> str:
    noun = MEASURE_NOUNS[measure]
    verb = "was" if measure == "transactions" else "were"
    change = _percent(actual, expected)
    if change is None:
        return f"{noun} {verb} recorded on {context} that normally has none." if actual > 0 else ""
    if actual == 0 and expected > 0:
        return f"{noun} {verb} zero, where {context} normally has some."
    direction = "higher" if change > 0 else "lower"
    return f"{noun} {verb} {abs(change):.0%} {direction} than expected for {context}."


def _explain(method: str, index: int, timestamp: pd.Timestamp, values: np.ndarray, detection: Detection,
             frequency: str, seasonal: bool) -> tuple[str, str, list[dict[str, Any]]]:  # fmt: skip
    """(explanation, direction, drivers) for one flagged period."""
    actual, expected = float(values[index]), float(detection.expected[index])
    context = f"a {WEEKDAYS[timestamp.dayofweek]}" if frequency == DAY and seasonal else f"this {frequency}"
    drivers: list[dict[str, Any]] = []

    if method == "zscore":
        z = float(detection.score[index])
        text = f"Sales were {abs(z):.1f} robust standard deviations {'above' if z > 0 else 'below'} the typical {frequency}."
        return text, "spike" if z > 0 else "drop", drivers
    if method == "iqr":
        k = float(detection.score[index])
        side = "above the upper" if k > 0 else "below the lower"
        text = f"Sales were {abs(k):.1f} times the interquartile range {side} quartile of all periods."
        return text, "spike" if k > 0 else "drop", drivers
    if method == "rolling_baseline":
        text = _compared_with("revenue", actual, expected, context)
        return text, "spike" if detection.score[index] > 0 else "drop", drivers

    # Isolation Forest: name every measure that is itself far from expected — sales
    # first when sales are one of them, then the others, most unusual first.
    ranked = sorted(detection.drivers.items(), key=lambda item: (item[0] != "revenue", -abs(item[1][2][index])))
    sentences = []
    for name, (series, baseline, z) in ranked:
        if abs(z[index]) <= ROBUST_Z_THRESHOLD:
            continue
        drivers.append(
            {"measure": name, "actual": round(float(series[index]), 2), "expected": round(float(baseline[index]), 2),
             "z": round(float(z[index]), 2)}  # fmt: skip
        )
        sentences.append(_compared_with(name, float(series[index]), float(baseline[index]), context))
    if all(driver["measure"] != "revenue" for driver in drivers):
        sentences.append("Sales themselves were close to expected.")
    # The direction is that of the most unusual measure.
    primary_z = max((z[index] for _, _, z in detection.drivers.values()), key=abs)
    return " ".join(s for s in sentences if s), "spike" if primary_z > 0 else "drop", drivers


# --- Entry point -------------------------------------------------------------------------------


def _align(prepared: PreparedSeries, daily: pd.Series) -> np.ndarray:
    """Put another daily measure on the same calendar periods as the prepared series."""
    index = prepared.values.index
    if prepared.frequency == DAY:
        return daily.reindex(index, fill_value=0.0).to_numpy(dtype="float64")
    last_day = index[-1] + (pd.Timedelta(days=6) if prepared.frequency == WEEK else pd.offsets.MonthEnd(1))
    calendar = pd.date_range(index[0], last_day, freq="D")
    totals = daily.reindex(calendar, fill_value=0.0).resample(PANDAS_FREQ[prepared.frequency], label="left", closed="left").sum()
    return totals.reindex(index, fill_value=0.0).to_numpy(dtype="float64")


def _baseline_description(profile: features.Deviations, frequency: str) -> str:
    cycles = features.SEASONAL_NEIGHBOUR_CYCLES
    if profile.baseline == "seasonal":
        same = {
            DAY: f"the same weekday in the {cycles} weeks before and after it",
            WEEK: f"the same week of the year in the {cycles} years before and after it",
            MONTH: f"the same month in the {cycles} years before and after it",
        }[frequency]
        expected = f"the median of {same}, because that predicts this series better than the surrounding {frequency}s do"
    else:
        expected = f"the median of the {plural(features.HALF_WINDOW[frequency], frequency)} before and after it"
    measured = (
        "Deviations are measured in relative (percentage) terms, because this series varies in proportion to its level."
        if profile.scale == "relative"
        else "Deviations are measured in absolute terms."
    )
    return (
        f"Each {frequency}'s expected value is {expected} (after allowing for the overall trend); "
        f"the {frequency} itself is never used to predict itself. {measured}"
    )


# Products whose own series are compared with their expected level when a period is flagged.
CONTRIBUTOR_PRODUCTS = 30


def _product_baselines(prepared: PreparedSeries, products: pd.DataFrame | None,
                       names: dict[int, dict[str, Any]] | None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, str | None]]:  # fmt: skip
    """Each top product's sales and expected sales on the prepared calendar, by the same baseline as the total."""
    if products is None or products.empty or not names:
        return {}, {}, {}
    top = products.groupby("product_id")["revenue"].sum().sort_values(ascending=False).index[:CONTRIBUTOR_PRODUCTS]
    actual: dict[str, np.ndarray] = {}
    expected: dict[str, np.ndarray] = {}
    categories: dict[str, str | None] = {}
    for product_id in top:
        info = names.get(int(product_id))
        if not info:
            continue
        rows = products[products["product_id"] == product_id]
        daily = pd.Series(rows["revenue"].to_numpy(), index=pd.DatetimeIndex(rows["date"])).groupby(level=0).sum()
        aligned = _align(prepared, daily)
        try:
            baseline = features.deviations(aligned, prepared.frequency).expected
        except Exception:  # noqa: BLE001 - a product too sparse for a baseline is simply not a contributor
            continue
        name = str(info["name"])
        actual[name], expected[name], categories[name] = aligned, np.asarray(baseline, dtype="float64"), info.get("category")
    return actual, expected, categories


def run(prepared: PreparedSeries, measures: pd.DataFrame | None = None, *, method: str = "auto",
        products: pd.DataFrame | None = None, product_names: dict[int, dict[str, Any]] | None = None) -> AnomalyOutcome:  # fmt: skip
    """Detect anomalous periods. ``method`` is "auto" or one of ``METHOD_KEYS``.

    ``measures`` is the per-day frame from ``load_daily_measures`` (revenue plus
    optional transactions / quantity); only Isolation Forest uses the extra columns.
    ``products`` / ``product_names`` (``load_product_daily_sales`` / ``load_product_names``),
    when given, explain each flagged period by the products that moved with it.
    """
    if method != "auto" and method not in METHOD_KEYS:
        raise ValueError(f"Unknown method: {method}")
    frequency = prepared.frequency
    values = prepared.array
    index = pd.DatetimeIndex(prepared.values.index)
    count = len(values)
    notes = list(prepared.notes)
    profile = features.deviations(values, frequency)
    applicability = method_applicability(count, frequency)

    if method == "auto":
        chosen, reason = choose_method(values, frequency, profile)
    else:
        chosen = method
        if applicability[chosen]:
            raise InsufficientData(f"{METHOD_LABELS[chosen]} cannot be used here. {applicability[chosen]}")
        reason = f"You chose {METHOD_LABELS[chosen]}."
        recommended, _ = choose_method(values, frequency, profile)
        if recommended != chosen:
            notes.append(f"For this dataset {METHOD_LABELS[recommended]} is the recommended method.")

    if chosen == "zscore":
        detection = detect_zscore(values)
    elif chosen == "iqr":
        detection = detect_iqr(values)
    elif chosen == "rolling_baseline":
        detection = detect_rolling_baseline(values, profile)
    else:
        extra = {}
        if measures is not None:
            extra = {name: _align(prepared, measures[name]) for name in measures.columns if name != "revenue"}
        detection = detect_isolation_forest(values, frequency, profile, extra)
    notes.extend(detection.notes)

    uses_baseline = chosen in ("rolling_baseline", "isolation_forest")
    if count < ISOLATION_FOREST_MIN_PERIODS:
        notes.append(
            f"With only {plural(count, frequency)} of history the normal range is known only roughly: "
            "a low-severity finding may be ordinary variation."
        )
    if uses_baseline:
        notes.append(_baseline_description(profile, frequency))
    elif profile.baseline == "seasonal":
        notes.append(
            f"This series has a repeating pattern, which {METHOD_LABELS[chosen]} ignores: "
            "regularly busy or quiet periods may be reported as unusual."
        )
    seasonal = uses_baseline and profile.baseline == "seasonal"

    product_actual, product_expected, categories = (
        _product_baselines(prepared, products, product_names) if detection.flagged.any() else ({}, {}, {})
    )
    anomalies: list[dict[str, Any]] = []
    severities: list[str | None] = [None] * count
    for i in np.flatnonzero(detection.flagged):
        actual, expected = float(values[i]), float(detection.expected[i])
        explanation, direction, drivers = _explain(chosen, int(i), index[i], values, detection, frequency, seasonal)
        severities[i] = severity_of(float(detection.ratio[i]))
        # Explainable AI: which products account for the gap between actual and expected.
        contributors = xai.anomaly_contributors(int(i), actual - expected, product_actual, product_expected, categories)
        anomalies.append(
            {
                "period": index[i].date().isoformat(),
                "actual": round(actual, 2),
                "expected": round(expected, 2),
                "difference": round(actual - expected, 2),
                "difference_pct": None if (change := _percent(actual, expected)) is None else round(change, 4),
                "score": round(float(detection.score[i]), 3),
                "severity": severities[i],
                "direction": direction,
                "explanation": explanation,
                "drivers": drivers,
                "contributors": contributors,
                "contributors_text": xai.contributors_sentence(contributors, direction),
            }
        )
    anomalies.sort(key=lambda item: item["period"], reverse=True)
    by_severity = {level: sum(1 for item in anomalies if item["severity"] == level) for level in ("high", "medium", "low")}

    return AnomalyOutcome(
        model_key=chosen,
        model_name=METHOD_LABELS[chosen],
        selection_reason=reason,
        parameters=detection.parameters,
        metrics={
            "periods": count,
            "anomalies": len(anomalies),
            "anomaly_rate": round(len(anomalies) / count, 4),
            **by_severity,
        },
        result={
            "frequency": frequency,
            "method": {
                "key": chosen,
                "label": METHOD_LABELS[chosen],
                "description": METHOD_DESCRIPTIONS[chosen],
                "score_label": SCORE_LABELS[chosen],
            },
            "methods": [
                {"key": key, "label": METHOD_LABELS[key], "applicable": applicability[key] is None,
                 "reason": applicability[key], "selected": key == chosen}
                for key in METHOD_KEYS
            ],  # fmt: skip
            "points": [
                {
                    "period": index[i].date().isoformat(),
                    "actual": round(float(values[i]), 2),
                    "expected": round(float(detection.expected[i]), 2),
                    "severity": severities[i],
                }
                for i in range(count)
            ],
            "anomalies": anomalies,
            "summary": {
                "periods": count,
                "anomalies": len(anomalies),
                "spikes": sum(1 for item in anomalies if item["direction"] == "spike"),
                "drops": sum(1 for item in anomalies if item["direction"] == "drop"),
                **by_severity,
            },
            "series": prepared.describe(),
            "notes": notes,
        },
    )
