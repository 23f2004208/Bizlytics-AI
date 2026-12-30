"""Explainable AI: why each model said what it said, in terms an owner can check.

Every explanation here has a property that can be verified, and the result reports
whether it held, so an explanation is never just a plausible-sounding story:

* **Forecast attributions** split each forecast period into parts that add up to the
  forecast (the *additivity* check is reported):
  - linear regression: its exact terms (starting level + trend + day-of-week / month effects);
  - random forest: TreeSHAP values (Lundberg et al., 2020), grouped into readable factors;
  - benchmarks: the single rule they apply (average, last value, same period last cycle);
  - ARIMA / Prophet: no per-period split is claimed; the what-if analysis below covers them.
* **What-if analysis** (model-agnostic, faithful by construction): the *selected* model is
  re-fitted on a changed history — unusual periods replaced by their expected value, the latest
  cycle replaced by the one before, the latest cycle 10% higher — and the change in the forecast
  is reported. This is occlusion / counterfactual sensitivity, valid for every model type.
* **Anomaly contributors**: which products account for the gap between a flagged period's
  actual and expected sales, with the share of the gap they explain.
* **Segment rules**: a shallow decision tree trained to reproduce the K-Means segments from the
  raw RFM values (a global surrogate model, Molnar 2022 §8.6). Its *fidelity* — how often its
  rules give the same segment as K-Means, in-sample and cross-validated — is reported, so the
  rules are only presented as describing the segments to the extent they really do.
* **Insight traces**: for each sentence of an AI insight, which evidence fact supports each
  figure and name in it, and (when a language model's wording was rejected) why.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("bizlytics.xai")

# Additivity tolerance: parts must sum to the prediction within this fraction of its size (or 0.01).
ADDITIVITY_TOLERANCE = 1e-6
WHAT_IF_UPLIFT = 0.10

WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December"]  # fmt: skip

# Random-forest features, grouped into the factors an owner thinks in.
FOREST_GROUPS = {
    "lag_1": "Last few periods",
    "lag_2": "Last few periods",
    "lag_3": "Last few periods",
    "lag_4": "Same period, recent cycles",
    "lag_7": "Same period, recent cycles",
    "lag_14": "Same period, recent cycles",
    "mean_last_3": "Recent average",
    "mean_last_4": "Recent average",
    "mean_last_7": "Recent average",
    "mean_last_28": "Recent average",
    "day_of_week": "Calendar",
    "day_of_month": "Calendar",
    "month": "Calendar",
    "is_weekend": "Calendar",
    "week_of_year": "Calendar",
}
DAY_GROUP_NAMES = {"Last few periods": "Last few days", "Same period, recent cycles": "Same weekday, recent weeks"}


def _round(value: float) -> float:
    return round(float(value), 2)


def _additivity_error(periods: list[dict[str, Any]], raw: Sequence[float]) -> float:
    errors = [abs(sum(part["value"] for part in period["parts_exact"]) - value) for period, value in zip(periods, raw, strict=True)]
    return float(max(errors, default=0.0))


def _finish(method: str, description: str, future: pd.DatetimeIndex, raw: np.ndarray,
            parts: list[list[tuple[str, float]]], *, base_label: str, note: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Package per-period parts (first part = the base), with an additivity check and an overall summary."""
    periods = []
    for timestamp, value, period_parts in zip(future, raw, parts, strict=True):
        periods.append({"period": timestamp.date().isoformat(), "value": _round(value),
                        "parts_exact": [{"factor": f, "value": float(v)} for f, v in period_parts]})  # fmt: skip
    error = _additivity_error(periods, raw)
    scale = max(float(np.max(np.abs(raw))) if len(raw) else 0.0, 1.0)
    for period in periods:
        period["parts"] = [{"factor": p["factor"], "value": _round(p["value"])} for p in period.pop("parts_exact")]
    factors: dict[str, float] = {}
    for period in periods:
        for part in period["parts"][1:]:
            factors[part["factor"]] = factors.get(part["factor"], 0.0) + abs(part["value"])
    total = sum(factors.values())
    overall = [
        {"factor": factor, "mean_abs_effect": _round(value / max(len(periods), 1)),
         "share": round(value / total, 4) if total > 0 else None}  # fmt: skip
        for factor, value in sorted(factors.items(), key=lambda item: -item[1])
    ]
    return {
        "available": True,
        "method": method,
        "description": description,
        "base_label": base_label,
        "periods": periods,
        "overall": overall,
        "additivity": {"max_error": round(error, 6), "holds": error <= max(ADDITIVITY_TOLERANCE * scale, 0.01)},
        "note": note,
    }


def unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason, "periods": [], "overall": []}


# --- Per-model attributions ------------------------------------------------------------------------


def explain_constant(label: str, description: str, future: pd.DatetimeIndex, raw: np.ndarray) -> dict[str, Any]:
    """Benchmarks: each period's forecast is one rule's value, so the rule is the whole explanation."""
    return _finish("rule", description, future, raw, [[(label, float(value))] for value in raw], base_label=label)


def explain_linear(model: Any, design: np.ndarray, names: list[str], future: pd.DatetimeIndex,
                   frequency: str) -> dict[str, Any]:  # fmt: skip
    """Exact: prediction = intercept + sum(coefficient x value). Dummies are grouped per weekday / month."""
    coefficients = np.asarray(model.coef_, dtype="float64")
    raw = np.asarray(model.predict(design), dtype="float64")
    parts = []
    for row in design:
        period_parts: list[tuple[str, float]] = [("Starting level", float(model.intercept_))]
        trend = coefficients[0] * row[0]
        period_parts.append(("Trend over time", float(trend)))
        weekday = sum(coefficients[j] * row[j] for j, name in enumerate(names) if name.startswith("weekday_"))
        month = sum(coefficients[j] * row[j] for j, name in enumerate(names) if name.startswith("month_"))
        if any(name.startswith("weekday_") for name in names):
            period_parts.append(("Day-of-week effect", float(weekday)))
        if any(name.startswith("month_") for name in names):
            period_parts.append(("Month effect", float(month)))
        parts.append(period_parts)
    reference = []
    if any(name.startswith("weekday_") for name in names):
        reference.append("Monday")
    if any(name.startswith("month_") for name in names):
        reference.append("January")
    note = (f"Day-of-week and month effects are measured against {' and '.join(reference)}, the reference level."
            if reference else None)  # fmt: skip
    return _finish(
        "exact linear decomposition",
        "The regression's own terms: a starting level, a straight-line trend, and fixed effects for the weekday "
        "or month. They add up exactly to the forecast.",
        future, raw, parts, base_label="Starting level", note=note,
    )  # fmt: skip


def _shap_explainer(model: Any) -> Any:
    import shap  # imported lazily: it is only needed when a random forest is selected

    return shap.TreeExplainer(model)


def explain_forest(model: Any, rows: np.ndarray, names: list[str], future: pd.DatetimeIndex, frequency: str,
                   training: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:  # fmt: skip
    """TreeSHAP per forecast period, grouped into factors; plus global mean |SHAP| per feature on the training rows."""
    explainer = _shap_explainer(model)
    values = np.asarray(explainer.shap_values(rows), dtype="float64")
    base = float(np.ravel(explainer.expected_value)[0])
    raw = np.asarray(model.predict(rows), dtype="float64")
    rename = DAY_GROUP_NAMES if frequency == "day" else {}

    def group(name: str) -> str:
        label = FOREST_GROUPS.get(name, name)
        return rename.get(label, label)

    order = list(dict.fromkeys(group(name) for name in names))
    parts = []
    for row_values in values:
        grouped = dict.fromkeys(order, 0.0)
        for name, contribution in zip(names, row_values, strict=True):
            grouped[group(name)] += float(contribution)
        parts.append([("Training average", base), *grouped.items()])
    explanation = _finish(
        "TreeSHAP (Shapley values)",
        "Shapley values from the random forest itself: how much each group of inputs moved each period's forecast "
        "away from the average training period. They add up exactly to the forecast.",
        future, raw, parts, base_label="Training average",
        note="Forecasts are made one period at a time, so later periods' 'recent sales' inputs include earlier forecasts.",
    )  # fmt: skip
    global_values = np.abs(np.asarray(explainer.shap_values(training), dtype="float64")).mean(axis=0)
    total = float(global_values.sum())
    importance = [
        {"feature": name, "group": group(name), "mean_abs_shap": round(float(value), 4),
         "share": round(float(value) / total, 4) if total > 0 else None}  # fmt: skip
        for name, value in sorted(zip(names, global_values, strict=True), key=lambda item: -item[1])
    ]
    return explanation, importance


# --- What-if analysis (model-agnostic) ---------------------------------------------------------------


def what_if(values: np.ndarray, refit: Callable[[np.ndarray], np.ndarray], *, expected: np.ndarray, z: np.ndarray,
            threshold: float, season_length: int, base_total: float, frequency: str) -> list[dict[str, Any]]:  # fmt: skip
    """Re-fit the selected model on changed histories and report how the forecast total moves."""
    unit = {"day": "day", "week": "week", "month": "month"}.get(frequency, "period")
    scenarios: list[tuple[str, str, np.ndarray]] = []
    unusual = np.abs(z) > threshold
    if unusual.any():
        changed = values.copy()
        changed[unusual] = expected[unusual]
        count = int(unusual.sum())
        scenarios.append((
            "without_unusual_periods",
            f"If the {count} unusual {unit}{'s' if count != 1 else ''} (see Anomaly Detection) had been at their "
            "expected level",
            changed,
        ))  # fmt: skip
    m = max(int(season_length), 1)
    if len(values) >= 3 * m:
        changed = values.copy()
        changed[-m:] = values[-2 * m : -m]
        scenarios.append(("repeat_previous_cycle",
                          f"If the latest {m} {unit}{'s' if m != 1 else ''} had repeated the {m} before them", changed))  # fmt: skip
    if len(values) > m:
        changed = values.copy()
        changed[-m:] = values[-m:] * (1 + WHAT_IF_UPLIFT)
        scenarios.append(("recent_uplift", f"If the latest {m} {unit}{'s' if m != 1 else ''} had been "
                                            f"{WHAT_IF_UPLIFT:.0%} higher", changed))  # fmt: skip
    results = []
    for key, description, changed in scenarios:
        try:
            total = float(np.sum(refit(changed)))
        except Exception:  # noqa: BLE001 - a scenario the model cannot fit is just left out
            logger.info("What-if scenario %s could not be fitted", key)
            continue
        change = total - base_total
        results.append({
            "scenario": key,
            "description": description,
            "forecast_total": _round(total),
            "change": _round(change),
            # To 0.1%, so the sentence below and the number shown next to it always agree.
            "change_pct": round(change / base_total, 3) if base_total else None,
        })  # fmt: skip
    return results


def what_if_summary(scenarios: list[dict[str, Any]]) -> str | None:
    """One sentence on what the forecast is most sensitive to."""
    measurable = [s for s in scenarios if s["change_pct"] is not None]
    if not measurable:
        return None
    strongest = max(measurable, key=lambda s: abs(s["change_pct"]))
    if abs(strongest["change_pct"]) < 0.005:
        return "Changing the recent history barely moves this forecast: it relies on the long-run pattern."
    direction = "higher" if strongest["change_pct"] > 0 else "lower"
    return (f"{strongest['description']}, the forecast total would be {abs(strongest['change_pct']):.1%} {direction}"
            " — the largest effect of the scenarios tested.")  # fmt: skip


# --- Anomaly contributors ------------------------------------------------------------------------------


def anomaly_contributors(period_index: int, total_gap: float, product_actual: dict[str, np.ndarray],
                         product_expected: dict[str, np.ndarray], categories: dict[str, str | None],
                         limit: int = 3) -> dict[str, Any] | None:  # fmt: skip
    """Products whose own actual-minus-expected moved the same way as the total, largest first."""
    if not product_actual or total_gap == 0:
        return None
    rows = []
    for name, actual in product_actual.items():
        gap = float(actual[period_index] - product_expected[name][period_index])
        if gap * total_gap > 0:
            rows.append((name, float(actual[period_index]), float(product_expected[name][period_index]), gap))
    rows.sort(key=lambda row: -abs(row[3]))
    top = rows[:limit]
    if not top:
        return {"contributors": [], "explained_share": 0.0}
    explained = sum(row[3] for row in top) / total_gap
    return {
        "contributors": [
            {"product": name, "category": categories.get(name), "actual": _round(actual), "expected": _round(expected),
             "difference": _round(gap), "share_of_gap": round(gap / total_gap, 4)}  # fmt: skip
            for name, actual, expected, gap in top
        ],
        # Shares can add to more than 100% when other products moved the opposite way.
        "explained_share": round(float(explained), 4),
    }


def contributors_sentence(contributors: dict[str, Any] | None, direction: str) -> str | None:
    if not contributors or not contributors["contributors"]:
        return None
    names = [item["product"] for item in contributors["contributors"]]
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    verb = "above" if direction == "spike" else "below"
    share = min(abs(contributors["explained_share"]), 9.99)
    return f"{listed} {'was' if len(names) == 1 else 'were'} furthest {verb} their usual level, accounting for {share:.0%} of the gap."


# --- Segment rules (global surrogate) ---------------------------------------------------------------

RFM_LABELS = {"recency": ("Recency", "days since last purchase"), "frequency": ("Frequency", "purchases"),
              "monetary": ("Spend", "")}  # fmt: skip


def _condition(feature: str, low: float | None, high: float | None) -> str:
    """A readable range. Recency and frequency are whole numbers: x <= 8.5 is "<= 8", x > 8.5 is ">= 9"."""
    label, unit = RFM_LABELS[feature]
    if feature == "monetary":
        if low is not None and high is not None:
            return f"{label} between {low:,.2f} and {high:,.2f}"
        return f"{label} ≤ {high:,.2f}" if high is not None else f"{label} > {low:,.2f}"
    smallest = math.floor(low) + 1 if low is not None else None
    largest = math.floor(high) if high is not None else None
    if smallest is not None and largest is not None:
        return f"{label} {smallest}–{largest} {unit}" if smallest != largest else f"{label} {smallest} {unit}"
    return f"{label} ≤ {largest} {unit}" if largest is not None else f"{label} ≥ {smallest} {unit}"


def segment_rules(rfm: pd.DataFrame, labels: np.ndarray, names: dict[int, str], features: Sequence[str], *,
                  max_depth: int = 3, random_state: int = 42) -> dict[str, Any]:  # fmt: skip
    """A shallow decision tree that reproduces the segments from raw RFM values, and how faithfully it does."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.tree import DecisionTreeClassifier

    columns = [name for name in features if name in RFM_LABELS]
    x = rfm[columns].to_numpy(dtype="float64")
    leaf = max(3, int(0.02 * len(rfm)))
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=leaf, random_state=random_state).fit(x, labels)
    fidelity = float((tree.predict(x) == labels).mean())
    cv_fidelity = None
    smallest = int(np.bincount(labels).min())
    if smallest >= 3:
        folds = StratifiedKFold(n_splits=min(5, smallest), shuffle=True, random_state=random_state)
        cv_fidelity = float(cross_val_score(
            DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=leaf, random_state=random_state),
            x, labels, cv=folds).mean())  # fmt: skip

    structure = tree.tree_
    rules: list[dict[str, Any]] = []

    def tidy(bounds: list[tuple[str, float, bool]]) -> list[str]:
        """Merge a path's splits into one range per feature: 'Frequency > 8' and '> 10' become '> 10'."""
        merged: dict[str, list[float | None]] = {}
        for feature, threshold, below in bounds:
            low, high = merged.setdefault(feature, [None, None])
            if below:
                merged[feature][1] = threshold if high is None else min(high, threshold)
            else:
                merged[feature][0] = threshold if low is None else max(low, threshold)
        return [_condition(feature, *merged[feature]) for feature in columns if feature in merged]

    def walk(node: int, conditions: list[tuple[str, float, bool]]) -> None:
        if structure.children_left[node] == structure.children_right[node]:  # a leaf
            counts = structure.value[node][0]
            cluster = int(tree.classes_[int(np.argmax(counts))])
            customers = int(structure.n_node_samples[node])
            purity = float(np.max(counts) / np.sum(counts)) if np.sum(counts) else 0.0
            rules.append({"segment": names.get(cluster, f"Segment {cluster}"), "cluster": cluster,
                          "conditions": tidy(conditions) or ["All customers"], "customers": customers,
                          "purity": round(purity, 4)})  # fmt: skip
            return
        feature = columns[int(structure.feature[node])]
        threshold = float(structure.threshold[node])
        walk(int(structure.children_left[node]), [*conditions, (feature, threshold, True)])
        walk(int(structure.children_right[node]), [*conditions, (feature, threshold, False)])

    walk(0, [])
    rules.sort(key=lambda rule: -rule["customers"])
    importance = {RFM_LABELS[name][0]: round(float(value), 4) for name, value in zip(columns, tree.feature_importances_, strict=True)}
    trust = "high" if fidelity >= 0.9 else "moderate" if fidelity >= 0.75 else "low"
    return {
        "available": True,
        "method": "global surrogate decision tree",
        "description": (
            f"A decision tree of depth {max_depth} was trained to give each customer the same segment as K-Means, "
            "using the raw recency, frequency and spend values, so the segments can be read as simple rules."
        ),
        "fidelity": round(fidelity, 4),
        "cv_fidelity": round(cv_fidelity, 4) if cv_fidelity is not None else None,
        "trust": trust,
        "trust_text": {
            "high": "The rules reproduce the segments closely.",
            "moderate": "The rules describe most customers' segments, but some customers near the boundaries differ.",
            "low": "The segments are not well described by a few simple rules; read the rules as a rough guide only.",
        }[trust],
        "rules": rules,
        "importance": importance,
    }


# --- Insight traces -------------------------------------------------------------------------------------


def insight_trace(text: str, cited: Sequence[dict[str, Any]], all_facts: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per sentence: which cited fact supports each figure and name in it."""
    from app.services import ai_grounding

    per_fact = [(fact, ai_grounding.build_scope([fact], all_facts)) for fact in cited]
    def date_source(mention: Any) -> str | None:
        for fact, scope in per_fact:
            for day in scope.dates:
                if day.month == mention.month and (mention.day is None or day.day == mention.day) and (
                    mention.year is None or day.year == mention.year
                ):
                    return fact["id"]
        return None

    sentences = []
    for sentence in ai_grounding._sentences(text):  # noqa: SLF001 - same sentence split the checker uses
        figures = []
        # Dates first (as dates, not as loose numbers), then the numbers left in the sentence.
        dates, _, rest = ai_grounding.extract_dates(sentence)
        for mention in dates:
            figures.append({"text": mention.text.strip(), "fact_id": date_source(mention)})
        for mention in ai_grounding.extract_numbers(rest):
            source = next((fact["id"] for fact, scope in per_fact
                           if ai_grounding._number_is_grounded(mention, scope.numbers, scope.dates)), None)  # noqa: SLF001 # fmt: skip
            figures.append({"text": mention.text, "fact_id": source})
        names = []
        lowered = sentence.casefold()
        for fact in cited:
            for entity in fact.get("entities") or ():
                if str(entity).casefold() in lowered and all(item["text"] != str(entity) for item in names):
                    names.append({"text": str(entity), "fact_id": fact["id"]})
        supported = all(item["fact_id"] for item in figures)
        sentences.append({
            "sentence": sentence,
            "figures": figures,
            "names": names,
            "status": "verified" if (figures or names) and supported else ("general" if supported else "unmatched"),
        })  # fmt: skip
    return sentences
