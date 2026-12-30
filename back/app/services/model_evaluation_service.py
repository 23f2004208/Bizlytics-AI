"""Evaluation metrics and validation schemes shared by the ML services.

Everything here is a pure function of arrays, so each metric can be checked against
hand-computed values in the tests.

Rules that keep the numbers honest:

* A metric whose mathematical assumptions are violated is returned as ``None`` with
  a reason, never as a misleading number. MAPE divides by the actual value, so it is
  undefined when any actual is zero and meaningless when actuals are negative.
* Forecasts are always scored on data the model has not seen: a rolling forecasting
  origin (time-series cross-validation), never a random split, because shuffling a
  time series lets the model train on the future.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import silhouette_score

# Above this many rows the silhouette is estimated on a random sample (it is O(n^2)).
SILHOUETTE_SAMPLE_SIZE = 5_000

MAPE_ZERO_REASON = "MAPE is not shown because sales were zero in part of the test period (division by zero)."
MAPE_NEGATIVE_REASON = (
    "MAPE is not shown because net sales were zero or negative in part of the test period, "
    "where percentage errors are not meaningful."
)


def _arrays(actual: Sequence[float], predicted: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(actual, dtype="float64")
    p = np.asarray(predicted, dtype="float64")
    if a.shape != p.shape or a.ndim != 1:
        raise ValueError("actual and predicted must be one-dimensional arrays of the same length.")
    if a.size == 0:
        raise ValueError("At least one observation is needed to compute a metric.")
    if not (np.isfinite(a).all() and np.isfinite(p).all()):
        raise ValueError("actual and predicted must be finite numbers.")
    return a, p


def mean_absolute_error(actual: Sequence[float], predicted: Sequence[float]) -> float:
    a, p = _arrays(actual, predicted)
    return float(np.mean(np.abs(a - p)))


def root_mean_squared_error(actual: Sequence[float], predicted: Sequence[float]) -> float:
    a, p = _arrays(actual, predicted)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mean_absolute_percentage_error(actual: Sequence[float], predicted: Sequence[float]) -> tuple[float | None, str | None]:
    """MAPE as a ratio (0.12 = 12%), or ``(None, reason)`` when it is not defined."""
    a, p = _arrays(actual, predicted)
    if np.any(a < 0):
        return None, MAPE_NEGATIVE_REASON
    if np.any(a == 0):
        return None, MAPE_ZERO_REASON
    return float(np.mean(np.abs(a - p) / a)), None


def weighted_absolute_percentage_error(actual: Sequence[float], predicted: Sequence[float]) -> float | None:
    """WAPE = sum|error| / sum|actual|: total error as a share of total sales.

    Unlike MAPE it stays defined when individual periods are zero, as long as the
    test period has some sales in total.
    """
    a, p = _arrays(actual, predicted)
    total = float(np.sum(np.abs(a)))
    return float(np.sum(np.abs(a - p)) / total) if total > 0 else None


def naive_scale(train: Sequence[float], season_length: int = 1) -> float | None:
    """In-sample MAE of the (seasonal) naive method: the denominator of MASE.

    ``mean(|y_t - y_{t-m}|)`` over the training data (Hyndman & Koehler, 2006). None
    when the training data is too short or perfectly repeats, which leaves no scale
    to compare against.
    """
    values = np.asarray(train, dtype="float64")
    m = season_length if season_length >= 1 and values.size > season_length else 1
    if values.size <= m:
        return None
    scale = float(np.mean(np.abs(values[m:] - values[:-m])))
    return scale if scale > 0 else None


def forecast_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, Any]:
    mape, mape_reason = mean_absolute_percentage_error(actual, predicted)
    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": root_mean_squared_error(actual, predicted),
        "mape": mape,
        "mape_unavailable_reason": mape_reason,
        "wape": weighted_absolute_percentage_error(actual, predicted),
        "observations": int(np.asarray(actual).size),
    }


def interval_coverage(actual: Sequence[float], lower: Sequence[float], upper: Sequence[float]) -> float:
    """Share of held-out actuals that fell inside the model's prediction interval."""
    a = np.asarray(actual, dtype="float64")
    return float(np.mean((a >= np.asarray(lower, dtype="float64")) & (a <= np.asarray(upper, dtype="float64"))))


# --- Rolling forecasting origin ---------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    """Train on ``values[:train_end]``, test on ``values[train_end:test_end]``."""

    train_end: int
    test_end: int

    @property
    def test_size(self) -> int:
        return self.test_end - self.train_end


def rolling_origin_folds(n: int, test_size: int, folds: int) -> list[Fold]:
    """The last ``folds`` consecutive, non-overlapping test windows, oldest first.

    Each fold trains on everything before its window, so later folds train on more
    data — the "rolling forecasting origin" scheme for time series.
    """
    if test_size < 1 or folds < 1:
        raise ValueError("test_size and folds must be at least 1.")
    if n - folds * test_size < 1:
        raise ValueError("Not enough observations for the requested folds.")
    return [Fold(n - (folds - i) * test_size, n - (folds - i - 1) * test_size) for i in range(folds)]


ForecastFn = Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray | None, np.ndarray | None]]


@dataclass
class BacktestResult:
    metrics: dict[str, Any]
    actual: np.ndarray
    predicted: np.ndarray
    # Share of test actuals inside the prediction interval; None if the model has none.
    coverage: float | None


def backtest(
    values: np.ndarray, folds: Sequence[Fold], forecast: ForecastFn, *, season_length: int = 1
) -> BacktestResult:
    """Score ``forecast(train, horizon) -> (mean, lower, upper)`` over every fold.

    Errors from all folds are pooled before averaging, so each held-out period counts
    equally. MASE scales every fold's errors by that fold's own training data.
    """
    actual_parts, predicted_parts, lower_parts, upper_parts, scaled_parts = [], [], [], [], []
    has_interval = True
    for fold in folds:
        train = values[: fold.train_end]
        mean, lower, upper = forecast(train, fold.test_size)
        mean = np.asarray(mean, dtype="float64")
        if mean.shape != (fold.test_size,) or not np.isfinite(mean).all():
            raise ValueError("The model did not return a finite forecast for every test period.")
        actual = values[fold.train_end : fold.test_end]
        actual_parts.append(actual)
        predicted_parts.append(mean)
        scale = naive_scale(train, season_length)
        scaled_parts.append(np.abs(actual - mean) / scale if scale is not None else None)
        if lower is None or upper is None:
            has_interval = False
        else:
            lower_parts.append(np.asarray(lower, dtype="float64"))
            upper_parts.append(np.asarray(upper, dtype="float64"))
    actual = np.concatenate(actual_parts)
    predicted = np.concatenate(predicted_parts)
    coverage = (
        interval_coverage(actual, np.concatenate(lower_parts), np.concatenate(upper_parts)) if has_interval else None
    )
    metrics = forecast_metrics(actual, predicted)
    metrics["mase"] = (
        float(np.mean(np.concatenate(scaled_parts))) if all(part is not None for part in scaled_parts) else None
    )
    return BacktestResult(metrics, actual, predicted, coverage)


def improvement_over(baseline_error: float, model_error: float) -> float | None:
    """Relative error reduction versus a baseline (0.25 = 25% lower error); None if undefined."""
    if baseline_error <= 0:
        return None
    return float(1 - model_error / baseline_error)


# --- Clustering ---------------------------------------------------------------------------

# Interpretation of the best average silhouette width (the "silhouette coefficient"):
# 0.71-1.00 strong, 0.51-0.70 reasonable, 0.26-0.50 weak ("could be artificial"),
# <= 0.25 no substantial structure. From Struyf, Hubert & Rousseeuw (1997), J. Stat.
# Software 1(4), Table 2, describing Kaufman & Rousseeuw's "Finding Groups in Data"
# (1990). The authors call it a subjective guide, so the UI shows the score as well.
SILHOUETTE_BANDS: tuple[tuple[float, str, str], ...] = (
    (0.70, "strong", "A strong structure was found: the groups are clearly separated."),
    (0.50, "reasonable", "A reasonable structure was found: the groups are distinct, with some overlap."),
    (0.25, "weak", "The structure is weak: the groups overlap noticeably and could partly be artificial."),
)
NO_STRUCTURE = ("none", "No substantial structure was found: customers do not fall into clearly distinct groups.")


def silhouette(features: np.ndarray, labels: np.ndarray, *, random_state: int = 42) -> float:
    """Mean silhouette coefficient in [-1, 1]; sampled above ``SILHOUETTE_SAMPLE_SIZE`` rows."""
    sample = SILHOUETTE_SAMPLE_SIZE if len(features) > SILHOUETTE_SAMPLE_SIZE else None
    return float(silhouette_score(features, labels, sample_size=sample, random_state=random_state))


def silhouette_interpretation(score: float) -> tuple[str, str]:
    """('strong' | 'reasonable' | 'weak' | 'none', plain-language description)."""
    for threshold, key, text in SILHOUETTE_BANDS:
        if score > threshold:
            return key, text
    return NO_STRUCTURE
