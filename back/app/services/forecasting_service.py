"""Sales forecasting: test every model the data can support, keep the simplest good one.

Pipeline::

    prepared series -> horizon -> eligible models -> rolling-origin backtest
        -> select (lowest RMSE, simpler model on a near-tie) -> refit on all data
        -> forecast + prediction interval

Models (see ``MODELS``; adding one is one entry in that registry):

=================  ===============================================================
Historical mean    Benchmark: the average of the history.
Last value         Benchmark ("naive"): repeat the most recent period.
Seasonal naive     Benchmark: repeat the same period of the last cycle.
Linear regression  Linear trend + weekday / month effects (scikit-learn).
ARIMA              (S)ARIMA with the order chosen by the Hyndman-Khandakar
                   procedure (statsmodels).
Random forest      Lagged sales + calendar features, forecast step by step
                   (scikit-learn).
Prophet            Optional: only when the package is installed.
=================  ===============================================================

Principles:

* **No model is forced onto a series.** Each model declares the minimum training
  history it needs; below that it is listed as "not applicable" with the reason.
* **Models are judged on data they have not seen**, with a rolling forecasting
  origin, and the winner is the one with the lowest RMSE (Hyndman & Athanasopoulos,
  *Forecasting: Principles and Practice*, 3rd ed., section 5.10).
* **A simple valid model beats a complex one that is not clearly better**: among
  models within 5% of the best RMSE the simplest is chosen, and the benchmarks
  always compete, so a "smarter" model has to earn its place.
* **Not enough history means no forecast**, with a reason — never a guess.

Formulas for the benchmark prediction intervals are from FPP3 section 5.5; the
regression interval is the standard OLS prediction interval (FPP3 section 7.9 gives
the same expression with 1.96 in place of the t quantile).
"""

from __future__ import annotations

import importlib.util
import logging
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import kpss

from app.services import explainability_service as xai
from app.services import feature_engineering_service as features
from app.services import model_evaluation_service as evaluation
from app.services.feature_engineering_service import DAY, MONTH, PANDAS_FREQ, WEEK, InsufficientData, PreparedSeries, plural

logger = logging.getLogger("bizlytics.ml.forecasting")

NOT_ENOUGH_HISTORY = "There is not enough historical data to produce a reliable forecast."

# Periods with sales needed before any forecast is attempted (3 weeks of days, or a
# quarter of weeks, or a year of months).
MIN_PERIODS = {DAY: 21, WEEK: 12, MONTH: 12}
DEFAULT_HORIZON = {DAY: 7, WEEK: 4, MONTH: 3}
MAX_HORIZON = {DAY: 90, WEEK: 26, MONTH: 12}
# The horizon may not exceed a third of the history: the test window equals the
# horizon, and at least two thirds of the data must remain to train on.
HORIZON_SHARE = 3
# Only the most recent periods are used for fitting (keeps training fast and relevant).
MAX_HISTORY = {DAY: 730, WEEK: 260, MONTH: 120}
MAX_FOLDS = 3
# A simpler model within this share of the best RMSE is preferred.
PARSIMONY_TOLERANCE = 0.05
INTERVAL_LEVEL = 0.95
RANDOM_STATE = 42

# Box, Jenkins, Reinsel & Ljung, "Time Series Analysis" (5th ed., section 1.3.2): "If
# possible, at least 50 and preferably 100 observations or more should be used."
ARIMA_MIN_TRAIN = 50
ARIMA_MAX_SEASON = 12
ARIMA_MAX_ORDER = 3
ARIMA_MAX_FITS = 24
# statsmodels' default cap on optimiser iterations; raising it did not change any
# selected model in testing, only the time spent on fits that never converge.
ARIMA_MAXITER = 50
# A fitted AR or MA polynomial with a root closer than this to the unit circle is rejected.
ARIMA_MIN_ROOT = 1.01
# Seasonal differencing when the strength of seasonality reaches this value (FPP3 section 9.1).
SEASONAL_DIFFERENCE_STRENGTH = 0.64
KPSS_ALPHA = 0.05
# Trees need a reasonable number of training rows once the lag features are built.
FOREST_MIN_ROWS = 60
REGRESSION_MIN_TRAIN = 12
WEEKDAY_EFFECT_MIN_DAYS = 28
PROPHET_MIN_TRAIN = {DAY: 56, WEEK: 104, MONTH: 24}


@dataclass
class Forecast:
    mean: np.ndarray
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None


@dataclass
class FittedModel:
    name: str
    parameters: dict[str, Any]
    predict: Callable[[int], Forecast]
    notes: list[str] = field(default_factory=list)
    # Explainable AI: per-period attribution of the forecast (see explainability_service), if the model has one.
    explain: Callable[[int], dict[str, Any]] | None = None
    # Global view of what the model relies on (e.g. mean |SHAP| per input), if it has one.
    global_importance: Callable[[], list[dict[str, Any]]] | None = None


@dataclass(frozen=True)
class SeriesContext:
    frequency: str
    season_length: int


FitFn = Callable[[np.ndarray, pd.DatetimeIndex, SeriesContext, Any], FittedModel]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    model_type: str
    # Lower = simpler; used to break near-ties in favour of the simpler model.
    complexity: int
    description: str
    min_train: Callable[[SeriesContext], int]
    fit: FitFn
    # Choose hyper-parameters once, on training data only (e.g. the ARIMA order).
    specify: Callable[[np.ndarray, pd.DatetimeIndex, SeriesContext], Any] = lambda *_: None
    # A reason the model cannot run at all in this environment, if any.
    environment_reason: Callable[[], str | None] = lambda: None
    is_benchmark: bool = False


def _future_index(index: pd.DatetimeIndex, horizon: int, frequency: str) -> pd.DatetimeIndex:
    return pd.date_range(index[-1], periods=horizon + 1, freq=PANDAS_FREQ[frequency])[1:]


def _normal_interval(mean: np.ndarray, sigma_h: np.ndarray) -> Forecast:
    half = stats.norm.ppf(0.5 + INTERVAL_LEVEL / 2) * sigma_h
    return Forecast(mean, mean - half, mean + half)


# --- Benchmarks (FPP3 sections 5.2 and 5.5) ----------------------------------------------


def _residual_sigma(residuals: np.ndarray, observations: int, parameters: int, missing: int) -> float:
    """sigma = sqrt(sum(e^2) / (T - K - M)): K fitted parameters, M residuals that cannot be computed."""
    degrees = observations - parameters - missing
    return float(np.sqrt(np.sum(residuals**2) / degrees)) if degrees > 0 else 0.0


def fit_mean(train: np.ndarray, index: pd.DatetimeIndex, context: SeriesContext, spec: Any = None) -> FittedModel:
    count = len(train)
    level = float(np.mean(train))
    sigma = _residual_sigma(train - level, count, parameters=1, missing=0)

    def predict(horizon: int) -> Forecast:
        return _normal_interval(np.full(horizon, level), np.full(horizon, sigma * np.sqrt(1 + 1 / count)))

    def explain(horizon: int) -> dict[str, Any]:
        return xai.explain_constant(
            "Historical average", "Every period is forecast as the average of all past periods.",
            _future_index(index, horizon, context.frequency), np.full(horizon, level),
        )  # fmt: skip

    return FittedModel("Historical mean", {"mean": level, "residual_sd": sigma}, predict, explain=explain)


def fit_naive(train: np.ndarray, index: pd.DatetimeIndex, context: SeriesContext, spec: Any = None) -> FittedModel:
    count = len(train)
    last = float(train[-1])
    sigma = _residual_sigma(np.diff(train), count, parameters=0, missing=1)

    def predict(horizon: int) -> Forecast:
        steps = np.arange(1, horizon + 1)
        return _normal_interval(np.full(horizon, last), sigma * np.sqrt(steps))

    def explain(horizon: int) -> dict[str, Any]:
        return xai.explain_constant(
            "Last observed value", "Every period is forecast as the most recent period's sales.",
            _future_index(index, horizon, context.frequency), np.full(horizon, last),
        )  # fmt: skip

    return FittedModel("Last value (naive)", {"last_value": last, "residual_sd": sigma}, predict, explain=explain)


def fit_seasonal_naive(
    train: np.ndarray, index: pd.DatetimeIndex, context: SeriesContext, spec: Any = None
) -> FittedModel:
    count, m = len(train), context.season_length
    sigma = _residual_sigma(train[m:] - train[:-m], count, parameters=0, missing=m)
    last_cycle = train[-m:]

    def predict(horizon: int) -> Forecast:
        steps = np.arange(1, horizon + 1)
        mean = last_cycle[(steps - 1) % m]
        completed_cycles = (steps - 1) // m  # k in FPP3: whole seasons before the forecast period
        return _normal_interval(mean.astype("float64"), sigma * np.sqrt(completed_cycles + 1))

    def explain(horizon: int) -> dict[str, Any]:
        steps = np.arange(1, horizon + 1)
        label = ("Same weekday, previous week" if context.frequency == DAY and m == 7
                 else f"Same period, {plural(m, context.frequency)} earlier")  # fmt: skip
        return xai.explain_constant(
            label, f"Every period is forecast as the sales of the same point in the last {plural(m, context.frequency)}.",
            _future_index(index, horizon, context.frequency), last_cycle[(steps - 1) % m].astype("float64"),
        )  # fmt: skip

    return FittedModel(
        f"Seasonal naive (repeats the last {plural(m, context.frequency)})",
        {"season_length": m, "residual_sd": sigma},
        predict,
        explain=explain,
    )


# --- Linear regression: trend + calendar effects ------------------------------------------


def specify_regression(train: np.ndarray, index: pd.DatetimeIndex, context: SeriesContext) -> dict[str, bool]:
    """Which calendar effects the history is long enough to estimate."""
    span_days = (index[-1] - index[0]).days + 1
    return {
        # Four full weeks give every weekday at least four observations.
        "weekday": context.frequency == DAY and len(train) >= WEEKDAY_EFFECT_MIN_DAYS,
        # Month effects need every month to appear at least twice.
        "month": span_days >= 730,
    }


def fit_regression(
    train: np.ndarray, index: pd.DatetimeIndex, context: SeriesContext, spec: dict[str, bool] | None = None
) -> FittedModel:
    spec = spec or specify_regression(train, index, context)
    origin = index[0]
    design, names = features.trend_seasonal_design(index, origin, context.frequency, **spec)
    model = LinearRegression().fit(design, train)

    count, parameter_count = len(train), design.shape[1] + 1
    residuals = train - model.predict(design)
    degrees = count - parameter_count
    sigma = float(np.sqrt(np.sum(residuals**2) / degrees)) if degrees > 0 else 0.0
    with_intercept = np.column_stack([np.ones(count), design])
    xtx_inverse = np.linalg.pinv(with_intercept.T @ with_intercept)

    def predict(horizon: int) -> Forecast:
        future = _future_index(index, horizon, context.frequency)
        future_design, _ = features.trend_seasonal_design(future, origin, context.frequency, **spec)
        mean = model.predict(future_design)
        if degrees <= 0:
            return Forecast(mean)
        rows = np.column_stack([np.ones(horizon), future_design])
        # Var(forecast error) = sigma^2 * (1 + x0' (X'X)^-1 x0)
        leverage = np.einsum("ij,jk,ik->i", rows, xtx_inverse, rows)
        half = stats.t.ppf(0.5 + INTERVAL_LEVEL / 2, degrees) * sigma * np.sqrt(1 + leverage)
        return Forecast(mean, mean - half, mean + half)

    def explain(horizon: int) -> dict[str, Any]:
        future = _future_index(index, horizon, context.frequency)
        future_design, _ = features.trend_seasonal_design(future, origin, context.frequency, **spec)
        return xai.explain_linear(model, future_design, names, future, context.frequency)

    effects = [label for flag, label in ((spec["weekday"], "day-of-week"), (spec["month"], "month")) if flag]
    return FittedModel(
        f"Linear regression (trend{''.join(f' + {effect}' for effect in effects)})",
        {
            "features": names,
            "trend_per_period": float(model.coef_[0]),
            "intercept": float(model.intercept_),
            "residual_sd": sigma,
            "r_squared": float(model.score(design, train)),
        },
        predict,
        ["The interval assumes independent, normally distributed errors; sales errors are often correlated, "
         "so it may be too narrow."],
        explain=explain,
    )


# --- ARIMA: Hyndman-Khandakar order selection (FPP3 section 9.7) --------------------------


@dataclass(frozen=True)
class ArimaSpec:
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    # statsmodels trend: "c" constant (d + D = 0), "t" drift (d + D = 1), "n" none.
    trend: str
    aicc: float
    models_tried: int
    seasonal_strength: float | None

    @property
    def name(self) -> str:
        p, d, q = self.order
        big_p, big_d, big_q, m = self.seasonal_order
        seasonal = f"({big_p},{big_d},{big_q})[{m}]" if (big_p, big_d, big_q) != (0, 0, 0) else ""
        suffix = {"c": " with constant", "t": " with drift", "n": ""}[self.trend]
        return f"ARIMA({p},{d},{q}){seasonal}{suffix}"


def _kpss_rejects_stationarity(values: np.ndarray) -> bool:
    """KPSS test (null: level-stationary) at 5%, with the lag rule used by FPP3: trunc(4 (n/100)^0.25)."""
    if len(values) < 12 or np.ptp(values) == 0:
        return False
    lags = min(int(4 * (len(values) / 100) ** 0.25), len(values) - 1)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the p-value table only covers 0.01-0.10
            result = kpss(values, regression="c", nlags=lags, result_object=True)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return False
    return bool(np.isfinite(result.pvalue) and result.pvalue < KPSS_ALPHA)


def differencing_orders(values: np.ndarray, season_length: int) -> tuple[int, int, float | None]:
    """(d, D, seasonal strength): D from the strength of seasonality, then d from repeated KPSS tests.

    A seasonal difference is taken when F_S >= 0.64; ordinary differences (at most 2)
    are then added while the KPSS test rejects stationarity.
    """
    strength = features.seasonal_strength(values, season_length) if 2 <= season_length <= ARIMA_MAX_SEASON else None
    seasonal_d = 1 if strength is not None and strength >= SEASONAL_DIFFERENCE_STRENGTH else 0
    working = values[season_length:] - values[:-season_length] if seasonal_d else values
    d = 0
    while d < 2 and _kpss_rejects_stationarity(working):
        working = np.diff(working)
        d += 1
    return d, seasonal_d, strength


def _fit_arima(values: np.ndarray, order: tuple[int, int, int], seasonal: tuple[int, int, int, int], trend: str) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence is checked explicitly below
        return ARIMA(values, order=order, seasonal_order=seasonal, trend=trend).fit(
            method_kwargs={"maxiter": ARIMA_MAXITER}
        )


def _converged(result: Any) -> bool:
    details = getattr(result, "mle_retvals", None)
    return True if not details else bool(details.get("converged", True))


def _smallest_root(polynomial: np.ndarray) -> float:
    """Smallest modulus among the roots of 1 + c1 z + c2 z^2 + ... (infinite if there are none)."""
    coefficients = np.trim_zeros(np.asarray(polynomial, dtype="float64"), "b")
    if len(coefficients) < 2:
        return np.inf
    return float(np.min(np.abs(np.polynomial.polynomial.polyroots(coefficients))))


def near_unit_root(result: Any, season_length: int) -> bool:
    """True when a fitted model sits on the edge of being non-stationary or non-invertible.

    Hyndman & Khandakar reject such fits (roots within 0.01 of the unit circle): they
    usually mean AR and MA terms that almost cancel each other, which buys a slightly
    better likelihood with parameters that describe nothing. The check covers the
    non-seasonal AR and MA polynomials and the seasonal AR polynomial.

    The seasonal MA term is deliberately exempt. After seasonal differencing, a
    seasonal MA coefficient close to -1 is what a stable repeating pattern looks
    like (the model then forecasts with fixed seasonal effects), and rejecting it
    would leave ARIMA unable to model the most common kind of retail seasonality.
    """
    seasonal_ar = np.asarray(result.polynomial_seasonal_ar, dtype="float64")
    if season_length >= 2:
        seasonal_ar = seasonal_ar[::season_length]  # as a polynomial in z = B^m
    roots = (_smallest_root(result.polynomial_ar), _smallest_root(result.polynomial_ma), _smallest_root(seasonal_ar))
    return min(roots) < ARIMA_MIN_ROOT


def specify_arima(train: np.ndarray, index: pd.DatetimeIndex, context: SeriesContext) -> ArimaSpec:
    """Stepwise search for the (p,d,q)(P,D,Q)[m] with the lowest AICc.

    Follows Hyndman & Khandakar (2008) as described in FPP3 section 9.7: fix d and D,
    start from four models, then repeatedly try the neighbours of the best model
    (p, q, P, Q changed by one; constant switched on/off) until none improves the
    AICc. Orders are limited to p, q <= 3 and P, Q <= 1 to keep the search quick.
    A fit is only considered if its optimiser converged and it is not on the edge of
    non-stationarity or non-invertibility (see ``near_unit_root``).
    """
    m = context.season_length
    seasonal_allowed = 2 <= m <= ARIMA_MAX_SEASON and len(train) > 2 * m
    d, seasonal_d, strength = differencing_orders(train, m if seasonal_allowed else 1)
    max_seasonal = 1 if seasonal_allowed else 0
    constant_allowed = d + seasonal_d <= 1
    constant_trend = "c" if d + seasonal_d == 0 else "t"

    Candidate = tuple[int, int, int, int, bool]
    scores: dict[Candidate, float] = {}

    def score(candidate: Candidate) -> float:
        if candidate in scores:
            return scores[candidate]
        if len(scores) >= ARIMA_MAX_FITS:
            return np.inf
        p, q, big_p, big_q, constant = candidate
        try:
            result = _fit_arima(
                train,
                (p, d, q),
                (big_p, seasonal_d, big_q, m if seasonal_allowed else 0),
                constant_trend if constant else "n",
            )
            usable = _converged(result) and np.isfinite(result.aicc) and not near_unit_root(result, m)
            value = float(result.aicc) if usable else np.inf
        except Exception:  # noqa: BLE001 - an unfittable candidate is simply not chosen
            value = np.inf
        scores[candidate] = value
        return value

    start: list[Candidate] = [
        (0, 0, 0, 0, constant_allowed),
        (2, 2, max_seasonal, max_seasonal, constant_allowed),
        (1, 0, max_seasonal, 0, constant_allowed),
        (0, 1, 0, max_seasonal, constant_allowed),
    ]
    if constant_allowed:
        start.append((0, 0, 0, 0, False))
    best = min(start, key=score)

    improved = True
    while improved and len(scores) < ARIMA_MAX_FITS:
        improved = False
        p, q, big_p, big_q, constant = best
        neighbours: list[Candidate] = []
        for dp, dq in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
            neighbours.append((p + dp, q + dq, big_p, big_q, constant))
        for d_big_p, d_big_q in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
            neighbours.append((p, q, big_p + d_big_p, big_q + d_big_q, constant))
        if constant_allowed:
            neighbours.append((p, q, big_p, big_q, not constant))
        for candidate in neighbours:
            cp, cq, c_big_p, c_big_q, _ = candidate
            if not (0 <= cp <= ARIMA_MAX_ORDER and 0 <= cq <= ARIMA_MAX_ORDER):
                continue
            if not (0 <= c_big_p <= max_seasonal and 0 <= c_big_q <= max_seasonal):
                continue
            if score(candidate) < score(best):
                best, improved = candidate, True

    if not np.isfinite(score(best)):
        raise RuntimeError("No ARIMA model could be estimated for this series.")
    p, q, big_p, big_q, constant = best
    return ArimaSpec(
        order=(p, d, q),
        seasonal_order=(big_p, seasonal_d, big_q, m if seasonal_allowed else 0),
        trend=constant_trend if constant else "n",
        aicc=score(best),
        models_tried=len(scores),
        seasonal_strength=strength,
    )


def fit_arima(
    train: np.ndarray, index: pd.DatetimeIndex, context: SeriesContext, spec: ArimaSpec | None = None
) -> FittedModel:
    spec = spec or specify_arima(train, index, context)
    result = _fit_arima(train, spec.order, spec.seasonal_order, spec.trend)

    def predict(horizon: int) -> Forecast:
        forecast = result.get_forecast(steps=horizon)
        interval = np.asarray(forecast.conf_int(alpha=1 - INTERVAL_LEVEL))
        return Forecast(np.asarray(forecast.predicted_mean, dtype="float64"), interval[:, 0], interval[:, 1])

    notes = [] if _converged(result) else ["The ARIMA estimation did not fully converge; treat this forecast with caution."]
    return FittedModel(
        spec.name,
        {
            "order": list(spec.order),
            "seasonal_order": list(spec.seasonal_order),
            "trend": spec.trend,
            "aicc": float(result.aicc) if np.isfinite(result.aicc) else None,
            "models_tried": spec.models_tried,
            "seasonal_strength": spec.seasonal_strength,
            "coefficients": {
                name: float(value) for name, value in zip(result.param_names, np.asarray(result.params), strict=True)
            },
        },
        predict,
        notes,
    )


# --- Random forest on lagged sales ---------------------------------------------------------


def fit_forest(train: np.ndarray, index: pd.DatetimeIndex, context: SeriesContext, spec: Any = None) -> FittedModel:
    frequency = context.frequency
    design, target = features.lag_training_matrix(train, index, frequency)
    # Feature subsampling of p/3 and a minimum leaf size of 5 are the regression
    # defaults recommended by Hastie, Tibshirani & Friedman (ESL, section 15.3).
    model = RandomForestRegressor(
        n_estimators=200, max_features=1 / 3, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=1
    ).fit(design, target)
    names = features.lag_feature_names(frequency)

    def recursive_rows(horizon: int) -> tuple[np.ndarray, np.ndarray]:
        # Recursive strategy: each forecast becomes an input for the next period.
        history = list(train)
        rows, predictions = [], []
        for timestamp in _future_index(index, horizon, frequency):
            row = features.lag_feature_row(np.asarray(history), timestamp, frequency)
            value = float(model.predict(np.asarray([row]))[0])
            rows.append(row)
            predictions.append(value)
            history.append(value)
        return np.asarray(rows, dtype="float64"), np.asarray(predictions)

    def predict(horizon: int) -> Forecast:
        return Forecast(recursive_rows(horizon)[1])

    shap_cache: dict[str, Any] = {}

    def explain(horizon: int) -> dict[str, Any]:
        rows, _ = recursive_rows(horizon)
        explanation, importance = xai.explain_forest(
            model, rows, names, _future_index(index, horizon, frequency), frequency, design
        )
        shap_cache["importance"] = importance
        return explanation

    def global_importance() -> list[dict[str, Any]]:
        if "importance" not in shap_cache:
            explain(1)
        return shap_cache["importance"]

    importance = sorted(zip(names, model.feature_importances_, strict=True), key=lambda item: -item[1])
    return FittedModel(
        "Random forest (lagged sales + calendar)",
        {
            "trees": 200,
            "max_features": "1/3",
            "min_samples_leaf": 5,
            "training_rows": int(len(target)),
            "features": names,
            # Impurity-based importance (biased towards many-valued inputs); the SHAP view is in the explanation.
            "top_features": [{"feature": name, "importance": round(float(value), 4)} for name, value in importance[:5]],
        },
        predict,
        ["Random forests give no prediction interval, and cannot forecast beyond the range of sales seen in training."],
        explain=explain,
        global_importance=global_importance,
    )


# --- Prophet (optional dependency) ---------------------------------------------------------


def prophet_installed() -> bool:
    return importlib.util.find_spec("prophet") is not None


def _prophet_environment_reason() -> str | None:
    return None if prophet_installed() else "Prophet is not installed on this server."


def fit_prophet(train: np.ndarray, index: pd.DatetimeIndex, context: SeriesContext, spec: Any = None) -> FittedModel:
    # Prophet logs every optimiser run at INFO, and an ERROR at import when plotly (which
    # we do not use) is missing; neither belongs in the server log.
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
    logging.getLogger("prophet.plot").setLevel(logging.CRITICAL)
    from prophet import Prophet  # imported lazily: optional and slow to load
    model = Prophet(
        interval_width=INTERVAL_LEVEL,
        daily_seasonality=False,
        # "auto": weekly needs two weeks of daily data, yearly needs two years.
        weekly_seasonality="auto" if context.frequency == DAY else False,
        yearly_seasonality="auto",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(pd.DataFrame({"ds": index, "y": train}))

    def predict(horizon: int) -> Forecast:
        future = model.make_future_dataframe(periods=horizon, freq=PANDAS_FREQ[context.frequency], include_history=False)
        # Prophet samples its intervals from numpy's global generator; seed it for
        # repeatable results and put the previous state back afterwards.
        state = np.random.get_state()
        np.random.seed(RANDOM_STATE)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                output = model.predict(future)
        finally:
            np.random.set_state(state)
        return Forecast(
            output["yhat"].to_numpy(dtype="float64"),
            output["yhat_lower"].to_numpy(dtype="float64"),
            output["yhat_upper"].to_numpy(dtype="float64"),
        )

    return FittedModel(
        "Prophet (trend + seasonality)",
        {"seasonalities": sorted(model.seasonalities), "changepoints": int(len(model.changepoints))},
        predict,
        ["Prophet's interval covers trend and noise uncertainty only; its documentation says not to expect exact coverage."],
    )


# --- Registry ---------------------------------------------------------------------------------

MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("mean", "Historical mean", "benchmark", 0, "The average of the history.",
              lambda context: 3, fit_mean, is_benchmark=True),
    ModelSpec("naive", "Last value (naive)", "benchmark", 0, "Repeats the most recent period.",
              lambda context: 3, fit_naive, is_benchmark=True),
    ModelSpec("seasonal_naive", "Seasonal naive", "benchmark", 0, "Repeats the same period of the last cycle.",
              lambda context: 2 * context.season_length, fit_seasonal_naive, is_benchmark=True),
    ModelSpec("linear_regression", "Linear regression", "regression", 1,
              "A straight-line trend plus weekday and month effects.",
              lambda context: REGRESSION_MIN_TRAIN, fit_regression, specify_regression),
    ModelSpec("arima", "ARIMA", "time_series", 2,
              "Models how each period depends on recent periods and recent forecast errors.",
              lambda context: ARIMA_MIN_TRAIN, fit_arima, specify_arima),
    ModelSpec("random_forest", "Random forest", "ensemble", 3,
              "An ensemble of decision trees on lagged sales and calendar features.",
              lambda context: FOREST_MIN_ROWS + features.lag_warmup(context.frequency), fit_forest),
    ModelSpec("prophet", "Prophet", "additive", 3, "An additive trend and seasonality model.",
              lambda context: PROPHET_MIN_TRAIN[context.frequency], fit_prophet,
              environment_reason=_prophet_environment_reason),
)  # fmt: skip
MODEL_KEYS = tuple(model.key for model in MODELS)


def available_models() -> tuple[ModelSpec, ...]:
    """The models this server can run.

    A model whose optional package isn't installed (Prophet) is left out of the plan and the
    comparison entirely: listing it as "not installed" tells a business nothing it can act on.
    Models that only lack enough history stay listed, with the reason, since more data unlocks them.
    """
    return tuple(spec for spec in MODELS if spec.environment_reason() is None)


def without_unavailable_models(result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Drop "not applicable" rows for models this server can't run from a saved forecast.

    Forecasts saved before such models were left out still list them. A model that was actually
    evaluated or chosen (installed at the time) is kept, so a saved result never loses its own model.
    """
    if not result or not isinstance(result.get("candidates"), list):
        return result
    available = {spec.key for spec in available_models()}
    kept = [c for c in result["candidates"] if c.get("key") in available or c.get("status") != "not_applicable"]
    return result if len(kept) == len(result["candidates"]) else {**result, "candidates": kept}
SEASONAL_BENCHMARK, PLAIN_BENCHMARK = "seasonal_naive", "naive"


# --- Planning -------------------------------------------------------------------------------


def prepare(daily: pd.Series) -> PreparedSeries:
    """The regular series to forecast; raises ``InsufficientData`` when history is too short."""
    return features.prepare_series(daily, MIN_PERIODS)


def horizon_for(prepared: PreparedSeries, requested: int | None) -> tuple[int, str | None]:
    """The horizon to use, and a note when the request had to be shortened."""
    frequency = prepared.frequency
    limit = max(1, min(MAX_HORIZON[frequency], prepared.observations // HORIZON_SHARE))
    if requested is None:
        return min(DEFAULT_HORIZON[frequency], limit), None
    if requested > limit:
        return limit, (
            f"The forecast was limited to {plural(limit, frequency)}: with {plural(prepared.observations, frequency)} "
            "of history, a longer forecast could not be tested reliably."
        )
    return requested, None


def _why_not(model: ModelSpec, context: SeriesContext, training: int) -> str | None:
    """Why ``model`` cannot be used with ``training`` periods of history, or None if it can."""
    environment = model.environment_reason()
    if environment:
        return environment
    needed = model.min_train(context)
    if training < needed:
        return (
            f"Needs at least {plural(needed, context.frequency)} of history to train on; "
            f"{training} {'is' if training == 1 else 'are'} available after holding out the test period."
        )
    return None


def plan(prepared: PreparedSeries, horizon: int | None = None) -> list[dict[str, Any]]:
    """Which models this series can support (no fitting) — used by capability detection."""
    steps, _ = horizon_for(prepared, horizon)
    context = SeriesContext(prepared.frequency, prepared.season_length)
    training = min(prepared.observations, MAX_HISTORY[prepared.frequency]) - steps
    return [
        {
            "key": model.key,
            "label": model.label,
            "type": model.model_type,
            "description": model.description,
            "applicable": (reason := _why_not(model, context, training)) is None,
            "reason": reason,
        }
        for model in available_models()
    ]


# --- Running --------------------------------------------------------------------------------


@dataclass
class ForecastOutcome:
    model_key: str
    model_name: str
    model_type: str
    selection_reason: str
    parameters: dict[str, Any]
    metrics: dict[str, Any]
    result: dict[str, Any]


def _floor_at_zero(forecast: Forecast) -> Forecast:
    return Forecast(
        np.maximum(forecast.mean, 0.0),
        None if forecast.lower is None else np.maximum(forecast.lower, 0.0),
        None if forecast.upper is None else np.maximum(forecast.upper, 0.0),
    )


def _choose_folds(observations: int, horizon: int, minimums: dict[str, int]) -> tuple[list[evaluation.Fold], set[str]]:
    """As many test windows (up to 3) as possible without shrinking the set of usable models."""

    def usable(folds: int) -> set[str]:
        return {key for key, minimum in minimums.items() if observations - folds * horizon >= minimum}

    widest = usable(1)
    if not widest:
        return [], widest
    for folds in range(MAX_FOLDS, 0, -1):
        if usable(folds) == widest:
            return evaluation.rolling_origin_folds(observations, horizon, folds), widest
    return evaluation.rolling_origin_folds(observations, horizon, 1), widest


def _constant_outcome(prepared: PreparedSeries, horizon: int, notes: list[str]) -> ForecastOutcome:
    """Every period sold the same amount: the only honest forecast is that amount."""
    level = float(prepared.array[-1])
    future = prepared.future_index(horizon)
    return ForecastOutcome(
        model_key="naive",
        model_name="Last value (constant series)",
        model_type="benchmark",
        selection_reason="Sales were identical in every period, so the forecast repeats that value. "
        "No other model can learn anything from a series that never changes.",
        parameters={"last_value": level},
        metrics={"mae": 0.0, "rmse": 0.0, "mape": None, "mape_unavailable_reason": None, "wape": None,
                 "mase": None, "observations": 0, "interval_coverage": None},  # fmt: skip
        result={
            "frequency": prepared.frequency,
            "horizon": horizon,
            "interval_level": None,
            "history": _history_points(prepared.values),
            "forecast": [
                {"period": day.date().isoformat(), "value": round(level, 2), "lower": None, "upper": None}
                for day in future
            ],
            "total_forecast": round(level * horizon, 2),
            "previous_total": round(level * horizon, 2),
            "series": {**prepared.describe(), "outliers": 0, "seasonal_strength": None},
            "evaluation": None,
            "candidates": [],
            "explanation": {
                "attribution": xai.explain_constant(
                    "Constant sales level", "Sales never changed, so every period is forecast at that level.",
                    future, np.full(horizon, level),
                ),  # fmt: skip
                "global_importance": [], "what_if": [], "what_if_summary": None, "what_if_method": None,
            },
            "notes": [*notes, "Sales were identical in every period."],
        },
    )


def _history_points(values: pd.Series) -> list[dict[str, Any]]:
    return [
        {"period": timestamp.date().isoformat(), "value": round(float(value), 2)}
        for timestamp, value in values.items()
    ]


def run(prepared: PreparedSeries, *, horizon: int | None = None, model: str = "auto") -> ForecastOutcome:
    """Backtest the eligible models, pick one, refit it on all the data and forecast.

    ``model`` is "auto" or a key from ``MODEL_KEYS`` to force one model (it must still
    be applicable to this series). Raises ``InsufficientData`` when no forecast can
    honestly be made.
    """
    if model != "auto" and model not in MODEL_KEYS:
        raise ValueError(f"Unknown model: {model}")
    forced = next((spec for spec in MODELS if spec.key == model), None)
    if forced is not None and (missing := forced.environment_reason()):
        raise InsufficientData(f"{forced.label} cannot be used. {missing}")
    frequency = prepared.frequency
    context = SeriesContext(frequency, prepared.season_length)
    steps, horizon_note = horizon_for(prepared, horizon)
    notes = list(prepared.notes)
    if horizon_note:
        notes.append(horizon_note)

    series = prepared.values
    if len(series) > MAX_HISTORY[frequency]:
        series = series.iloc[-MAX_HISTORY[frequency] :]
        notes.append(f"Models were trained on the most recent {plural(len(series), frequency)}.")
    values = series.to_numpy(dtype="float64")
    index = pd.DatetimeIndex(series.index)

    if np.ptp(values) == 0:
        return _constant_outcome(prepared, steps, notes)

    non_negative = bool(values.min() >= 0)
    minimums = {spec.key: spec.min_train(context) for spec in available_models()}
    # A final window of ``steps`` periods is held out and never used to choose the model,
    # so the accuracy reported for the chosen model is not biased by the selection itself.
    # Only when the history is too short for that does selection fall back to all of it.
    holdout = steps
    folds, usable = _choose_folds(len(values) - holdout, steps, minimums)
    if not usable:
        holdout = 0
        folds, usable = _choose_folds(len(values), steps, minimums)
        if usable:
            notes.append(
                "The history was too short to keep a final test period aside, so the accuracy shown was measured on "
                "the same periods used to choose the model and may be optimistic."
            )
    if not usable:
        raise InsufficientData(f"{NOT_ENOUGH_HISTORY} Too little history remains after holding out a test period.")
    training = folds[0].train_end
    selection_values = values[: len(values) - holdout]

    def forecast_with(spec: ModelSpec, hyper: Any, train: np.ndarray, horizon_: int) -> Forecast:
        fitted = spec.fit(train, index[: len(train)], context, hyper)
        forecast = fitted.predict(horizon_)
        return _floor_at_zero(forecast) if non_negative else forecast

    candidates: list[dict[str, Any]] = []
    hypers: dict[str, Any] = {}
    for spec in available_models():
        entry: dict[str, Any] = {
            "key": spec.key, "label": spec.label, "type": spec.model_type, "status": "not_applicable",
            "reason": None, "mae": None, "rmse": None, "mape": None, "wape": None, "mase": None,
            "interval_coverage": None,
        }  # fmt: skip
        candidates.append(entry)
        if spec.key not in usable:
            # Judged against the most history a model could have had: one test window held out.
            entry["reason"] = _why_not(spec, context, len(values) - holdout - steps)
            continue
        try:
            hyper = spec.specify(values[:training], index[:training], context)

            def scorer(train: np.ndarray, horizon_: int, spec: ModelSpec = spec, hyper: Any = hyper) -> Any:
                forecast = forecast_with(spec, hyper, train, horizon_)
                return forecast.mean, forecast.lower, forecast.upper

            selection = evaluation.backtest(selection_values, folds, scorer, season_length=context.season_length)
            # The untouched final window: trained on everything before it, scored once.
            final = (
                evaluation.backtest(
                    values, [evaluation.Fold(len(values) - holdout, len(values))], scorer,
                    season_length=context.season_length,
                )
                if holdout
                else selection
            )
        except Exception:  # noqa: BLE001 - one model failing must not sink the forecast
            logger.exception("Forecast candidate %s failed", spec.key)
            entry.update(status="failed", reason="This model could not be fitted to this series.")
            continue
        hypers[spec.key] = hyper
        entry.update(
            status="evaluated",
            **{name: final.metrics[name] for name in ("mae", "rmse", "mape", "wape", "mase")},
            interval_coverage=final.coverage,
            mape_unavailable_reason=final.metrics["mape_unavailable_reason"],
            observations=final.metrics["observations"],
            selection_rmse=selection.metrics["rmse"],
            selection_mae=selection.metrics["mae"],
            selection_observations=selection.metrics["observations"],
        )

    evaluated = [entry for entry in candidates if entry["status"] == "evaluated"]
    if not evaluated:
        raise InsufficientData(f"{NOT_ENOUGH_HISTORY} None of the forecasting models could be fitted to this series.")
    specs = {spec.key: spec for spec in MODELS}
    # Models are chosen on the selection windows only; the final window just reports.
    best = min(evaluated, key=lambda entry: entry["selection_rmse"])

    if model == "auto":
        close = [
            entry for entry in evaluated
            if entry["selection_rmse"] <= best["selection_rmse"] * (1 + PARSIMONY_TOLERANCE)
        ]  # fmt: skip
        chosen = min(close, key=lambda entry: (specs[entry["key"]].complexity, entry["selection_rmse"]))
    else:
        chosen = next((entry for entry in evaluated if entry["key"] == model), None)
        if chosen is None:
            blocked = next(entry for entry in candidates if entry["key"] == model)
            raise InsufficientData(f"{specs[model].label} cannot be used for this series. {blocked['reason']}")
    chosen["status"] = "selected"
    chosen_spec = specs[chosen["key"]]

    benchmark = next(
        (entry for key in (SEASONAL_BENCHMARK, PLAIN_BENCHMARK) for entry in evaluated if entry["key"] == key), None
    )
    improvement = (
        evaluation.improvement_over(benchmark["rmse"], chosen["rmse"])
        if benchmark and benchmark["key"] != chosen["key"]
        else None
    )
    tested = plural(len(folds) * steps, frequency)
    if holdout:
        tested += " before a final test period"
    if model != "auto":
        reason = f"You chose {chosen_spec.label}. It was tested on {tested} of history, which it had not seen."
    elif chosen is best:
        reason = (
            f"{chosen_spec.label} had the lowest error (RMSE) of the {len(evaluated)} models tested on {tested} "
            "of history, which none of them had seen."
        )
    else:
        reason = (
            f"{chosen_spec.label} was within {PARSIMONY_TOLERANCE:.0%} of the most accurate model "
            f"({specs[best['key']].label}) when tested on {tested} of history, and is simpler, so it was preferred."
        )
    if holdout:
        reason += (
            f" The accuracy shown was then measured on the final {plural(holdout, frequency)}, "
            "which played no part in choosing the model."
        )
    if model == "auto" and chosen_spec.is_benchmark and len(evaluated) > sum(specs[e["key"]].is_benchmark for e in evaluated):
        reason += " More complex models did not forecast this series better."
    elif model == "auto" and all(specs[entry["key"]].is_benchmark for entry in evaluated):
        reason += " The history is too short for regression, ARIMA or tree models, so only simple methods were compared."
    if improvement is not None and improvement > 0:
        reason += f" Its error was {improvement:.0%} lower than the {benchmark['label'].lower()} benchmark."

    fitted = chosen_spec.fit(values, index, context, hypers[chosen["key"]])
    forecast = fitted.predict(steps)
    if non_negative:
        clipped = _floor_at_zero(forecast)
        if np.any(forecast.mean < 0) or (forecast.lower is not None and np.any(forecast.lower < 0)):
            notes.append("Forecast values and interval bounds were floored at zero, because sales here are never negative.")
        forecast = clipped
    if not np.isfinite(forecast.mean).all():
        raise InsufficientData(f"{NOT_ENOUGH_HISTORY} The selected model did not produce a usable forecast.")
    notes.extend(fitted.notes)

    profile = features.deviations(prepared.array, frequency)
    outliers = int(np.sum(np.abs(profile.z) > features.ROBUST_Z_THRESHOLD))
    explanation = _explanation(
        fitted, chosen_spec, hypers[chosen["key"]], values, index, context, steps, forecast, profile, non_negative
    )
    if outliers:
        notes.append(
            f"{plural(outliers, frequency)} had unusual sales (see Anomaly Detection); "
            f"{'it was' if outliers == 1 else 'they were'} kept in the training data."
        )

    has_interval = forecast.lower is not None and forecast.upper is not None
    future = prepared.future_index(steps)
    metrics = {
        name: chosen[name]
        for name in ("mae", "rmse", "mape", "mape_unavailable_reason", "wape", "mase", "observations", "interval_coverage")
    }
    return ForecastOutcome(
        model_key=chosen_spec.key,
        model_name=fitted.name,
        model_type=chosen_spec.model_type,
        selection_reason=reason,
        parameters=fitted.parameters,
        metrics=metrics,
        result={
            "frequency": frequency,
            "horizon": steps,
            "interval_level": INTERVAL_LEVEL if has_interval else None,
            "history": _history_points(series),
            "forecast": [
                {
                    "period": timestamp.date().isoformat(),
                    "value": round(float(forecast.mean[i]), 2),
                    "lower": round(float(forecast.lower[i]), 2) if has_interval else None,
                    "upper": round(float(forecast.upper[i]), 2) if has_interval else None,
                }
                for i, timestamp in enumerate(future)
            ],
            "total_forecast": round(float(np.sum(forecast.mean)), 2),
            # The same number of most recent periods, for a like-for-like comparison.
            "previous_total": round(float(np.sum(values[-steps:])), 2),
            "series": {
                **prepared.describe(),
                "outliers": outliers,
                "seasonal_strength": features.seasonal_strength(values, context.season_length),
            },
            "evaluation": {
                "scheme": "rolling_origin_with_holdout" if holdout else "rolling_origin",
                "folds": len(folds),
                "test_size": steps,
                "test_periods": len(folds) * steps,
                "holdout_periods": holdout,
                "training_periods": training,
                "selection_metric": "rmse",
                "benchmark": (
                    {"key": benchmark["key"], "label": benchmark["label"], "mae": benchmark["mae"],
                     "rmse": benchmark["rmse"], "improvement": improvement}
                    if benchmark else None
                ),  # fmt: skip
            },
            "candidates": candidates,
            "explanation": explanation,
            "notes": notes,
        },
    )


NO_ATTRIBUTION = {
    "arima": "ARIMA combines past sales and past forecast errors through its fitted coefficients, so a forecast has "
             "no exact split into named parts. The what-if analysis shows what it responds to instead.",
    "prophet": "Prophet's per-period split is not reported here. The what-if analysis shows what it responds to instead.",
}  # fmt: skip


def _explanation(fitted: FittedModel, spec: ModelSpec, hyper: Any, values: np.ndarray, index: pd.DatetimeIndex,
                 context: SeriesContext, steps: int, forecast: Forecast, profile: features.Deviations,
                 non_negative: bool) -> dict[str, Any]:  # fmt: skip
    """Explainable AI for the chosen forecast: attribution, global reliance and what-if analysis."""
    attribution: dict[str, Any]
    try:
        attribution = fitted.explain(steps) if fitted.explain else xai.unavailable(
            NO_ATTRIBUTION.get(spec.key, "This model has no per-period breakdown.")
        )
        if attribution.get("available") and non_negative and np.any(forecast.mean <= 0):
            attribution["note"] = " ".join(filter(None, [attribution.get("note"),
                "Forecasts below zero were shown as zero; the parts explain the model's value before that."]))  # fmt: skip
    except Exception:  # noqa: BLE001 - an explanation failing must never lose the forecast
        logger.exception("Forecast attribution failed for %s", spec.key)
        attribution = xai.unavailable("The breakdown could not be computed for this forecast.")
    try:
        importance = fitted.global_importance() if fitted.global_importance else []
    except Exception:  # noqa: BLE001
        logger.exception("Global importance failed for %s", spec.key)
        importance = []

    def refit(changed: np.ndarray) -> np.ndarray:
        mean = spec.fit(changed, index, context, hyper).predict(steps).mean
        return np.maximum(mean, 0.0) if non_negative else mean

    scenarios = xai.what_if(
        values, refit, expected=profile.expected, z=profile.z, threshold=features.ROBUST_Z_THRESHOLD,
        season_length=context.season_length, base_total=float(np.sum(forecast.mean)), frequency=context.frequency,
    )  # fmt: skip
    return {
        "attribution": attribution,
        "global_importance": importance,
        "what_if": scenarios,
        "what_if_summary": xai.what_if_summary(scenarios),
        "what_if_method": "The selected model was re-fitted on each changed history (occlusion analysis), "
                          "so these are the model's own responses, not estimates.",
    }
