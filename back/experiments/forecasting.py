"""Forecasting benchmark: Bizlytics' automatic selector vs every single model and external baselines.

Protocol (rolling origin, Hyndman & Athanasopoulos FPP3 §5.10):
* series = overall daily revenue + the top-N products' daily revenue;
* origins = the last ``origins`` non-overlapping windows of ``horizon`` days;
* at each origin every method sees only the history before it and forecasts ``horizon`` days.

Methods
* ``auto`` — the production selector (``forecasting_service.run``), which itself holds out a
  final window and chooses among its candidates using only that origin's history;
* each production candidate forced on its own (mean, naive, seasonal naive, regression, ARIMA, RF, Prophet);
* external baselines: ETS (Holt-Winters), XGBoost and LightGBM on the same lag features, and the
  base paper's "weighted-average ensemble" (XGBoost + LightGBM [+ Prophet], weights = inverse
  validation MAE) — re-implemented here because the base paper publishes no code.

Outputs: per-forecast errors, a summary table, per-series ranks and significance tests
(Wilcoxon signed-rank on per-(series, origin) MAE; Diebold–Mariano with the Harvey–Leybourne–Newbold
correction on the pooled squared errors) of ``auto`` against every other method.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from app.services import feature_engineering_service as features
from app.services import forecasting_service as fc

from .common import daily_revenue, markdown_table, product_series, write_table

logger = logging.getLogger("experiments.forecasting")
Forecaster = Callable[[pd.Series, int], np.ndarray]


# --- External baselines ------------------------------------------------------------------------


def _lag_model_forecaster(make_model: Callable[[], Any]) -> Forecaster:
    """Recursive multi-step forecast with the production lag + calendar features."""

    def forecast(history: pd.Series, horizon: int) -> np.ndarray:
        values = history.to_numpy(dtype="float64")
        index = pd.DatetimeIndex(history.index)
        design, target = features.lag_training_matrix(values, index, "day")
        if len(target) < 20:
            raise ValueError("too little history for lag features")
        model = make_model().fit(design, target)
        series = list(values)
        out = []
        for step in range(1, horizon + 1):
            timestamp = index[-1] + pd.Timedelta(days=step)
            row = features.lag_feature_row(np.asarray(series), timestamp, "day")
            value = float(model.predict(np.asarray([row]))[0])
            out.append(value)
            series.append(value)
        return np.asarray(out)

    return forecast


def _xgboost() -> Forecaster:
    import xgboost

    return _lag_model_forecaster(
        lambda: xgboost.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8, random_state=42, n_jobs=1, verbosity=0)
    )


def _lightgbm() -> Forecaster:
    import lightgbm

    return _lag_model_forecaster(
        lambda: lightgbm.LGBMRegressor(n_estimators=300, num_leaves=15, learning_rate=0.05, min_child_samples=5,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42,
                                       n_jobs=1, verbose=-1)
    )


def _ets(history: pd.Series, horizon: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    values = history.to_numpy(dtype="float64")
    seasonal = "add" if len(values) >= 28 else None
    model = ExponentialSmoothing(values, trend="add", damped_trend=True, seasonal=seasonal,
                                 seasonal_periods=7 if seasonal else None, initialization_method="estimated")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(model.fit().forecast(horizon))


def _prophet_or_none() -> Forecaster | None:
    if not fc.prophet_installed():
        return None

    def forecast(history: pd.Series, horizon: int) -> np.ndarray:
        outcome = fc.run(fc.prepare(history), horizon=horizon, model="prophet")
        return np.asarray([point["value"] for point in outcome.result["forecast"]])

    return forecast


def _base_paper_ensemble(members: dict[str, Forecaster]) -> Forecaster:
    """Weighted average; each weight = 1 / MAE on the last ``horizon`` days of the history."""

    def forecast(history: pd.Series, horizon: int) -> np.ndarray:
        train, valid = history.iloc[:-horizon], history.to_numpy(dtype="float64")[-horizon:]
        predictions, weights = [], []
        for member in members.values():
            try:
                error = float(np.mean(np.abs(member(train, horizon) - valid)))
                predictions.append(member(history, horizon))
                weights.append(1.0 / max(error, 1e-9))
            except Exception:  # noqa: BLE001 - a member that cannot fit is left out
                continue
        if not predictions:
            raise ValueError("no ensemble member could be fitted")
        return np.average(np.vstack(predictions), axis=0, weights=np.asarray(weights))

    return forecast


def external_methods() -> dict[str, Forecaster]:
    methods: dict[str, Forecaster] = {"ets": _ets}
    members: dict[str, Forecaster] = {}
    for name, factory in (("xgboost", _xgboost), ("lightgbm", _lightgbm)):
        try:
            methods[name] = members[name] = factory()
        except ImportError:
            logger.warning("%s is not installed; pip install -r requirements-experiments.txt", name)
    prophet = _prophet_or_none()
    if prophet:
        members["prophet"] = prophet
    if members:
        methods["base_paper_ensemble"] = _base_paper_ensemble(members)
    return methods


def bizlytics_method(key: str) -> Forecaster:
    def forecast(history: pd.Series, horizon: int) -> np.ndarray:
        outcome = fc.run(fc.prepare(history), horizon=horizon, model=key)
        if outcome.result["frequency"] != "day":
            raise ValueError(f"series was aggregated to {outcome.result['frequency']}")
        return np.asarray([point["value"] for point in outcome.result["forecast"]], dtype="float64")

    return forecast


# --- Metrics and tests --------------------------------------------------------------------------


def seasonal_scale(history: np.ndarray, season: int = 7) -> float:
    """In-sample MAE of the seasonal naive method (the MASE denominator)."""
    if len(history) > season:
        diffs = np.abs(history[season:] - history[:-season])
    else:
        diffs = np.abs(np.diff(history))
    scale = float(np.mean(diffs)) if len(diffs) else np.nan
    return scale if scale > 0 else np.nan


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, horizon: int) -> tuple[float, float]:
    """DM test on squared errors with the HLN small-sample correction. Negative stat: method 1 better."""
    d = e1**2 - e2**2
    n = len(d)
    mean = d.mean()
    lags = range(1, horizon)
    gamma0 = np.mean((d - mean) ** 2)
    gammas = [np.mean((d[k:] - mean) * (d[:-k] - mean)) for k in lags if k < n]
    variance = (gamma0 + 2 * sum(gammas)) / n
    if variance <= 0:
        return float("nan"), float("nan")
    statistic = mean / np.sqrt(variance)
    correction = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic *= correction
    p_value = 2 * stats.t.sf(abs(statistic), df=n - 1)
    return float(statistic), float(p_value)


# --- Runner ----------------------------------------------------------------------------------------


def run(frame: pd.DataFrame, out: Path, *, horizon: int = 7, origins: int = 4, top_products: int = 10,
        include: list[str] | None = None) -> dict[str, pd.DataFrame]:
    series_map: dict[str, pd.Series] = {"overall": daily_revenue(frame)}
    series_map.update({f"product:{name}": values for name, values in product_series(frame, top_products).items()})

    methods: dict[str, Forecaster] = {"auto": bizlytics_method("auto")}
    methods.update({key: bizlytics_method(key) for key in fc.MODEL_KEYS if key != "prophet" or fc.prophet_installed()})
    methods.update(external_methods())
    if include:
        methods = {key: value for key, value in methods.items() if key in include}

    records: list[dict[str, Any]] = []
    for series_name, raw in series_map.items():
        # The same regular daily series every method sees (gaps filled with zero, as the app does).
        try:
            prepared = fc.prepare(raw)
        except features.InsufficientData as exc:
            logger.warning("Skipping %s: %s", series_name, exc)
            continue
        if prepared.frequency != "day":
            logger.warning("Skipping %s: too sparse for a daily forecast (%s)", series_name, prepared.frequency)
            continue
        series = prepared.values.astype("float64")
        n = len(series)
        for o in range(origins, 0, -1):
            cut = n - o * horizon
            if cut < 21:
                continue
            history, actual = series.iloc[:cut], series.to_numpy()[cut : cut + horizon]
            scale = seasonal_scale(history.to_numpy())
            for method, forecaster in methods.items():
                try:
                    predicted = np.maximum(np.asarray(forecaster(history, horizon), dtype="float64"), 0.0)
                    if predicted.shape != actual.shape or not np.isfinite(predicted).all():
                        raise ValueError("bad forecast shape")
                except Exception as exc:  # noqa: BLE001 - record why a method could not forecast here
                    records.append({"series": series_name, "origin": str(series.index[cut].date()), "method": method,
                                    "step": None, "actual": None, "predicted": None, "error": None,
                                    "scale": scale, "failed": str(exc)[:200]})
                    continue
                for step, (a, p) in enumerate(zip(actual, predicted, strict=True), start=1):
                    records.append({"series": series_name, "origin": str(series.index[cut].date()), "method": method,
                                    "step": step, "actual": float(a), "predicted": float(p), "error": float(p - a),
                                    "scale": scale, "failed": None})
        logger.info("forecasting: %s done", series_name)

    errors = write_table(records, out / "forecast_errors.csv")
    ok = errors[errors["failed"].isna()].copy()
    ok["abs"] = ok["error"].abs()
    ok["sq"] = ok["error"] ** 2
    ok["scaled"] = ok["abs"] / ok["scale"]
    ok["smape"] = 2 * ok["abs"] / (ok["actual"].abs() + ok["predicted"].abs()).replace(0, np.nan)

    per_window = ok.groupby(["series", "origin", "method"]).agg(mae=("abs", "mean"), rmse=("sq", lambda s: float(np.sqrt(s.mean()))),
                                                                mase=("scaled", "mean")).reset_index()
    windows_total = per_window.groupby(["series", "origin"]).size().shape[0]
    summary = (
        per_window.groupby("method")
        .agg(windows=("mae", "size"), MAE=("mae", "mean"), RMSE=("rmse", "mean"), MASE=("mase", "mean"))
        .reset_index()
    )
    summary["sMAPE"] = summary["method"].map(ok.groupby("method")["smape"].mean())
    summary["coverage"] = summary["windows"] / max(windows_total, 1)
    # Average rank of each method across (series, origin) windows, by MASE.
    per_window["rank"] = per_window.groupby(["series", "origin"])["mase"].rank()
    summary["mean_rank"] = summary["method"].map(per_window.groupby("method")["rank"].mean())
    summary = summary.sort_values("MASE").reset_index(drop=True)
    write_table(summary, out / "forecast_summary.csv")
    write_table(per_window, out / "forecast_per_window.csv")

    tests: list[dict[str, Any]] = []
    auto = per_window[per_window["method"] == "auto"].set_index(["series", "origin"])["mase"]
    pooled = ok.set_index(["series", "origin", "step", "method"])["error"].unstack("method")
    for method in summary["method"]:
        if method == "auto":
            continue
        other = per_window[per_window["method"] == method].set_index(["series", "origin"])["mase"]
        joined = pd.concat([auto, other], axis=1, keys=["auto", "other"]).dropna()
        row: dict[str, Any] = {"vs": method, "paired_windows": len(joined),
                               "auto_better_share": float((joined["auto"] < joined["other"]).mean()) if len(joined) else None}
        if len(joined) >= 6 and (joined["auto"] != joined["other"]).any():
            row["wilcoxon_p"] = float(stats.wilcoxon(joined["auto"], joined["other"]).pvalue)
        if {"auto", method} <= set(pooled.columns):
            pair = pooled[["auto", method]].dropna()
            if len(pair) > horizon:
                row["dm_stat"], row["dm_p"] = diebold_mariano(pair["auto"].to_numpy(), pair[method].to_numpy(), horizon)
        tests.append(row)
    tests_frame = write_table(tests, out / "forecast_significance.csv")

    selected = []
    for series_name, raw in series_map.items():
        try:
            outcome = fc.run(fc.prepare(raw))
        except Exception:  # noqa: BLE001
            continue
        selected.append({"series": series_name, "selected_model": outcome.model_key,
                         "holdout_mae": outcome.metrics["mae"], "holdout_rmse": outcome.metrics["rmse"],
                         "reason": outcome.selection_reason})
    write_table(selected, out / "forecast_selected_models.csv")

    (out / "forecast_summary.md").write_text(
        "## Forecasting benchmark\n\n" + markdown_table(summary) + "\n\n### auto vs others\n\n" + markdown_table(tests_frame),
        encoding="utf-8",
    )
    return {"summary": summary, "tests": tests_frame}
