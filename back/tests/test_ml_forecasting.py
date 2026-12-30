"""Forecasting: each model against an independent oracle, then selection and edge cases."""

from __future__ import annotations

import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA

from app.services import feature_engineering_service as features
from app.services import forecasting_service as forecasting
from app.services.feature_engineering_service import DAY, WEEK, InsufficientData
from app.services.forecasting_service import Forecast, FittedModel, ModelSpec, SeriesContext
from tests.ml_data import START, daily_sales, daily_values, series_from

Z95 = stats.norm.ppf(0.975)
DAILY = SeriesContext(DAY, 7)
# No seasonal period short enough for seasonal ARIMA: keeps ARIMA tests quick.
NON_SEASONAL = SeriesContext(WEEK, 52)


def index_for(count: int, frequency: str = DAY) -> pd.DatetimeIndex:
    return pd.date_range(START, periods=count, freq=features.PANDAS_FREQ[frequency])


def only(monkeypatch, *keys: str) -> None:
    """Limit the model registry (the slow models are exercised in their own tests)."""
    monkeypatch.setattr(forecasting, "MODELS", tuple(spec for spec in forecasting.MODELS if spec.key in keys))


SIMPLE = ("mean", "naive", "seasonal_naive", "linear_regression")


class TestBenchmarksMatchTheTextbookFormulas:
    """FPP3 section 5.5: sigma_h for the mean, naive and seasonal naive methods."""

    TRAIN = np.array([10.0, 12.0, 11.0, 15.0, 14.0, 18.0, 17.0, 20.0])

    def test_mean(self):
        fitted = forecasting.fit_mean(self.TRAIN, index_for(8), DAILY)
        forecast = fitted.predict(3)
        count, level = 8, self.TRAIN.mean()
        sigma = np.sqrt(np.sum((self.TRAIN - level) ** 2) / (count - 1))
        sigma_h = sigma * np.sqrt(1 + 1 / count)
        assert forecast.mean.tolist() == pytest.approx([level] * 3)
        assert forecast.lower.tolist() == pytest.approx([level - Z95 * sigma_h] * 3)
        assert forecast.upper.tolist() == pytest.approx([level + Z95 * sigma_h] * 3)

    def test_naive_interval_widens_with_the_square_root_of_the_horizon(self):
        forecast = forecasting.fit_naive(self.TRAIN, index_for(8), DAILY).predict(4)
        differences = np.diff(self.TRAIN)  # 2, -1, 4, -1, 4, -1, 3
        sigma = np.sqrt(np.sum(differences**2) / (8 - 1))
        assert forecast.mean.tolist() == [20.0] * 4
        for step in range(1, 5):
            assert forecast.upper[step - 1] == pytest.approx(20.0 + Z95 * sigma * np.sqrt(step))
            assert forecast.lower[step - 1] == pytest.approx(20.0 - Z95 * sigma * np.sqrt(step))

    def test_seasonal_naive_repeats_the_last_cycle(self):
        context = SeriesContext(DAY, 4)
        forecast = forecasting.fit_seasonal_naive(self.TRAIN, index_for(8), context).predict(6)
        assert forecast.mean.tolist() == [14.0, 18.0, 17.0, 20.0, 14.0, 18.0]
        seasonal_differences = self.TRAIN[4:] - self.TRAIN[:4]  # 4, 6, 6, 5
        sigma = np.sqrt(np.sum(seasonal_differences**2) / (8 - 4))
        # k = whole seasons completed before the forecast period: 0 for h = 1..4, 1 for h = 5..6.
        expected_half = [Z95 * sigma * np.sqrt(k + 1) for k in (0, 0, 0, 0, 1, 1)]
        assert (forecast.upper - forecast.mean).tolist() == pytest.approx(expected_half)


class TestLinearRegression:
    def test_recovers_a_noise_free_trend_and_weekday_effect(self):
        effect = np.array([0.0, 4.0, -3.0, 6.0, 1.0, 9.0, -8.0])
        t = np.arange(56)
        values = 200 + 1.5 * t + effect[t % 7]
        fitted = forecasting.fit_regression(values, index_for(56), DAILY)
        assert fitted.name == "Linear regression (trend + day-of-week)"
        assert fitted.parameters["trend_per_period"] == pytest.approx(1.5)
        future = np.arange(56, 63)
        assert fitted.predict(7).mean.tolist() == pytest.approx((200 + 1.5 * future + effect[future % 7]).tolist())

    def test_prediction_interval_equals_statsmodels_ols(self):
        """Oracle: statsmodels' OLS prediction interval for new observations."""
        values = daily_values(70, trend=1.2, seed=11)
        index = index_for(70)
        ours = forecasting.fit_regression(values, index, DAILY).predict(7)

        design, _ = features.trend_seasonal_design(index, index[0], DAY, weekday=True, month=False)
        future = pd.date_range(index[-1], periods=8, freq="D")[1:]
        future_design, _ = features.trend_seasonal_design(future, index[0], DAY, weekday=True, month=False)
        reference = sm.OLS(values, sm.add_constant(design)).fit()
        frame = reference.get_prediction(sm.add_constant(future_design, has_constant="add")).summary_frame(alpha=0.05)

        assert ours.mean.tolist() == pytest.approx(frame["mean"].tolist())
        assert ours.lower.tolist() == pytest.approx(frame["obs_ci_lower"].tolist())
        assert ours.upper.tolist() == pytest.approx(frame["obs_ci_upper"].tolist())

    def test_calendar_effects_need_enough_history(self):
        short = forecasting.specify_regression(np.zeros(20), index_for(20), DAILY)
        month_long = forecasting.specify_regression(np.zeros(28), index_for(28), DAILY)
        two_years = forecasting.specify_regression(np.zeros(730), index_for(730), DAILY)
        assert short == {"weekday": False, "month": False}
        assert month_long == {"weekday": True, "month": False}
        assert two_years == {"weekday": True, "month": True}
        assert forecasting.fit_regression(np.arange(20.0), index_for(20), DAILY).name == "Linear regression (trend)"


class TestArima:
    def test_differencing_follows_the_data(self):
        rng = np.random.default_rng(21)
        white_noise = 100 + rng.normal(0, 5, 300)
        random_walk = 100 + np.cumsum(rng.normal(0, 5, 300))
        assert forecasting.differencing_orders(white_noise, 1)[:2] == (0, 0)
        assert forecasting.differencing_orders(random_walk, 1)[:2] == (1, 0)

    def test_a_strong_weekly_pattern_gets_a_seasonal_difference(self):
        d, seasonal_d, strength = forecasting.differencing_orders(daily_values(140, seed=22), 7)
        assert seasonal_d == 1 and strength >= forecasting.SEASONAL_DIFFERENCE_STRENGTH
        assert forecasting.differencing_orders(daily_values(140, weekly=False, seed=22), 7)[1] == 0

    def test_order_search_finds_autoregressive_structure(self):
        rng = np.random.default_rng(23)
        values = np.empty(400)
        values[0] = 0.0
        for t in range(1, 400):
            values[t] = 0.7 * values[t - 1] + rng.normal()
        values += 50
        spec = forecasting.specify_arima(values, index_for(400, WEEK), NON_SEASONAL)
        p, d, q = spec.order
        assert d == 0 and p >= 1
        assert spec.seasonal_order == (0, 0, 0, 0)
        assert spec.trend == "c"  # a stationary series around a non-zero mean needs a constant
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            white_noise_model = ARIMA(values, order=(0, 0, 0), trend="c").fit()
        assert spec.aicc < white_noise_model.aicc - 100
        assert 1 < spec.models_tried <= forecasting.ARIMA_MAX_FITS

    def test_forecast_and_interval_come_straight_from_the_fitted_model(self):
        rng = np.random.default_rng(24)
        values = 100 + np.cumsum(rng.normal(0.5, 2, 200))
        spec = forecasting.ArimaSpec((1, 1, 0), (0, 0, 0, 0), "t", 0.0, 1, None)
        ours = forecasting.fit_arima(values, index_for(200, WEEK), NON_SEASONAL, spec)
        forecast = ours.predict(5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = ARIMA(values, order=(1, 1, 0), trend="t").fit(method_kwargs={"maxiter": forecasting.ARIMA_MAXITER})
        expected = reference.get_forecast(steps=5)
        assert ours.name == "ARIMA(1,1,0) with drift"
        assert forecast.mean.tolist() == pytest.approx(np.asarray(expected.predicted_mean).tolist())
        assert forecast.lower.tolist() == pytest.approx(np.asarray(expected.conf_int(alpha=0.05))[:, 0].tolist())
        # Uncertainty grows with the horizon, and a positive drift carries the forecast upward.
        width = forecast.upper - forecast.lower
        assert np.all(np.diff(width) > 0) and np.all(np.diff(forecast.mean) > 0)

    def test_seasonal_model_is_chosen_for_weekly_data_and_follows_the_week(self):
        values = daily_values(140, seed=25)
        spec = forecasting.specify_arima(values, index_for(140), DAILY)
        assert spec.seasonal_order[1] == 1 and spec.seasonal_order[3] == 7
        forecast = forecasting.fit_arima(values, index_for(140), DAILY, spec).predict(7)
        # 140 days from a Monday: the next seven are Mon..Sun, and Sunday is the quiet day.
        assert int(np.argmin(forecast.mean)) == 6 and int(np.argmax(forecast.mean)) == 5

    def test_fits_on_the_edge_of_the_unit_circle_are_rejected(self):
        """Near-cancelling AR/MA terms show up as a root within 0.01 of the unit circle."""

        class Fit:
            def __init__(self, ar, ma, seasonal_ar):
                self.polynomial_ar, self.polynomial_ma, self.polynomial_seasonal_ar = ar, ma, seasonal_ar

        no_seasonal_ar = [1.0] + [0.0] * 7
        assert not forecasting.near_unit_root(Fit([1.0, -0.5], [1.0, 0.4], no_seasonal_ar), 7)  # roots at 2 and 2.5
        assert forecasting.near_unit_root(Fit([1.0, -0.5], [1.0, -0.995], no_seasonal_ar), 7)  # MA root at 1.005
        assert forecasting.near_unit_root(Fit([1.0, -0.999], [1.0], no_seasonal_ar), 7)  # AR root at 1.001
        assert forecasting.near_unit_root(Fit([1.0], [1.0], [1.0] + [0.0] * 6 + [-0.995]), 7)  # seasonal AR
        assert not forecasting.near_unit_root(Fit([1.0], [1.0], [1.0] + [0.0] * 6 + [-0.5]), 7)
        assert not forecasting.near_unit_root(Fit([1.0], [1.0], [1.0]), 1)  # white noise: no roots at all

    def test_arima_names(self):
        assert forecasting.ArimaSpec((2, 0, 1), (0, 0, 0, 0), "c", 0, 1, None).name == "ARIMA(2,0,1) with constant"
        assert forecasting.ArimaSpec((0, 1, 1), (0, 1, 1, 7), "n", 0, 1, None).name == "ARIMA(0,1,1)(0,1,1)[7]"


class TestRandomForest:
    def test_forecasts_step_by_step_within_the_training_range(self):
        values = daily_values(150, seed=31)
        fitted = forecasting.fit_forest(values, index_for(150), DAILY)
        forecast = fitted.predict(14)
        assert forecast.lower is None and forecast.upper is None
        assert np.isfinite(forecast.mean).all()
        assert values.min() <= forecast.mean.min() and forecast.mean.max() <= values.max()
        assert fitted.parameters["training_rows"] == 150 - features.lag_warmup(DAY)
        # It has learned the week: Sundays are forecast lower than Saturdays.
        assert forecast.mean[6] < forecast.mean[5] and forecast.mean[13] < forecast.mean[12]

    def test_is_reproducible(self):
        values = daily_values(120, seed=32)
        first = forecasting.fit_forest(values, index_for(120), DAILY).predict(7).mean
        second = forecasting.fit_forest(values, index_for(120), DAILY).predict(7).mean
        assert first.tolist() == second.tolist()


@pytest.mark.skipif(not forecasting.prophet_installed(), reason="Prophet is an optional dependency")
class TestProphet:
    def test_forecast_with_interval(self, monkeypatch):
        only(monkeypatch, "seasonal_naive", "prophet")
        outcome = forecasting.run(forecasting.prepare(daily_sales(98, seed=41)), model="prophet")
        assert outcome.model_key == "prophet"
        points = outcome.result["forecast"]
        assert len(points) == 7 and all(p["lower"] <= p["value"] <= p["upper"] for p in points)
        assert min(points, key=lambda p: p["value"])["period"] == (START + timedelta(days=98 + 6)).isoformat()


class TestPlan:
    def test_short_history_only_supports_simple_models(self):
        plan = {m["key"]: m for m in forecasting.plan(forecasting.prepare(daily_sales(30)))}
        assert [key for key in ("mean", "naive", "seasonal_naive", "linear_regression") if plan[key]["applicable"]] == [
            "mean", "naive", "seasonal_naive", "linear_regression"
        ]  # fmt: skip
        assert plan["arima"]["applicable"] is False
        assert plan["arima"]["reason"] == (
            "Needs at least 50 days of history to train on; 23 are available after holding out the test period."
        )
        assert plan["random_forest"]["applicable"] is False

    def test_long_history_supports_every_installed_model(self):
        plan = {m["key"]: m for m in forecasting.plan(forecasting.prepare(daily_sales(200)))}
        assert plan["arima"]["applicable"] and plan["random_forest"]["applicable"]
        if forecasting.prophet_installed():
            assert plan["prophet"]["applicable"]
        else:
            assert "prophet" not in plan

    def test_a_model_that_is_not_installed_is_left_out(self, monkeypatch):
        """Not something the business can act on, so it isn't offered or compared at all."""
        monkeypatch.setattr(forecasting, "prophet_installed", lambda: False)
        prepared = forecasting.prepare(daily_sales(200))
        assert "prophet" not in {m["key"] for m in forecasting.plan(prepared)}
        only(monkeypatch, "seasonal_naive", "prophet")
        outcome = forecasting.run(prepared)
        assert [c["key"] for c in outcome.result["candidates"]] == ["seasonal_naive"]
        with pytest.raises(forecasting.InsufficientData, match="Prophet is not installed on this server"):
            forecasting.run(prepared, model="prophet")

    def test_saved_forecasts_drop_rows_for_models_that_are_not_installed(self, monkeypatch):
        monkeypatch.setattr(forecasting, "prophet_installed", lambda: False)
        saved = {"candidates": [
            {"key": "naive", "status": "selected"},
            {"key": "prophet", "status": "not_applicable", "reason": "Prophet is not installed on this server."},
        ]}  # fmt: skip
        assert [c["key"] for c in forecasting.without_unavailable_models(saved)["candidates"]] == ["naive"]
        # A model that was evaluated or chosen when it was installed keeps its row.
        chosen = {"candidates": [{"key": "prophet", "status": "selected"}]}
        assert forecasting.without_unavailable_models(chosen) == chosen


class TestRun:
    def test_small_dataset_gets_no_forecast(self):
        with pytest.raises(InsufficientData) as error:
            forecasting.prepare(daily_sales(15))
        assert "at least 21 days" in error.value.reason

    def test_valid_forecast(self, monkeypatch):
        only(monkeypatch, *SIMPLE)
        prepared = forecasting.prepare(daily_sales(45, seed=51))
        outcome = forecasting.run(prepared)
        result = outcome.result

        assert result["frequency"] == DAY and result["horizon"] == 7
        assert [p["period"] for p in result["forecast"]] == [(START + timedelta(days=45 + i)).isoformat() for i in range(7)]
        assert len(result["history"]) == 45
        assert all(p["lower"] <= p["value"] <= p["upper"] for p in result["forecast"])
        assert result["interval_level"] == 0.95
        assert result["total_forecast"] == pytest.approx(sum(p["value"] for p in result["forecast"]), abs=0.05)
        assert outcome.model_key in SIMPLE and outcome.selection_reason
        statuses = {c["key"]: c["status"] for c in result["candidates"]}
        assert list(statuses.values()).count("selected") == 1 and statuses[outcome.model_key] == "selected"

    def test_metrics_are_those_of_the_selected_model_on_unseen_data(self, monkeypatch):
        """Recompute the seasonal-naive backtest by hand: selection folds, then the untouched final window."""
        only(monkeypatch, "seasonal_naive")
        values = daily_values(45, seed=52)
        outcome = forecasting.run(forecasting.prepare(series_from(values)))
        evaluation = outcome.result["evaluation"]
        assert (evaluation["folds"], evaluation["test_size"], evaluation["scheme"]) == (3, 7, "rolling_origin_with_holdout")
        assert evaluation["holdout_periods"] == 7

        # Selection windows end where the held-out final week begins (day 38).
        selection = []
        for train_end in (17, 24, 31):
            selection.extend(values[train_end : train_end + 7] - values[train_end - 7 : train_end])
        selection = np.array(selection)
        chosen = next(c for c in outcome.result["candidates"] if c["status"] == "selected")
        assert chosen["selection_rmse"] == pytest.approx(np.sqrt(np.mean(selection**2)))

        # Reported accuracy: only the final week, which played no part in the choice.
        errors = values[38:45] - values[31:38]
        assert outcome.metrics["mae"] == pytest.approx(np.mean(np.abs(errors)))
        assert outcome.metrics["rmse"] == pytest.approx(np.sqrt(np.mean(errors**2)))
        assert outcome.metrics["mape"] == pytest.approx(np.mean(np.abs(errors) / values[38:45]))
        assert outcome.metrics["observations"] == 7
        assert 0 <= outcome.metrics["interval_coverage"] <= 1
        assert "played no part in choosing the model" in outcome.selection_reason

    def test_short_history_falls_back_to_selection_windows_with_a_warning(self, monkeypatch):
        only(monkeypatch, "seasonal_naive")  # needs 14 days of training: none left after a held-out week
        outcome = forecasting.run(forecasting.prepare(series_from(daily_values(21, seed=56))))
        assert outcome.result["evaluation"]["holdout_periods"] == 0
        assert any("may be optimistic" in note for note in outcome.result["notes"])

    def test_weekly_data_is_forecast_with_its_weekly_pattern(self, monkeypatch):
        only(monkeypatch, *SIMPLE)
        outcome = forecasting.run(forecasting.prepare(daily_sales(63, seed=53)))
        errors = {c["key"]: c["selection_rmse"] for c in outcome.result["candidates"]}
        assert errors["seasonal_naive"] < errors["naive"] and errors["seasonal_naive"] < errors["mean"]
        assert outcome.model_key in ("seasonal_naive", "linear_regression")
        values = [p["value"] for p in outcome.result["forecast"]]
        assert values.index(min(values)) == 6  # 63 days from a Monday: the 7th forecast day is a Sunday

    def test_a_patternless_series_gets_the_simplest_model(self, monkeypatch):
        only(monkeypatch, *SIMPLE)
        outcome = forecasting.run(forecasting.prepare(daily_sales(90, weekly=False, seed=54)))
        assert outcome.model_key == "mean"

    def test_a_trending_series_gets_a_trend_model(self, monkeypatch):
        only(monkeypatch, *SIMPLE)
        outcome = forecasting.run(forecasting.prepare(daily_sales(90, trend=6.0, weekly=False, seed=55)))
        assert outcome.model_key == "linear_regression"
        assert outcome.parameters["trend_per_period"] == pytest.approx(6.0, rel=0.1)
        values = [p["value"] for p in outcome.result["forecast"]]
        # The forecast carries the trend forward: above the last week's average, and still rising.
        last_week = np.mean([p["value"] for p in outcome.result["history"][-7:]])
        assert np.mean(values) > last_week and values[-1] > values[0]

    def test_models_the_history_cannot_support_are_listed_with_a_reason(self):
        outcome = forecasting.run(forecasting.prepare(daily_sales(30, seed=56)))
        candidates = {c["key"]: c for c in outcome.result["candidates"]}
        assert candidates["arima"]["status"] == "not_applicable"
        assert "Needs at least 50 days" in candidates["arima"]["reason"]
        assert candidates["random_forest"]["status"] == "not_applicable"
        assert outcome.model_key in SIMPLE

    def test_very_short_history_compares_only_the_simple_methods_and_says_so(self):
        rng = np.random.default_rng(63)
        offsets = sorted([1 + 7 * w for w in range(15)] + [4 + 7 * w for w in range(15)])
        daily = features.daily_series((START + timedelta(days=o), 200 + rng.normal(0, 10)) for o in offsets)
        outcome = forecasting.run(forecasting.prepare(daily))
        evaluated = {c["key"] for c in outcome.result["candidates"] if c["status"] in ("evaluated", "selected")}
        assert evaluated == {"mean", "naive"}
        assert "too short for regression, ARIMA or tree models" in outcome.selection_reason

    def test_asking_for_a_model_the_data_cannot_support_is_refused(self):
        with pytest.raises(InsufficientData) as error:
            forecasting.run(forecasting.prepare(daily_sales(30)), model="arima")
        assert error.value.reason.startswith("ARIMA cannot be used for this series. Needs at least 50 days")

    def test_an_unknown_model_is_a_programming_error(self):
        with pytest.raises(ValueError):
            forecasting.run(forecasting.prepare(daily_sales(30)), model="lstm")

    def test_a_requested_model_is_used_even_if_another_scores_better(self, monkeypatch):
        only(monkeypatch, *SIMPLE)
        outcome = forecasting.run(forecasting.prepare(daily_sales(63, seed=57)), model="naive")
        assert outcome.model_key == "naive" and outcome.selection_reason.startswith("You chose Last value (naive).")

    def test_horizon_is_limited_to_a_third_of_the_history(self, monkeypatch):
        only(monkeypatch, *SIMPLE)
        outcome = forecasting.run(forecasting.prepare(daily_sales(30, seed=58)), horizon=30)
        assert outcome.result["horizon"] == 10
        assert any("limited to 10 days" in note for note in outcome.result["notes"])

    def test_a_constant_series_forecasts_that_constant(self):
        outcome = forecasting.run(forecasting.prepare(series_from([250.0] * 40)))
        assert outcome.model_name == "Last value (constant series)"
        assert {p["value"] for p in outcome.result["forecast"]} == {250.0}
        assert outcome.metrics["mae"] == 0.0

    def test_closed_days_disable_mape_but_not_the_forecast(self, monkeypatch):
        only(monkeypatch, *SIMPLE)
        values = daily_values(70, weekly=False, seed=59)
        values[np.arange(70) % 7 == 6] = 0.0  # closed on Sundays
        outcome = forecasting.run(forecasting.prepare(series_from(values)))
        assert outcome.metrics["mape"] is None
        assert "zero" in outcome.metrics["mape_unavailable_reason"]
        assert outcome.metrics["wape"] is not None and outcome.metrics["mae"] > 0
        sunday = outcome.result["forecast"][6]
        assert sunday["value"] == pytest.approx(0.0, abs=25) and sunday["lower"] >= 0.0
        assert all(p["value"] >= 0 and p["lower"] >= 0 for p in outcome.result["forecast"])

    def test_missing_dates_are_filled_and_reported(self, monkeypatch):
        only(monkeypatch, *SIMPLE)
        daily = daily_sales(50, seed=60).drop(pd.Timestamp(START + timedelta(days=17)))
        outcome = forecasting.run(forecasting.prepare(daily))
        assert outcome.result["series"]["filled_periods"] == 1
        assert "1 day in the date range has no recorded sales and was counted as zero sales." in outcome.result["notes"]
        assert len(outcome.result["history"]) == 50

    def test_sparse_sales_are_forecast_by_week(self, monkeypatch):
        only(monkeypatch, *SIMPLE)
        rng = np.random.default_rng(61)
        offsets = sorted([1 + 7 * w for w in range(30)] + [4 + 7 * w for w in range(30)])
        daily = features.daily_series((START + timedelta(days=o), 200 + rng.normal(0, 10)) for o in offsets)
        outcome = forecasting.run(forecasting.prepare(daily))
        assert outcome.result["frequency"] == WEEK and outcome.result["horizon"] == 4
        periods = [pd.Timestamp(p["period"]) for p in outcome.result["forecast"]]
        assert all(p.dayofweek == 0 for p in periods)
        assert outcome.result["forecast"][0]["value"] == pytest.approx(400, rel=0.1)

    def test_a_failing_model_does_not_sink_the_forecast(self, monkeypatch):
        def broken(*_args):
            raise RuntimeError("numerical failure")

        registry = tuple(spec for spec in forecasting.MODELS if spec.key in ("mean", "naive")) + (
            ModelSpec("linear_regression", "Linear regression", "regression", 1, "", lambda context: 12, broken),
        )
        monkeypatch.setattr(forecasting, "MODELS", registry)
        outcome = forecasting.run(forecasting.prepare(daily_sales(45, seed=62)))
        failed = next(c for c in outcome.result["candidates"] if c["key"] == "linear_regression")
        assert failed["status"] == "failed" and failed["reason"] == "This model could not be fitted to this series."
        assert outcome.model_key in ("mean", "naive")


class TestSelectionPrefersTheSimplerModel:
    """Two stand-in models with exactly known errors isolate the selection rule."""

    @staticmethod
    def stand_in(key: str, complexity: int, offset: float) -> ModelSpec:
        def fit(train, index, context, spec):
            return FittedModel(key, {}, lambda horizon: Forecast(np.full(horizon, 100.0 + offset)))

        return ModelSpec(key, key.title(), "test", complexity, "", lambda context: 3, fit)

    def run_with(self, monkeypatch, simple_error: float, complex_error: float):
        monkeypatch.setattr(
            forecasting, "MODELS", (self.stand_in("simple", 0, simple_error), self.stand_in("complex", 3, complex_error))
        )
        values = np.full(60, 100.0)
        values[::2] += 0.001  # not constant, so the normal path runs; errors stay ~= the offsets
        return forecasting.run(forecasting.prepare(series_from(values)))

    def test_within_five_percent_the_simpler_model_wins(self, monkeypatch):
        outcome = self.run_with(monkeypatch, simple_error=10.4, complex_error=10.0)
        assert outcome.model_key == "simple"
        assert "within 5% of the most accurate model (Complex)" in outcome.selection_reason

    def test_a_clearly_better_complex_model_wins(self, monkeypatch):
        outcome = self.run_with(monkeypatch, simple_error=11.0, complex_error=10.0)
        assert outcome.model_key == "complex"
        assert "had the lowest error" in outcome.selection_reason
