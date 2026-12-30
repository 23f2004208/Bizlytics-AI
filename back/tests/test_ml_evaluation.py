"""Evaluation metrics, checked against values worked out by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import silhouette_score

from app.services import model_evaluation_service as evaluation

ACTUAL = [100.0, 200.0, 300.0, 400.0]
PREDICTED = [110.0, 180.0, 330.0, 400.0]  # errors: -10, +20, -30, 0


class TestForecastMetrics:
    def test_mae_rmse_mape_wape_by_hand(self):
        metrics = evaluation.forecast_metrics(ACTUAL, PREDICTED)
        assert metrics["mae"] == pytest.approx((10 + 20 + 30 + 0) / 4)
        assert metrics["rmse"] == pytest.approx(math.sqrt((100 + 400 + 900 + 0) / 4))
        assert metrics["mape"] == pytest.approx((10 / 100 + 20 / 200 + 30 / 300 + 0) / 4)
        assert metrics["wape"] == pytest.approx(60 / 1000)
        assert metrics["mape_unavailable_reason"] is None
        assert metrics["observations"] == 4

    def test_a_perfect_forecast_scores_zero(self):
        metrics = evaluation.forecast_metrics(ACTUAL, ACTUAL)
        assert (metrics["mae"], metrics["rmse"], metrics["mape"], metrics["wape"]) == (0.0, 0.0, 0.0, 0.0)

    def test_mape_is_withheld_when_an_actual_is_zero(self):
        """MAPE divides by the actual value; a closed day would make it infinite."""
        metrics = evaluation.forecast_metrics([0.0, 200.0], [10.0, 180.0])
        assert metrics["mape"] is None
        assert "zero" in metrics["mape_unavailable_reason"]
        # MAE and RMSE do not divide by anything, and WAPE divides by the total.
        assert metrics["mae"] == pytest.approx(15.0)
        assert metrics["wape"] == pytest.approx(30 / 200)

    def test_mape_is_withheld_for_negative_actuals(self):
        mape, reason = evaluation.mean_absolute_percentage_error([-50.0, 200.0], [10.0, 180.0])
        assert mape is None and "negative" in reason

    def test_wape_is_undefined_when_nothing_was_sold(self):
        assert evaluation.weighted_absolute_percentage_error([0.0, 0.0], [1.0, 2.0]) is None

    @pytest.mark.parametrize(
        ("actual", "predicted"),
        [([1.0, 2.0], [1.0]), ([], []), ([1.0, float("nan")], [1.0, 2.0]), ([1.0, 2.0], [1.0, float("inf")])],
    )
    def test_invalid_input_is_rejected_not_scored(self, actual, predicted):
        with pytest.raises(ValueError):
            evaluation.forecast_metrics(actual, predicted)

    def test_interval_coverage(self):
        assert evaluation.interval_coverage([1, 5, 9, 20], [0, 0, 10, 10], [2, 4, 12, 30]) == pytest.approx(0.5)

    def test_improvement_over_a_baseline(self):
        assert evaluation.improvement_over(40.0, 30.0) == pytest.approx(0.25)
        assert evaluation.improvement_over(40.0, 50.0) == pytest.approx(-0.25)
        assert evaluation.improvement_over(0.0, 5.0) is None


class TestScaledError:
    def test_naive_scale_is_the_mean_absolute_change(self):
        assert evaluation.naive_scale([10.0, 13.0, 9.0, 14.0]) == pytest.approx((3 + 4 + 5) / 3)

    def test_seasonal_scale_compares_with_the_same_point_of_the_last_cycle(self):
        # m = 2: |3-1|, |5-2|, |4-3|
        assert evaluation.naive_scale([1.0, 2.0, 3.0, 5.0, 4.0], season_length=2) == pytest.approx((2 + 3 + 1) / 3)

    def test_no_scale_for_a_series_that_never_changes(self):
        assert evaluation.naive_scale([5.0, 5.0, 5.0]) is None


class TestRollingOrigin:
    def test_folds_are_the_last_windows_in_time_order(self):
        folds = evaluation.rolling_origin_folds(n=30, test_size=7, folds=3)
        assert [(f.train_end, f.test_end) for f in folds] == [(9, 16), (16, 23), (23, 30)]

    def test_training_data_always_comes_before_the_test_window(self):
        for fold in evaluation.rolling_origin_folds(n=50, test_size=5, folds=3):
            assert fold.train_end == fold.test_end - fold.test_size
            assert fold.train_end >= 1

    def test_too_many_folds_for_the_data_is_an_error(self):
        with pytest.raises(ValueError):
            evaluation.rolling_origin_folds(n=10, test_size=5, folds=2)

    def test_backtest_only_shows_the_model_the_past(self):
        values = np.arange(20, dtype="float64")
        seen: list[int] = []

        def last_value(train: np.ndarray, horizon: int):
            seen.append(len(train))
            assert train[-1] == len(train) - 1  # nothing from the test window leaked in
            return np.full(horizon, train[-1]), None, None

        result = evaluation.backtest(values, evaluation.rolling_origin_folds(20, 5, 2), last_value)
        assert seen == [10, 15]
        # Forecasting "last value" h steps ahead of a +1/step line is off by 1, 2, 3, 4, 5.
        assert result.metrics["mae"] == pytest.approx(3.0)
        assert result.metrics["mase"] == pytest.approx(3.0)  # in-sample naive error is exactly 1
        assert result.coverage is None

    def test_backtest_reports_interval_coverage(self):
        values = np.array([10.0] * 10 + [10.0, 30.0])
        result = evaluation.backtest(
            values,
            evaluation.rolling_origin_folds(12, 2, 1),
            lambda train, horizon: (np.full(horizon, 10.0), np.full(horizon, 5.0), np.full(horizon, 15.0)),
        )
        assert result.coverage == pytest.approx(0.5)

    def test_a_model_returning_nonsense_is_rejected(self):
        with pytest.raises(ValueError):
            evaluation.backtest(
                np.arange(10.0), evaluation.rolling_origin_folds(10, 2, 1), lambda train, h: (np.full(h, np.nan), None, None)
            )


class TestSilhouette:
    def test_matches_scikit_learn(self):
        rng = np.random.default_rng(0)
        points = np.vstack([rng.normal(0, 0.3, (30, 2)), rng.normal(5, 0.3, (30, 2))])
        labels = np.array([0] * 30 + [1] * 30)
        assert evaluation.silhouette(points, labels) == pytest.approx(silhouette_score(points, labels))
        assert evaluation.silhouette(points, labels) > 0.9

    @pytest.mark.parametrize(
        ("score", "quality"),
        [(0.95, "strong"), (0.71, "strong"), (0.70, "reasonable"), (0.51, "reasonable"), (0.50, "weak"),
         (0.26, "weak"), (0.25, "none"), (0.0, "none"), (-0.2, "none")],
    )  # fmt: skip
    def test_interpretation_bands(self, score, quality):
        assert evaluation.silhouette_interpretation(score)[0] == quality
