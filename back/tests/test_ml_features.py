"""Feature engineering: series preparation, expected values, RFM and design matrices."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from app.services import feature_engineering_service as features
from app.services.feature_engineering_service import DAY, MONTH, WEEK, InsufficientData
from tests.ml_data import START, WEEKLY, daily_sales, daily_values

MINIMUMS = {DAY: 21, WEEK: 12, MONTH: 12}


def sparse_series(offsets: list[int], value: float = 100.0, start: date = START) -> pd.Series:
    return features.daily_series((start + timedelta(days=offset), value) for offset in offsets)


class TestPrepareSeries:
    def test_dense_daily_data_stays_daily(self):
        prepared = features.prepare_series(daily_sales(45), MINIMUMS)
        assert (prepared.frequency, prepared.observations, prepared.filled_periods) == (DAY, 45, 0)
        assert prepared.season_length == 7
        assert prepared.notes == []
        assert prepared.describe()["start"] == START.isoformat()

    def test_too_little_history_is_refused_with_the_numbers(self):
        with pytest.raises(InsufficientData) as error:
            features.prepare_series(daily_sales(9), MINIMUMS)
        assert error.value.reason == "Needs sales in at least 21 days; this dataset has 9."

    def test_an_empty_series_is_refused(self):
        with pytest.raises(InsufficientData):
            features.prepare_series(features.daily_series([]), MINIMUMS)

    def test_missing_dates_become_zero_sales_and_are_reported(self):
        offsets = [i for i in range(40) if i % 7 != 6]  # closed every Sunday; 40 calendar days
        prepared = features.prepare_series(sparse_series(offsets), MINIMUMS)
        assert prepared.frequency == DAY
        assert prepared.observations == 40
        assert prepared.filled_periods == 5
        assert prepared.periods_with_sales == len(offsets)
        sundays = prepared.values[prepared.values.index.dayofweek == 6]
        assert len(sundays) == 5 and (sundays == 0).all()
        assert prepared.notes == ["5 days in the date range have no recorded sales and were counted as zero sales."]
        assert prepared.describe()["zero_periods"] == 5

    def test_a_long_break_in_the_records_drops_the_older_history(self):
        offsets = list(range(40)) + list(range(120, 150))
        prepared = features.prepare_series(sparse_series(offsets), MINIMUMS)
        assert prepared.observations == 30
        assert prepared.trimmed_before == START + timedelta(days=120)
        assert prepared.values.index[0].date() == START + timedelta(days=120)
        assert "no sales records for 80 days" in prepared.notes[0]

    def test_too_little_history_after_a_break_is_refused(self):
        offsets = list(range(60)) + list(range(140, 150))
        with pytest.raises(InsufficientData) as error:
            features.prepare_series(sparse_series(offsets), MINIMUMS)
        assert "this dataset has 10 after the break in the records" in error.value.reason

    def test_a_business_that_sells_a_few_times_a_month_has_no_long_gaps(self):
        """A 30-day silence is normal when sales are a month apart; nothing is trimmed."""
        offsets = [30 * i for i in range(14)] + [30 * i + 2 for i in range(14)]
        prepared = features.prepare_series(sparse_series(sorted(offsets)), MINIMUMS)
        assert prepared.trimmed_before is None
        assert prepared.frequency == MONTH

    def test_sparse_sales_are_grouped_into_complete_weeks(self):
        # Sales every Tuesday and Friday for 20 weeks, starting on a Tuesday.
        offsets = sorted([1 + 7 * w for w in range(20)] + [4 + 7 * w for w in range(20)])
        prepared = features.prepare_series(sparse_series(offsets, value=50.0), MINIMUMS)
        assert prepared.frequency == WEEK
        # The first week (starts before the first sale) and the last week (ends after the last sale) are partial.
        assert prepared.observations == 18
        assert (prepared.values == 100.0).all()  # two sales of 50 in every complete week
        assert (prepared.values.index.dayofweek == 0).all()  # weeks are labelled by their Monday
        assert prepared.values.index[0].date() == START + timedelta(days=7)
        assert "grouped into complete weeks" in prepared.notes[0]

    def test_weekly_totals_equal_the_daily_totals_they_cover(self):
        rng = np.random.default_rng(3)
        offsets = sorted(rng.choice(200, 70, replace=False).tolist())
        daily = features.daily_series((START + timedelta(days=o), float(rng.integers(10, 99))) for o in offsets)
        prepared = features.prepare_series(daily, MINIMUMS)
        assert prepared.frequency == WEEK
        first, last = prepared.values.index[0], prepared.values.index[-1] + pd.Timedelta(days=6)
        assert prepared.values.sum() == pytest.approx(daily.loc[first:last].sum())

    def test_too_few_complete_weeks_is_refused(self):
        offsets = sorted([1 + 7 * w for w in range(9)] + [4 + 7 * w for w in range(9)] + [2, 9, 16])
        with pytest.raises(InsufficientData) as error:
            features.prepare_series(sparse_series(offsets), MINIMUMS)
        assert "Needs sales in at least 12 weeks; this dataset has 7." in error.value.reason

    def test_future_index_continues_the_calendar(self):
        prepared = features.prepare_series(daily_sales(30), MINIMUMS)
        future = prepared.future_index(3)
        assert [d.date() for d in future] == [START + timedelta(days=30 + i) for i in range(3)]


class TestSeriesCharacteristics:
    def test_seasonal_strength_is_high_for_a_weekly_pattern_and_low_for_noise(self):
        assert features.seasonal_strength(daily_values(140), 7) > 0.64
        assert features.seasonal_strength(daily_values(140, weekly=False), 7) < 0.3

    def test_seasonal_strength_needs_more_than_two_cycles(self):
        assert features.seasonal_strength(daily_values(14), 7) is None
        assert features.seasonal_strength(daily_values(40), 1) is None

    def test_trend_test_detects_direction(self):
        tau, p_value = features.trend_test(daily_values(60, trend=3.0, weekly=False))
        assert tau > 0 and p_value < 0.05
        tau, p_value = features.trend_test(daily_values(60, trend=-3.0, level=800, weekly=False))
        assert tau < 0 and p_value < 0.05
        assert features.trend_test(daily_values(60, weekly=False))[1] > 0.05
        assert features.trend_test(np.full(30, 5.0)) == (0.0, 1.0)

    def test_robust_trend_ignores_a_spike_that_would_tilt_a_least_squares_line(self):
        values = 100 + 2.0 * np.arange(60)
        values[55] += 5_000
        assert features.robust_trend(values) == pytest.approx(2.0)
        assert np.polyfit(np.arange(60), values, 1)[0] > 5  # the ordinary fit is badly off

    def test_robust_sigma(self):
        rng = np.random.default_rng(0)
        assert features.robust_sigma(rng.normal(0, 10, 5000)) == pytest.approx(10, rel=0.05)
        # MAD is 0 when most values are identical; the mean absolute deviation takes over.
        mostly_zero = np.array([0.0] * 9 + [10.0])
        assert features.robust_sigma(mostly_zero) == pytest.approx(1.2533 * 1.0)
        assert features.robust_sigma(np.zeros(10)) == 0.0

    def test_octile_skewness(self):
        symmetric = np.linspace(-1, 1, 201)
        assert features.octile_skewness(symmetric) == pytest.approx(0.0, abs=1e-9)
        assert features.octile_skewness(np.exp(3 * symmetric)) > 0.5  # long right tail
        assert features.octile_skewness(-np.exp(3 * symmetric)) < -0.5
        with_outliers = np.concatenate([symmetric, [1e6, 1e7]])  # a few wild values barely move it
        assert abs(features.octile_skewness(with_outliers)) < 0.05
        assert features.octile_skewness(np.full(10, 3.0)) == 0.0

    def test_neighbour_median_never_uses_the_period_itself(self):
        values = np.array([1.0, 2.0, 100.0, 4.0, 5.0])
        result = features.neighbour_median(values, [-1, 1])
        assert result.tolist() == [2.0, (1 + 100) / 2, 3.0, (100 + 5) / 2, 4.0]
        short = features.neighbour_median(values, [-1, 1], minimum=2)
        assert np.isnan(short[0]) and np.isnan(short[-1]) and short[2] == 3.0


class TestDeviations:
    def test_a_spike_is_measured_against_a_baseline_it_did_not_influence(self):
        values = daily_values(84, seed=2)
        spiked = values.copy()
        spiked[40] *= 3
        clean, with_spike = features.deviations(values, DAY), features.deviations(spiked, DAY)
        # The expected value for that day is unchanged by the spike itself...
        assert with_spike.expected[40] == pytest.approx(clean.expected[40], rel=0.02)
        # ...and the spike stands far outside the normal range.
        assert with_spike.z[40] > 10

    def test_a_weekly_rhythm_is_expected_not_unusual(self):
        """Quiet Sundays are 100 below the level every week: that is the pattern, not an anomaly."""
        result = features.deviations(daily_values(84, seed=4), DAY)
        assert result.baseline == "seasonal"
        assert np.max(np.abs(result.z)) < features.ROBUST_Z_THRESHOLD
        sundays = np.arange(84) % 7 == 6
        assert np.mean(result.expected[sundays]) < np.mean(result.expected[~sundays]) - 60

    def test_without_a_pattern_the_surrounding_days_are_the_baseline(self):
        """Pure noise must never be described as a repeating pattern, whatever the seed."""
        kinds = {features.deviations(daily_values(84, weekly=False, seed=seed), DAY).baseline for seed in range(40)}
        assert kinds == {"rolling_median"}

    def test_a_weekly_pattern_needs_four_weeks_before_it_is_used(self):
        assert features.deviations(daily_values(21), DAY).baseline == "rolling_median"

    def test_clean_data_rarely_looks_unusual(self):
        """Across 30 simulated years-in-miniature, well under 1% of ordinary days exceed the threshold."""
        flagged = total = 0
        for seed in range(30):
            result = features.deviations(daily_values(180, seed=100 + seed), DAY)
            flagged += int(np.sum(np.abs(result.z) > features.ROBUST_Z_THRESHOLD))
            total += 180
        assert flagged / total < 0.01

    def test_closed_days_do_not_look_like_slumps(self):
        values = daily_values(84, weekly=False, seed=6)
        values[np.arange(84) % 7 == 6] = 0.0
        result = features.deviations(values, DAY)
        assert result.baseline == "seasonal"
        assert np.all(np.abs(result.z[np.arange(84) % 7 == 6]) < 1)

    def test_proportional_noise_is_measured_in_relative_terms(self):
        rng = np.random.default_rng(8)
        values = 500 * rng.lognormal(0, 0.5, 400)
        assert features.deviations(values, DAY).scale == "relative"
        assert features.deviations(daily_values(400, weekly=False, seed=8), DAY).scale == "absolute"

    def test_a_trend_does_not_make_the_latest_days_look_unusual(self):
        result = features.deviations(daily_values(120, trend=3.0, seed=9), DAY)
        assert np.max(np.abs(result.z[-14:])) < features.ROBUST_Z_THRESHOLD

    def test_a_perfectly_regular_series_has_no_deviations(self):
        result = features.deviations(np.tile(WEEKLY + 500, 8), DAY)
        assert result.sigma == 0.0 and not result.z.any()


class TestRfm:
    REFERENCE = date(2026, 3, 31)
    RECORDS = [
        {"customer": "A", "last_purchase": date(2026, 3, 31), "purchase_days": 5, "transactions": 9, "monetary": 900.0},
        {"customer": "B", "last_purchase": date(2026, 3, 1), "purchase_days": 2, "transactions": 2, "monetary": 150.0},
        {"customer": "C", "last_purchase": date(2026, 1, 1), "purchase_days": 1, "transactions": 0, "monetary": -20.0},
    ]

    def test_recency_frequency_monetary(self):
        frame = features.rfm_frame(self.RECORDS, reference=self.REFERENCE, use_transactions=True)
        assert frame["recency"].tolist() == [0, 30, 89]
        # C's rows carry no transaction reference, so its one purchase day is counted.
        assert frame["frequency"].tolist() == [9, 2, 1]
        assert frame["monetary"].tolist() == [900.0, 150.0, -20.0]

    def test_frequency_falls_back_to_purchase_days_without_a_transaction_id(self):
        frame = features.rfm_frame(self.RECORDS, reference=self.REFERENCE, use_transactions=False)
        assert frame["frequency"].tolist() == [5, 2, 1]

    def test_no_customers_gives_an_empty_table(self):
        assert features.rfm_frame([], reference=self.REFERENCE, use_transactions=True).empty


class TestDesignMatrices:
    def test_trend_and_weekday_dummies(self):
        index = pd.date_range(START, periods=14, freq="D")
        design, names = features.trend_seasonal_design(index, index[0], DAY, weekday=True, month=False)
        assert names == ["trend"] + [f"weekday_{d}" for d in range(1, 7)]
        assert design[:, 0].tolist() == list(range(14))
        # Monday is the reference level: all dummies are 0. Every other day switches exactly one on.
        assert design[0, 1:].sum() == 0 and design[7, 1:].sum() == 0
        assert (design[1:7, 1:].sum(axis=1) == 1).all()

    def test_trend_continues_into_the_future_from_the_same_origin(self):
        history = pd.date_range(START, periods=10, freq="D")
        future = pd.date_range(history[-1], periods=4, freq="D")[1:]
        assert features.periods_since(future, history[0], DAY).tolist() == [10.0, 11.0, 12.0]
        months = pd.date_range("2025-11-01", periods=4, freq="MS")
        assert features.periods_since(months, months[0], MONTH).tolist() == [0.0, 1.0, 2.0, 3.0]
        weeks = pd.date_range(START, periods=3, freq="W-MON")
        assert features.periods_since(weeks, weeks[0], WEEK).tolist() == [0.0, 1.0, 2.0]

    def test_lag_features_only_use_the_past(self):
        values = np.arange(100, 140, dtype="float64")
        index = pd.date_range(START, periods=40, freq="D")
        design, target = features.lag_training_matrix(values, index, DAY)
        warmup = features.lag_warmup(DAY)
        assert warmup == 28 and design.shape == (40 - warmup, len(features.lag_feature_names(DAY)))
        first = dict(zip(features.lag_feature_names(DAY), design[0], strict=True))
        t = warmup
        assert target[0] == values[t]
        assert first["lag_1"] == values[t - 1] and first["lag_7"] == values[t - 7] and first["lag_14"] == values[t - 14]
        assert first["mean_last_7"] == pytest.approx(values[t - 7 : t].mean())
        assert first["day_of_week"] == index[t].dayofweek
