"""Anomaly detection: planted anomalies are found, ordinary days are left alone."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.ensemble import IsolationForest

from app.services import anomaly_detection_service as anomaly
from app.services import feature_engineering_service as features
from app.services.feature_engineering_service import DAY, InsufficientData
from tests.ml_data import START, daily_values, day, series_from


def detect(values: np.ndarray, method: str = "auto", measures: pd.DataFrame | None = None) -> anomaly.AnomalyOutcome:
    return anomaly.run(anomaly.prepare(series_from(values)), measures, method=method)


def flagged(outcome: anomaly.AnomalyOutcome) -> dict[str, dict]:
    return {item["period"]: item for item in outcome.result["anomalies"]}


def with_anomalies(days: int, seed: int, *, weekly: bool = True) -> tuple[np.ndarray, int, int]:
    """A clean series with one day tripled and one day cut to a fifth."""
    values = daily_values(days, seed=seed, weekly=weekly)
    spike, drop = days // 2, days // 3
    values[spike] *= 3
    values[drop] *= 0.2
    return values, spike, drop


def exact_sample(count: int, transform=lambda z: 500 + 25 * z, seed: int = 0) -> np.ndarray:
    """The exact quantiles of a distribution in shuffled order: its shape has no sampling noise."""
    quantiles = stats.norm.ppf((np.arange(count) + 0.5) / count)
    return np.random.default_rng(seed).permutation(transform(quantiles))


class TestKnownAnomalies:
    @pytest.mark.parametrize(("days", "method"), [(120, "isolation_forest"), (45, "rolling_baseline")])
    def test_a_spike_and_a_drop_are_found_by_the_method_the_data_selects(self, days, method):
        values, spike, drop = with_anomalies(days, seed=3)
        outcome = detect(values)
        assert outcome.model_key == method
        found = flagged(outcome)
        assert set(found) == {day(spike), day(drop)}
        assert found[day(spike)]["direction"] == "spike" and found[day(drop)]["direction"] == "drop"
        assert found[day(spike)]["severity"] == "high"
        assert outcome.metrics == {**outcome.metrics, "periods": days, "anomalies": 2}

    def test_a_stable_series_is_checked_with_the_z_score(self):
        values = exact_sample(42)
        values[21] *= 3
        values[14] *= 0.2
        outcome = detect(values)
        assert outcome.model_key == "zscore"
        assert set(flagged(outcome)) == {day(21), day(14)}

    @pytest.mark.parametrize("method", anomaly.METHOD_KEYS)
    def test_every_method_finds_an_obvious_spike(self, method):
        values = daily_values(90, weekly=False, seed=4)
        values[50] *= 4
        found = flagged(detect(values, method))
        assert day(50) in found and found[day(50)]["direction"] == "spike"

    def test_each_anomaly_reports_date_actual_expected_score_and_severity(self):
        values, spike, _ = with_anomalies(120, seed=5)
        item = flagged(detect(values))[day(spike)]
        assert item["actual"] == pytest.approx(values[spike], abs=0.01)
        clean_level = daily_values(120, seed=5)[spike]
        assert item["expected"] == pytest.approx(clean_level, rel=0.15)  # what a normal day would have been
        assert item["difference"] == pytest.approx(item["actual"] - item["expected"], abs=0.02)
        assert item["difference_pct"] == pytest.approx(item["difference"] / item["expected"], abs=0.001)
        assert 0.5 < item["score"] <= 1.0  # isolation score
        assert item["severity"] in ("low", "medium", "high")
        weekday = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")[spike % 7]
        assert item["explanation"].startswith("Sales were ") and f"higher than expected for a {weekday}" in item["explanation"]

    def test_the_chart_series_marks_exactly_the_flagged_periods(self):
        values, spike, drop = with_anomalies(120, seed=6)
        outcome = detect(values)
        points = outcome.result["points"]
        assert len(points) == 120
        assert {p["period"] for p in points if p["severity"]} == {day(spike), day(drop)}
        assert outcome.result["summary"] == {**outcome.result["summary"], "anomalies": 2, "spikes": 1, "drops": 1}


class TestNormalObservations:
    def test_a_clean_series_has_no_anomalies(self):
        outcome = detect(daily_values(120, seed=7))
        assert outcome.result["anomalies"] == [] and outcome.metrics["anomaly_rate"] == 0.0

    @pytest.mark.parametrize("days", [45, 120, 365])
    def test_ordinary_days_are_rarely_flagged(self, days):
        """Over 12 simulated clean datasets, under 1% of days are reported."""
        reported = sum(detect(daily_values(days, seed=200 + seed)).metrics["anomalies"] for seed in range(12))
        assert reported / (12 * days) < 0.01

    def test_a_weekly_rhythm_is_recognised_and_noise_is_not_mistaken_for_one(self):
        """Measured over 40 simulated series each; a 45-day history occasionally misses the pattern."""
        with_pattern = [features.deviations(daily_values(60, seed=seed), DAY).baseline for seed in range(40)]
        without = [features.deviations(daily_values(60, weekly=False, seed=seed), DAY).baseline for seed in range(40)]
        assert with_pattern.count("seasonal") == 40
        assert without.count("seasonal") == 0

    def test_a_regularly_quiet_weekday_is_not_an_anomaly(self):
        """Sundays sell 100 less every week: that is the rhythm of the business."""
        outcome = detect(daily_values(84, seed=8))
        assert outcome.result["anomalies"] == []

    def test_closed_days_are_not_reported_as_slumps(self):
        sundays = {day(i) for i in range(84) if i % 7 == 6}
        for seed in range(10):
            values = daily_values(84, weekly=False, seed=seed)
            values[np.arange(84) % 7 == 6] = 0.0
            assert not sundays & set(flagged(detect(values)))

    def test_closed_days_do_not_shrink_the_normal_range_of_open_days(self):
        """Twelve exact zeros must not make ordinary open days look extreme."""
        reported = 0
        for seed in range(12):
            values = daily_values(84, weekly=False, seed=300 + seed)
            values[np.arange(84) % 7 == 6] = 0.0
            reported += detect(values).metrics["anomalies"]
        assert reported / (12 * 72) < 0.01

    def test_isolation_forest_alone_would_flag_many_ordinary_days(self):
        """Why the materiality check exists: scikit-learn's default cut-off on clean data."""
        values = daily_values(200, seed=10)
        profile = features.deviations(values, DAY)
        forest = IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(profile.z.reshape(-1, 1))
        alone = int((forest.predict(profile.z.reshape(-1, 1)) == -1).sum())
        assert alone / 200 > 0.05
        outcome = detect(values, "isolation_forest")
        assert outcome.metrics["anomalies"] == 0
        assert outcome.parameters["isolated_by_forest"] == alone
        assert f"The forest alone isolated {alone} of 200 periods" in " ".join(outcome.result["notes"])


class TestMethodSelection:
    def test_long_history_uses_isolation_forest(self):
        outcome = detect(daily_values(60, seed=11))
        assert outcome.model_key == "isolation_forest"
        assert "60 days of history, enough for Isolation Forest" in outcome.selection_reason

    def test_shorter_history_with_a_weekly_pattern_uses_the_rolling_baseline(self):
        outcome = detect(daily_values(45, seed=12))
        assert outcome.model_key == "rolling_baseline" and "repeating pattern" in outcome.selection_reason

    def test_shorter_history_with_a_trend_uses_the_rolling_baseline(self):
        outcome = detect(daily_values(45, weekly=False, trend=5.0, seed=13))
        assert outcome.model_key == "rolling_baseline" and "a trend" in outcome.selection_reason

    def test_a_stable_symmetric_series_uses_the_z_score(self):
        outcome = detect(exact_sample(45))
        assert outcome.model_key == "zscore"
        assert "roughly symmetric" in outcome.selection_reason

    def test_a_skewed_series_uses_the_iqr_rule(self):
        outcome = detect(exact_sample(45, lambda z: 40 * np.exp(z)))  # log-normal: a long right tail
        assert outcome.model_key == "iqr" and "skewed" in outcome.selection_reason

    def test_a_very_short_series_uses_the_iqr_rule(self):
        outcome = detect(exact_sample(28, seed=1))
        assert outcome.model_key == "iqr" and "few" in outcome.selection_reason
        assert any("normal range is known only roughly" in note for note in outcome.result["notes"])

    def test_every_method_is_listed_with_whether_it_applies(self):
        methods = {m["key"]: m for m in detect(daily_values(45, seed=12)).result["methods"]}
        assert set(methods) == set(anomaly.METHOD_KEYS)
        assert methods["isolation_forest"]["applicable"] is False
        assert methods["isolation_forest"]["reason"] == "Needs at least 60 days of history; this dataset has 45."
        assert methods["rolling_baseline"]["selected"] and sum(m["selected"] for m in methods.values()) == 1

    def test_a_method_the_data_cannot_support_is_refused(self):
        with pytest.raises(InsufficientData) as error:
            detect(daily_values(45), "isolation_forest")
        assert error.value.reason.startswith("Isolation Forest cannot be used here. Needs at least 60 days")

    def test_choosing_a_weaker_method_is_allowed_but_flagged(self):
        outcome = detect(daily_values(84, seed=18), "iqr")
        notes = " ".join(outcome.result["notes"])
        assert outcome.selection_reason == "You chose IQR (Tukey's fences)."
        assert "Isolation Forest is the recommended method" in notes
        assert "repeating pattern, which IQR (Tukey's fences) ignores" in notes

    def test_too_little_history(self):
        with pytest.raises(InsufficientData) as error:
            anomaly.prepare(series_from(daily_values(20)))
        assert error.value.reason == "Needs sales in at least 28 days; this dataset has 20."

    def test_unknown_method(self):
        with pytest.raises(ValueError):
            detect(daily_values(45), "magic")


class TestIndividualMethods:
    def test_iqr_fences_by_hand(self):
        values = np.array([10, 12, 11, 13, 12, 11, 10, 12, 13, 11, 12, 40], dtype="float64")
        detection = anomaly.detect_iqr(values)
        # Sorted: 10 10 11 11 11 12 12 12 12 13 13 40 -> Q1 = 11, Q3 = 12.25, IQR = 1.25.
        assert (detection.parameters["q1"], detection.parameters["q3"], detection.parameters["iqr"]) == (11.0, 12.25, 1.25)
        assert detection.parameters["upper_fence"] == pytest.approx(12.25 + 1.5 * 1.25)
        assert detection.parameters["lower_fence"] == pytest.approx(11.0 - 1.5 * 1.25)
        assert detection.flagged.tolist() == [False] * 11 + [True]
        assert detection.score[-1] == pytest.approx((40 - 12.25) / 1.25)
        assert detection.expected[0] == 12.0  # the median

    def test_iqr_cannot_judge_a_series_whose_middle_half_is_identical(self):
        detection = anomaly.detect_iqr(np.array([5.0] * 10 + [50.0]))
        assert not detection.flagged.any() and "cannot separate" in detection.notes[0]

    def test_modified_z_score_by_hand(self):
        values = np.array([10, 12, 11, 13, 12, 11, 10, 12, 13, 11, 12, 40], dtype="float64")
        detection = anomaly.detect_zscore(values)
        median = 12.0
        mad = np.median(np.abs(values - median))  # deviations: 2 0 1 1 0 1 2 0 1 1 0 28 -> median 1
        assert mad == 1.0
        assert detection.score[-1] == pytest.approx((40 - median) / (1.4826 * mad))
        assert detection.score[-1] == pytest.approx(0.6745 * (40 - median) / mad, rel=1e-3)  # Iglewicz & Hoaglin's form
        assert detection.flagged.tolist() == [False] * 11 + [True]

    def test_the_textbook_z_score_lets_one_spike_hide_another(self):
        """Masking: the reason the mean/standard-deviation version is not used for detection."""
        values = np.array([100.0, 102, 98, 101, 99, 103, 97, 100, 101, 99, 100, 102, 98, 100, 400, 1500])
        classic = anomaly.classic_zscores(values)
        assert abs(classic[-2]) < 3  # 400 is four times normal, yet "within three sigma"
        assert np.max(np.abs(classic)) <= (len(values) - 1) / np.sqrt(len(values))  # Shiffler's bound
        modified = anomaly.detect_zscore(values)
        assert modified.flagged[-2] and modified.flagged[-1] and modified.flagged.sum() == 2

    def test_rolling_baseline_follows_a_trend_that_would_fool_a_global_rule(self):
        values = 100 + 10.0 * np.arange(50) + np.random.default_rng(19).normal(0, 5, 50)
        values[25] += 120  # far from its neighbours, but well inside the series' overall range
        assert flagged(detect(values, "rolling_baseline")).keys() == {day(25)}
        assert day(25) not in flagged(detect(values, "zscore"))

    @pytest.mark.parametrize(
        ("ratio", "severity"), [(1.0, "low"), (1.49, "low"), (1.5, "medium"), (1.99, "medium"), (2.0, "high"), (9.0, "high")]
    )
    def test_severity_grows_with_distance_past_the_threshold(self, ratio, severity):
        assert anomaly.severity_of(ratio) == severity

    def test_iqr_severity_matches_tukeys_outer_fence(self):
        """Beyond 3 x IQR (NIST's "extreme outlier") is exactly where severity becomes high."""
        values = np.array([10, 12, 11, 13, 12, 11, 10, 12, 13, 11, 12, 16.1], dtype="float64")
        detection = anomaly.detect_iqr(values)
        beyond = (values[-1] - detection.parameters["q3"]) / detection.parameters["iqr"]
        assert beyond > 3 and anomaly.severity_of(detection.ratio[-1]) == "high"
        values[-1] = 15.0  # between the inner (1.5) and outer (3) fences
        detection = anomaly.detect_iqr(values)
        assert detection.flagged[-1] and anomaly.severity_of(detection.ratio[-1]) != "high"


class TestIsolationForestUsesEveryMeasure:
    def measures(self, days: int = 120, seed: int = 20) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        index = pd.DatetimeIndex([pd.Timestamp(START + timedelta(days=i)) for i in range(days)])
        return pd.DataFrame(
            {
                "revenue": daily_values(days, seed=seed),
                "transactions": np.round(40 + rng.normal(0, 3, days)),
                "quantity": np.round(90 + rng.normal(0, 6, days)),
            },
            index=index,
        )

    def test_a_day_with_normal_sales_but_very_few_transactions_is_reported(self):
        frame = self.measures()
        frame.iloc[70, frame.columns.get_loc("transactions")] = 6  # a handful of unusually large orders
        outcome = anomaly.run(anomaly.prepare(frame["revenue"]), frame)
        found = flagged(outcome)
        assert set(found) == {day(70)}
        item = found[day(70)]
        assert [driver["measure"] for driver in item["drivers"]] == ["transactions"]
        assert "The number of transactions was" in item["explanation"] and "lower than expected" in item["explanation"]
        assert item["explanation"].endswith("Sales themselves were close to expected.")
        assert outcome.parameters["measures"] == ["revenue", "transactions", "quantity"]

    def test_when_sales_are_unusual_too_the_explanation_leads_with_sales(self):
        """A busy day lifts sales, transactions and units together: say so, and never 'sales were as expected'."""
        frame = self.measures()
        frame.iloc[70] = frame.iloc[70] * [4.0, 4.0, 4.0]
        item = flagged(anomaly.run(anomaly.prepare(frame["revenue"]), frame))[day(70)]
        assert [driver["measure"] for driver in item["drivers"]][0] == "revenue"
        assert {driver["measure"] for driver in item["drivers"]} == {"revenue", "transactions", "quantity"}
        assert item["explanation"].startswith("Sales were ") and "higher than expected" in item["explanation"]
        assert "The number of transactions was" in item["explanation"] and "Units sold were" in item["explanation"]
        assert "close to expected" not in item["explanation"]
        assert item["direction"] == "spike"

    def test_revenue_only_data_still_works(self):
        frame = self.measures()[["revenue"]]
        frame.iloc[40, 0] *= 3
        outcome = anomaly.run(anomaly.prepare(frame["revenue"]), frame)
        assert set(flagged(outcome)) == {day(40)} and outcome.parameters["measures"] == ["revenue"]

    def test_results_are_reproducible(self):
        values, _, _ = with_anomalies(150, seed=21)
        assert detect(values).result["anomalies"] == detect(values).result["anomalies"]
