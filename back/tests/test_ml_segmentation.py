"""Customer segmentation: RFM features, scaling, K-Means and honest segment names."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import silhouette_score

from app.services import customer_segmentation_service as segmentation
from app.services import feature_engineering_service as features
from app.services.feature_engineering_service import InsufficientData

REFERENCE = date(2026, 6, 30)


def customers(groups: list[tuple[int, tuple[int, int], tuple[int, int], tuple[float, float]]], seed: int = 1) -> pd.DataFrame:
    """Each group: (count, recency range in days, purchase-count range, (mean spend, sd))."""
    rng = np.random.default_rng(seed)
    records = []
    for group, (count, recency, frequency, (spend, spread)) in enumerate(groups):
        for i in range(count):
            purchases = int(rng.integers(frequency[0], frequency[1] + 1))
            records.append(
                {
                    "customer": f"G{group}-{i:03d}",
                    "last_purchase": REFERENCE - timedelta(days=int(rng.integers(recency[0], recency[1] + 1))),
                    "purchase_days": purchases,
                    "transactions": purchases,
                    "monetary": float(max(rng.normal(spend, spread), 1.0)),
                }
            )
    return features.rfm_frame(records, reference=REFERENCE, use_transactions=True)


# Planted: loyal big spenders, small buyers who came in the last few days, and customers who stopped coming.
THREE_GROUPS = [
    (30, (0, 20), (15, 30), (5000.0, 500.0)),
    (30, (0, 4), (1, 3), (300.0, 50.0)),
    (30, (90, 170), (1, 3), (250.0, 50.0)),
]


def run(rfm: pd.DataFrame, **options) -> segmentation.SegmentationOutcome:
    return segmentation.run(rfm, reference_date=REFERENCE, frequency_basis="transactions", **options)


class TestScaling:
    def test_features_are_log_transformed_then_standardised(self):
        rfm = customers(THREE_GROUPS)
        matrix, names = segmentation.scale_features(rfm)
        assert names == ["recency", "frequency", "monetary"]
        assert matrix.mean(axis=0) == pytest.approx([0, 0, 0], abs=1e-9)
        assert matrix.std(axis=0) == pytest.approx([1, 1, 1])
        expected = np.log1p(rfm["monetary"].to_numpy())
        assert matrix[:, 2] == pytest.approx((expected - expected.mean()) / expected.std())

    def test_a_feature_in_large_units_does_not_dominate(self):
        """Spend runs into the thousands while recency is in days; after scaling they weigh the same."""
        rfm = customers(THREE_GROUPS)
        raw_ranges = [float(np.ptp(rfm[name])) for name in ("recency", "frequency", "monetary")]
        assert raw_ranges[2] > 30 * raw_ranges[0]
        matrix, _ = segmentation.scale_features(rfm)
        assert np.ptp(matrix, axis=0).max() / np.ptp(matrix, axis=0).min() < 2

    def test_multiplying_spend_by_a_constant_barely_changes_the_grouping(self):
        """Pounds or pence: the unit of spend must not decide the segments."""
        rfm = customers(THREE_GROUPS)
        pence = rfm.assign(monetary=rfm["monetary"] * 100)
        first, second = run(rfm), run(pence)
        assert first.metrics["clusters"] == second.metrics["clusters"] == 3
        assert sorted(s["customers"] for s in first.result["segments"]) == sorted(s["customers"] for s in second.result["segments"])

    def test_a_feature_that_never_varies_is_left_out(self):
        rfm = customers([(20, (0, 5), (1, 1), (100.0, 5.0)), (20, (100, 120), (1, 1), (100.0, 5.0))])
        matrix, names = segmentation.scale_features(rfm)
        assert names == ["recency", "monetary"] and matrix.shape == (40, 2)
        outcome = run(rfm)
        assert any("Frequency is the same for every customer" in note for note in outcome.result["notes"])

    def test_refund_only_customers_do_not_break_the_log(self):
        rfm = customers(THREE_GROUPS)
        rfm.loc[0, "monetary"] = -40.0
        matrix, _ = segmentation.scale_features(rfm)
        assert np.isfinite(matrix).all()
        assert any("zero or negative net spend" in note for note in run(rfm).result["notes"])


class TestClustering:
    def test_three_planted_groups_are_recovered(self):
        rfm = customers(THREE_GROUPS)
        outcome = run(rfm)
        assert outcome.model_key == "kmeans" and outcome.model_name == "K-Means on RFM features (k = 3)"
        assert outcome.metrics["clusters"] == 3
        assert sorted(s["customers"] for s in outcome.result["segments"]) == [30, 30, 30]
        assert outcome.metrics["silhouette"] > 0.7 and outcome.metrics["silhouette_quality"] == "strong"
        assert "3 groups gave the highest average silhouette" in outcome.selection_reason

    def test_silhouette_matches_scikit_learn_for_the_chosen_grouping(self):
        rfm = customers(THREE_GROUPS)
        matrix, _ = segmentation.scale_features(rfm)
        labels, score, _ = segmentation.evaluate_k(matrix, 3)
        assert score == pytest.approx(silhouette_score(matrix, labels))
        outcome = run(rfm)
        assert outcome.metrics["silhouette"] == pytest.approx(score, abs=1e-4)
        by_k = {item["k"]: item["silhouette"] for item in outcome.result["k_candidates"]}
        assert max(by_k, key=by_k.get) == 3

    def test_the_number_of_groups_is_capped(self):
        assert segmentation.max_clusters(customers=10, distinct_rows=10) == 2
        assert segmentation.max_clusters(customers=29, distinct_rows=29) == 5
        assert segmentation.max_clusters(customers=5000, distinct_rows=5000) == segmentation.MAX_CLUSTERS == 6
        assert segmentation.max_clusters(customers=5000, distinct_rows=3) == 2
        outcome = run(customers([(12, (0, 100), (1, 9), (500.0, 200.0))]))
        assert [item["k"] for item in outcome.result["k_candidates"]] == [2]

    def test_results_are_reproducible(self):
        rfm = customers(THREE_GROUPS)
        assert run(rfm).result["segments"] == run(rfm).result["segments"]

    def test_too_few_customers(self):
        with pytest.raises(InsufficientData) as error:
            run(customers([(6, (0, 50), (1, 5), (200.0, 50.0))]))
        assert error.value.reason == "Needs at least 10 customers; this dataset has 6."

    def test_no_segments_are_reported_when_customers_do_not_form_groups(self, monkeypatch):
        """A best silhouette of 0.25 or less means no substantial structure: only RFM is shown."""
        rfm = customers([(60, (0, 120), (1, 12), (800.0, 300.0))])

        def weak(matrix, k):
            labels = np.arange(len(matrix)) % k
            return labels, 0.18, 100.0

        monkeypatch.setattr(segmentation, "evaluate_k", weak)
        outcome = run(rfm)
        assert outcome.model_key == "rfm" and outcome.model_name == "RFM analysis (no clustering)"
        assert outcome.result["clustered"] is False and outcome.result["segments"] == []
        assert outcome.metrics["silhouette_quality"] == "none"
        assert "best average silhouette was only 0.18" in outcome.selection_reason
        assert all(row["segment"] is None for row in outcome.result["top_customers"])
        assert outcome.result["rfm"]["customers"] == 60  # the RFM analysis is still delivered

    def test_identical_customers_cannot_be_grouped(self):
        records = [
            {"customer": f"C{i}", "last_purchase": REFERENCE, "purchase_days": 1, "transactions": 1, "monetary": 50.0}
            for i in range(15)
        ]
        outcome = run(features.rfm_frame(records, reference=REFERENCE, use_transactions=True))
        assert outcome.model_key == "rfm" and outcome.result["k_candidates"] == []
        assert "too alike" in outcome.selection_reason

    def test_a_requested_number_of_groups_is_used_and_weak_groupings_are_flagged(self, monkeypatch):
        rfm = customers(THREE_GROUPS)
        assert run(rfm, clusters=2).metrics["clusters"] == 2
        with pytest.raises(InsufficientData):
            run(customers([(12, (0, 100), (1, 9), (500.0, 200.0))]), clusters=5)
        monkeypatch.setattr(segmentation, "evaluate_k", lambda matrix, k: (np.arange(len(matrix)) % k, 0.1, 1.0))
        forced = run(rfm, clusters=4)
        assert forced.metrics["clusters"] == 4
        assert any("should not be relied on" in note for note in forced.result["notes"])


class TestSegmentNames:
    def test_names_follow_the_actual_medians(self):
        outcome = run(customers(THREE_GROUPS))
        by_label = {segment["label"]: segment for segment in outcome.result["segments"]}
        assert set(by_label) == {"High-value customers", "Recent customers", "Low-engagement customers"}

        high = by_label["High-value customers"]
        assert high["median_monetary"] > 4000 and high["median_frequency"] >= 15 and high["median_recency_days"] <= 20
        assert (high["levels"]["frequency"], high["levels"]["monetary"]) == ("high", "high")
        assert high["revenue_share"] > 0.8  # 30 of 90 customers bring in most of the revenue
        assert "spends about" in high["description"] and "x the median customer" in high["description"]

        recent = by_label["Recent customers"]
        assert recent["median_recency_days"] <= 4 and recent["levels"]["recency"] == "high"
        assert recent["median_monetary"] < 400  # recent, but not big spenders: the name does not claim otherwise

        lapsed = by_label["Low-engagement customers"]
        assert lapsed["median_recency_days"] >= 90 and lapsed["levels"]["recency"] == "low"
        assert "has not bought for longer than most" in lapsed["description"]

    def test_segment_figures_add_up(self):
        rfm = customers(THREE_GROUPS)
        segments = run(rfm).result["segments"]
        assert sum(s["customers"] for s in segments) == len(rfm)
        assert sum(s["customer_share"] for s in segments) == pytest.approx(1.0, abs=0.001)
        assert sum(s["revenue"] for s in segments) == pytest.approx(rfm["monetary"].sum(), abs=0.05)
        assert segments == sorted(segments, key=lambda s: -s["revenue"])

    @pytest.mark.parametrize(
        ("recency", "frequency", "monetary", "label"),
        [
            ("high", "high", "high", "High-value customers"),
            ("low", "high", "high", "Lapsed high-value customers"),
            ("typical", "typical", "high", "Big spenders"),
            ("typical", "high", "typical", "Frequent customers"),
            ("low", "high", "low", "Lapsed frequent customers"),
            ("high", "typical", "typical", "Recent customers"),
            ("low", "low", "low", "Low-engagement customers"),
            ("low", "typical", "typical", "Low-engagement customers"),
            ("typical", "low", "typical", "Occasional customers"),
            ("typical", "typical", "typical", "Typical customers"),
        ],
    )
    def test_label_rules(self, recency, frequency, monetary, label):
        assert segmentation.segment_label(recency, frequency, monetary) == label

    def test_a_group_is_only_called_high_when_it_is_clearly_above_the_median_customer(self):
        level = segmentation._level
        assert level(150, 100) == "high" and level(149, 100) == "typical" and level(66, 100) == "low"
        # For recency a smaller number of days is the better ("high") level.
        assert level(10, 30, lower_is_better=True) == "high" and level(60, 30, lower_is_better=True) == "low"
        assert level(0, 0) == "typical" and level(5, 0) == "high"

    def test_two_groups_with_the_same_name_are_told_apart(self):
        rfm = customers([(20, (0, 10), (20, 30), (9000.0, 300.0)), (20, (0, 10), (20, 30), (3000.0, 100.0)),
                         (40, (60, 120), (1, 2), (100.0, 20.0))])  # fmt: skip
        labels = [segment["label"] for segment in run(rfm, clusters=3).result["segments"]]
        assert "High-value customers (higher spend)" in labels and "High-value customers (lower spend)" in labels


class TestRfmOverview:
    def test_overview_and_top_customers(self):
        rfm = customers(THREE_GROUPS)
        outcome = run(rfm, unattributed_records=7)
        overview = outcome.result["rfm"]
        assert overview["customers"] == 90 and overview["reference_date"] == REFERENCE.isoformat()
        assert overview["frequency_basis"] == "transactions"
        assert overview["repeat_customers"] == int((rfm["frequency"] >= 2).sum())
        assert overview["monetary"]["median"] == pytest.approx(float(rfm["monetary"].median()), abs=0.01)
        assert overview["recency_days"]["min"] == float(rfm["recency"].min())
        top = outcome.result["top_customers"]
        assert len(top) == 10 and [row["monetary"] for row in top] == sorted((row["monetary"] for row in top), reverse=True)
        assert top[0]["monetary"] == pytest.approx(float(rfm["monetary"].max()), abs=0.01)
        assert {row["segment"] for row in top} == {"High-value customers"}
        assert "7 sales records have no Customer ID and are not part of this analysis." in outcome.result["notes"]
