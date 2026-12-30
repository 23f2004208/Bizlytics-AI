"""Market basket analysis, checked against brute-force counting of the baskets."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom

from app.services import market_basket_service as basket
from app.services.feature_engineering_service import InsufficientData


def frame(baskets: list[set[str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"transaction": f"T{i:04d}", "product": item} for i, items in enumerate(baskets) for item in sorted(items)]
    )


def planted(count: int = 300, seed: int = 2) -> list[set[str]]:
    """Coffee -> Muffin and Bread -> Butter are planted; Milk, Eggs, Tea and Jam are independent."""
    rng = np.random.default_rng(seed)
    baskets = []
    for _ in range(count):
        items: set[str] = set()
        if rng.random() < 0.4:
            items |= {"Bread", "Butter"} if rng.random() < 0.8 else {"Bread"}
        if rng.random() < 0.3:
            items.add("Coffee")
            if rng.random() < 0.7:
                items.add("Muffin")
        for extra in ("Milk", "Eggs", "Tea", "Jam"):
            if rng.random() < 0.15:
                items.add(extra)
        baskets.append(items or {"Milk"})
    return baskets


def count_by_hand(baskets: list[set[str]]) -> tuple[dict[frozenset[str], int], int]:
    """Occurrences of every single product and every pair, by direct counting."""
    counts: dict[frozenset[str], int] = defaultdict(int)
    for items in baskets:
        for item in items:
            counts[frozenset([item])] += 1
        for pair in combinations(sorted(items), 2):
            counts[frozenset(pair)] += 1
    return counts, len(baskets)


class TestFrequentItemsets:
    @pytest.mark.parametrize("algorithm", ["apriori", "fpgrowth"])
    def test_supports_equal_brute_force_counts(self, algorithm):
        baskets = planted()
        counts, total = count_by_hand(baskets)
        matrix, transactions, products, _ = basket.one_hot(frame(baskets), min_count=5)
        found = {row["itemsets"]: row["support"] for row in basket.mine_itemsets(matrix, 5, algorithm).to_dict("records")}

        expected = {itemset: count / total for itemset, count in counts.items() if count >= 5}
        assert transactions == total == 300 and products == 8
        assert set(found) == set(expected)
        for itemset, support in expected.items():
            assert found[itemset] == pytest.approx(support)

    def test_apriori_and_fp_growth_agree(self):
        matrix, *_ = basket.one_hot(frame(planted(seed=3)), min_count=5)
        first = {row["itemsets"]: row["support"] for row in basket.mine_itemsets(matrix, 5, "apriori").to_dict("records")}
        second = {row["itemsets"]: row["support"] for row in basket.mine_itemsets(matrix, 5, "fpgrowth").to_dict("records")}
        assert first == pytest.approx(second)

    def test_an_itemset_exactly_on_the_threshold_is_kept_by_both_algorithms(self):
        """7 of 25 = 0.28, but 0.28 * 25 is 7.000000000000001 in floating point; mlxtend's
        FP-Growth rounds that up to 8 and silently drops the pair. Passing the threshold
        half a transaction lower keeps both algorithms exact."""
        baskets = [{"A", "B"}] * 7 + [{"C"}] * 18
        matrix, *_ = basket.one_hot(frame(baskets), min_count=7)
        for algorithm in ("apriori", "fpgrowth"):
            found = {row["itemsets"] for row in basket.mine_itemsets(matrix, 7, algorithm).to_dict("records")}
            assert frozenset({"A", "B"}) in found, algorithm
        # ...and one fewer occurrence is correctly excluded.
        matrix, *_ = basket.one_hot(frame([{"A", "B"}] * 6 + [{"C"}] * 19), min_count=7)
        assert frozenset({"A", "B"}) not in {
            row["itemsets"] for row in basket.mine_itemsets(matrix, 7, "fpgrowth").to_dict("records")
        }

    def test_minimum_count(self):
        assert basket.required_count(300, 0.01) == basket.MIN_ITEMSET_COUNT == 5  # 3 would be a coincidence
        assert basket.required_count(2000, 0.01) == 20
        assert basket.required_count(25, 0.28) == 7

    def test_products_too_rare_to_matter_are_dropped_but_every_transaction_still_counts(self):
        baskets = [{"A", "B"}] * 10 + [{"A", "Rare"}] * 2 + [{"C"}] * 8
        matrix, transactions, products, capped = basket.one_hot(frame(baskets), min_count=5)
        assert list(matrix.columns) == ["A", "B", "C"] and len(matrix) == transactions == 20
        assert products == 4 and capped is False
        assert matrix["A"].sum() == 12 and matrix.dtypes.unique().tolist() == [np.dtype(bool)]


class TestAssociationRules:
    def test_support_confidence_and_lift_equal_the_definitions(self):
        baskets = planted()
        counts, total = count_by_hand(baskets)
        outcome = basket.run(frame(baskets))
        assert outcome.result["rules"]
        for rule in outcome.result["rules"]:
            (a,), (b,) = rule["antecedents"], rule["consequents"]
            both, first, second = counts[frozenset({a, b})], counts[frozenset({a})], counts[frozenset({b})]
            assert rule["count"] == both
            assert rule["support"] == pytest.approx(both / total, abs=1e-4)
            assert rule["confidence"] == pytest.approx(both / first, abs=1e-4)
            assert rule["lift"] == pytest.approx((both / first) / (second / total), abs=1e-3)
            assert rule["antecedent_support"] == pytest.approx(first / total, abs=1e-4)

    def test_the_planted_pairs_are_found_and_nothing_else(self):
        outcome = basket.run(frame(planted()))
        pairs = {frozenset(rule["antecedents"]) | frozenset(rule["consequents"]) for rule in outcome.result["rules"]}
        assert pairs == {frozenset({"Coffee", "Muffin"}), frozenset({"Bread", "Butter"})}
        assert len(outcome.result["rules"]) == 4  # both directions of each pair
        assert all(rule["lift"] > 1.1 and rule["confidence"] >= 0.25 and rule["p_value"] <= 0.05 for rule in outcome.result["rules"])
        lifts = [rule["lift"] for rule in outcome.result["rules"]]
        assert lifts == sorted(lifts, reverse=True)

    def test_independent_products_produce_no_rules(self):
        rng = np.random.default_rng(4)
        baskets = [{item for item in "ABCDEFGH" if rng.random() < 0.3} or {"A"} for _ in range(400)]
        outcome = basket.run(frame(baskets))
        assert outcome.result["rules"] == [] and outcome.metrics["rules"] == 0
        assert any("No product pair is bought together reliably more often than chance" in note for note in outcome.result["notes"])
        # The pairs still exist as plain frequencies, and are not presented as associations.
        assert outcome.result["frequent_pairs"] and not any(pair["significant"] for pair in outcome.result["frequent_pairs"])

    def test_chance_patterns_that_pass_the_thresholds_are_filtered_out(self):
        """Without the significance test, independent products do yield "rules" with a high lift."""
        rng = np.random.default_rng(5)
        baskets = [{item for item in "ABCDEFGHIJKL" if rng.random() < 0.12} or {"A"} for _ in range(250)]
        outcome = basket.run(frame(baskets), min_confidence=0.05, min_lift=1.2)
        assert outcome.result["rules"] == []
        assert any("were left out" in note and "coincidence" in note for note in outcome.result["notes"])

    def test_p_value_is_the_hypergeometric_tail(self):
        # 300 transactions; A in 90, B in 60, both in 40. P(X >= 40) for X ~ Hypergeom(300, 90, 60).
        assert basket.association_p_value(40, 90, 60, 300) == pytest.approx(hypergeom.sf(39, 300, 90, 60))
        # Exactly the number expected under independence (90 * 60 / 300 = 18) is not evidence of anything.
        assert basket.association_p_value(18, 90, 60, 300) > 0.4

    def test_thresholds_are_respected_and_reported(self):
        baskets = planted()
        strict = basket.run(frame(baskets), min_confidence=0.9)
        assert all(rule["confidence"] >= 0.9 for rule in strict.result["rules"]) and len(strict.result["rules"]) == 2
        assert strict.parameters["min_confidence"] == 0.9
        assert basket.run(frame(baskets), min_lift=10).result["rules"] == []
        defaults = basket.run(frame(baskets)).parameters
        assert defaults == {**defaults, "min_count": 5, "min_confidence": 0.25, "min_lift": 1.1, "max_itemset_length": 2}
        assert defaults["min_support"] == pytest.approx(5 / 300, abs=1e-6)

    def test_a_tiny_support_request_cannot_go_below_five_transactions(self):
        outcome = basket.run(frame(planted()), min_support=0.001)
        assert outcome.parameters["min_count"] == 5
        assert any("at least 5 transactions" in note for note in outcome.result["notes"])


class TestAlgorithmChoiceAndOutput:
    def test_small_data_uses_apriori_large_data_fp_growth(self):
        assert basket.choose_algorithm(300, 8)[0] == "apriori"
        assert basket.choose_algorithm(5000, 8)[0] == "fpgrowth"
        assert basket.choose_algorithm(300, 80)[0] == "fpgrowth"
        outcome = basket.run(frame(planted()))
        assert (outcome.model_key, outcome.model_name) == ("apriori", "Apriori")
        assert "small enough for Apriori" in outcome.selection_reason

    def test_both_algorithms_give_the_same_rules(self):
        baskets = frame(planted())
        first, second = basket.run(baskets, algorithm="apriori"), basket.run(baskets, algorithm="fpgrowth")
        assert second.model_name == "FP-Growth" and second.selection_reason == "You chose FP-Growth."
        strip = lambda rules: [{k: v for k, v in rule.items() if k != "p_value"} for rule in rules]  # noqa: E731
        assert strip(first.result["rules"]) == strip(second.result["rules"])

    def test_explanations_are_plain_language_and_never_claim_causation(self):
        outcome = basket.run(frame(planted()))
        rule = next(r for r in outcome.result["rules"] if r["antecedents"] == ["Bread"])
        text = rule["explanation"]
        assert f"({rule['count']} of 300) contain Bread together with Butter" in text
        assert "When a transaction includes Bread, it also includes Butter" in text
        # The sentence quotes the same figures the rule carries, at the precision the UI shows them.
        assert text.startswith(f"{round(rule['support'] * 100, 1):g}% of transactions")
        assert f"also includes Butter {round(rule['confidence'] * 100):d}% of the time" in text
        assert f"{rule['lift']:.1f} times as often as Butter appears in transactions overall" in text
        assert text.endswith("it does not show that buying one causes buying the other.")
        for item in outcome.result["rules"]:
            assert "does not show that buying one causes" in item["explanation"]
            assert not any(word in item["explanation"].lower() for word in ("because", "leads to", "drives", "makes customers"))
        assert outcome.result["caveat"] == basket.NOT_CAUSAL

    @pytest.mark.parametrize(
        ("value", "digits", "text"),
        [(0.3163, 1, "31.6%"), (0.05, 1, "5%"), (0.012, 1, "1.2%"), (1.0, 0, "100%"), (0.7927, 0, "79%"), (0.1, 1, "10%")],
    )
    def test_percentages_read_naturally(self, value, digits, text):
        assert basket._share(value, digits) == text

    def test_summary_metrics(self):
        baskets = planted()
        outcome = basket.run(frame(baskets))
        multi = sum(1 for items in baskets if len(items) >= 2)
        assert outcome.metrics == {
            **outcome.metrics, "transactions": 300, "multi_item_transactions": multi, "products": 8,
            "pairs_significant": 2, "rules": 4,
        }  # fmt: skip
        assert outcome.result["average_basket_size"] == pytest.approx(sum(len(items) for items in baskets) / 300, abs=0.01)
        assert outcome.metrics["max_lift"] == max(rule["lift"] for rule in outcome.result["rules"])

    def test_duplicate_lines_of_the_same_product_count_once_per_transaction(self):
        baskets = frame(planted())
        doubled = pd.concat([baskets, baskets], ignore_index=True)
        assert basket.run(doubled).result["rules"] == basket.run(baskets).result["rules"]

    def test_too_few_multi_product_transactions(self):
        with pytest.raises(InsufficientData) as error:
            basket.run(frame([{"A", "B"}] * 4 + [{"A"}] * 50))
        assert error.value.reason == (
            "Needs at least 10 transactions containing two or more products; this dataset has 4."
        )

    def test_unknown_algorithm(self):
        with pytest.raises(ValueError):
            basket.run(frame(planted()), algorithm="eclat")
