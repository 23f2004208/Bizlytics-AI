"""Market basket analysis: which products are bought together?

Pipeline::

    (transaction, product) pairs -> one boolean row per transaction
        -> frequent itemsets (Apriori or FP-Growth) -> association rules
        -> support / confidence / lift -> plain-language explanation

Definitions (Agrawal, Imielinski & Swami, 1993; lift is the "interest" measure of
Brin, Motwani, Ullman & Tsur, 1997):

* support(A -> B)    = share of all transactions that contain A and B
* confidence(A -> B) = support(A and B) / support(A)
* lift(A -> B)       = confidence(A -> B) / support(B); 1 means independent, above 1
  means the products appear together more often than chance would give.

Safeguards against inventing relationships:

* A pair must appear in at least ``MIN_ITEMSET_COUNT`` transactions, however small
  the dataset — two shared baskets are a coincidence, not a pattern.
* Rules need lift above 1 (default 1.1) as well as a minimum confidence.
* **Significance.** With many product pairs, some will show a high lift purely by
  chance (in a test on products generated independently, pairs with lift near 4
  appeared). Each frequent pair is therefore checked with a one-sided Fisher exact
  test of independence, and only pairs that pass at a 5% false-discovery rate
  (Benjamini-Hochberg) produce rules.
* Rules are between two products (A -> B). Longer rules such as "A and X -> B"
  mostly restate a pair rule with an unrelated product attached, on far fewer
  transactions.
* Every explanation states that the rule describes co-occurrence, not causation.

Apriori and FP-Growth find the same frequent itemsets; FP-Growth is used for larger
data because it avoids generating candidate itemsets. mlxtend's FP-Growth converts
the support threshold to a count with a float multiplication and can drop itemsets
that sit exactly on the threshold, so the threshold is always passed as "half a
transaction below the required count", which both algorithms round identically.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, fisher_exact

from app.services.feature_engineering_service import InsufficientData

with warnings.catch_warnings():
    # Importing mlxtend.frequent_patterns switches the process-wide warning filter to
    # "always" for DeprecationWarning; keep that side effect contained.
    from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

MIN_MULTI_ITEM_TRANSACTIONS = 10
MIN_ITEMSET_COUNT = 5
DEFAULT_MIN_SUPPORT = 0.01
DEFAULT_MIN_CONFIDENCE = 0.25
DEFAULT_MIN_LIFT = 1.1
MAX_ITEMSET_LENGTH = 2
# False-discovery rate allowed among the product pairs reported as associated.
SIGNIFICANCE = 0.05
# Only the most frequently sold products enter the search (keeps it fast and readable).
MAX_ITEMS = 200
MAX_RULES = 50
MAX_PAIRS = 20
# FP-Growth pays off once there are many transactions or many frequent products.
FPGROWTH_MIN_TRANSACTIONS = 2_000
FPGROWTH_MIN_ITEMS = 50

ALGORITHMS = {"apriori": "Apriori", "fpgrowth": "FP-Growth"}
NOT_CAUSAL = "This shows the products are bought together; it does not show that buying one causes buying the other."


@dataclass
class BasketOutcome:
    model_key: str
    model_name: str
    selection_reason: str
    parameters: dict[str, Any]
    metrics: dict[str, Any]
    result: dict[str, Any]


def _share(value: float, digits: int = 1) -> str:
    """A percentage as the UI shows it: '31.6%', '5%', '79%' (no trailing '.0')."""
    text = f"{value * 100:.{digits}f}"
    return f"{text.rstrip('0').rstrip('.') if '.' in text else text}%"


def _names(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def explain_rule(antecedents: list[str], consequents: list[str], support: float, confidence: float, lift: float,
                 count: int, transactions: int) -> str:  # fmt: skip
    before, after = _names(antecedents), _names(consequents)
    return (
        f"{_share(support)} of transactions ({count} of {transactions}) contain {before} together with {after}. "
        f"When a transaction includes {before}, it also includes {after} {_share(confidence, 0)} of the time, "
        f"{lift:.1f} times as often as {after} appears in transactions overall. {NOT_CAUSAL}"
    )


def required_count(transactions: int, min_support: float) -> int:
    """Smallest number of transactions an itemset must appear in."""
    return max(MIN_ITEMSET_COUNT, math.ceil(min_support * transactions - 1e-9))


def choose_algorithm(transactions: int, items: int) -> tuple[str, str]:
    if transactions >= FPGROWTH_MIN_TRANSACTIONS or items >= FPGROWTH_MIN_ITEMS:
        return "fpgrowth", (
            f"With {transactions} transactions and {items} frequently sold products, FP-Growth was used: it finds the "
            "same itemsets as Apriori without generating candidate combinations, which is faster on larger data."
        )
    return "apriori", (
        f"With {transactions} transactions and {items} frequently sold products the data is small enough for "
        "Apriori, the standard algorithm; FP-Growth would give the same itemsets."
    )


def one_hot(baskets: pd.DataFrame, min_count: int) -> tuple[pd.DataFrame, int, int, bool]:
    """Boolean transaction x product matrix restricted to products that can be frequent.

    Returns (matrix, transactions, distinct products, whether the product list was capped).
    A product in fewer than ``min_count`` transactions cannot be part of any frequent
    itemset (the Apriori principle), so dropping it changes nothing. Every transaction
    keeps its row, because support is a share of all transactions.
    """
    transaction_codes, transaction_ids = pd.factorize(baskets["transaction"])
    transactions = len(transaction_ids)
    counts = baskets["product"].value_counts()
    frequent = counts[counts >= min_count]
    capped = len(frequent) > MAX_ITEMS
    items = sorted(frequent.index[:MAX_ITEMS].tolist())
    position = {name: column for column, name in enumerate(items)}
    matrix = np.zeros((transactions, len(items)), dtype=bool)
    columns = baskets["product"].map(position).to_numpy(dtype="float64")
    known = ~np.isnan(columns)
    matrix[transaction_codes[known], columns[known].astype(int)] = True
    return pd.DataFrame(matrix, columns=items), transactions, int(len(counts)), capped


def association_p_value(both: int, first: int, second: int, transactions: int) -> float:
    """Chance of seeing at least ``both`` shared transactions if the two products were unrelated.

    One-sided Fisher exact test on the 2x2 table of transactions with / without each
    product. Exact, so it stays valid for the small counts typical of a shop's data.
    """
    table = [[both, first - both], [second - both, transactions - first - second + both]]
    return float(fisher_exact(table, alternative="greater").pvalue)


def significant_pairs(found: list[dict[str, Any]], transactions: int) -> dict[frozenset[str], float]:
    """Frequent pairs whose association survives a 5% false-discovery rate, with adjusted p-values."""
    counts = {row["itemsets"]: int(round(row["support"] * transactions)) for row in found}
    pairs = [itemset for itemset in counts if len(itemset) == 2]
    if not pairs:
        return {}
    raw = []
    for pair in pairs:
        first, second = (frozenset([item]) for item in pair)
        raw.append(association_p_value(counts[pair], counts[first], counts[second], transactions))
    adjusted = false_discovery_control(raw, method="bh")
    return {pair: float(p) for pair, p in zip(pairs, adjusted, strict=True) if p <= SIGNIFICANCE}


def mine_itemsets(matrix: pd.DataFrame, min_count: int, algorithm: str) -> pd.DataFrame:
    """Frequent itemsets (support, itemsets) appearing in at least ``min_count`` transactions."""
    threshold = (min_count - 0.5) / len(matrix)
    miner = apriori if algorithm == "apriori" else fpgrowth
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return miner(matrix, min_support=threshold, use_colnames=True, max_len=MAX_ITEMSET_LENGTH)


def run(
    baskets: pd.DataFrame,
    *,
    min_support: float | None = None,
    min_confidence: float | None = None,
    min_lift: float | None = None,
    algorithm: str = "auto",
) -> BasketOutcome:
    """Mine association rules from (transaction, product) pairs.

    Raises ``InsufficientData`` when too few transactions contain two or more products.
    """
    if algorithm != "auto" and algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    min_confidence = DEFAULT_MIN_CONFIDENCE if min_confidence is None else min_confidence
    min_lift = DEFAULT_MIN_LIFT if min_lift is None else min_lift
    requested_support = DEFAULT_MIN_SUPPORT if min_support is None else min_support

    baskets = baskets.drop_duplicates()
    sizes = baskets.groupby("transaction")["product"].count()
    multi_item = int((sizes >= 2).sum())
    if multi_item < MIN_MULTI_ITEM_TRANSACTIONS:
        raise InsufficientData(
            f"Needs at least {MIN_MULTI_ITEM_TRANSACTIONS} transactions containing two or more products; "
            f"this dataset has {multi_item}."
        )
    transactions = int(len(sizes))
    min_count = required_count(transactions, requested_support)
    matrix, transactions, products, capped = one_hot(baskets, min_count)

    notes: list[str] = []
    if min_count / transactions > requested_support + 1e-12:
        notes.append(
            f"A combination must appear in at least {MIN_ITEMSET_COUNT} transactions to count, so the minimum "
            f"support used was {_share(min_count / transactions)}."
        )
    if capped:
        notes.append(f"Only the {MAX_ITEMS} most frequently sold products were searched for combinations.")

    chosen, reason = choose_algorithm(transactions, matrix.shape[1])
    if algorithm != "auto":
        chosen, reason = algorithm, f"You chose {ALGORITHMS[algorithm]}."

    found = mine_itemsets(matrix, min_count, chosen).to_dict("records") if matrix.shape[1] >= 2 else []
    itemsets = pd.DataFrame(found, columns=["support", "itemsets"])
    supports = {row["itemsets"]: float(row["support"]) for row in found}
    proven = significant_pairs(found, transactions)
    pair_rows = sorted((row for row in found if len(row["itemsets"]) == 2), key=lambda row: -row["support"])
    pairs = []
    for row in pair_rows[:MAX_PAIRS]:
        first, second = (frozenset([item]) for item in row["itemsets"])
        pairs.append(
            {
                "items": sorted(row["itemsets"]),
                "support": round(float(row["support"]), 4),
                "count": int(round(row["support"] * transactions)),
                "lift": round(float(row["support"]) / (supports[first] * supports[second]), 3),
                "significant": row["itemsets"] in proven,
            }
        )

    rules: list[dict[str, Any]] = []
    by_chance = 0
    if pair_rows:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # certainty divides by zero when a product is in every basket
            mined = association_rules(itemsets, num_itemsets=transactions, metric="lift", min_threshold=min_lift)
        mined = mined[mined["confidence"] >= min_confidence]
        mined = mined.sort_values(["lift", "confidence", "support"], ascending=False)
        for row in mined.to_dict("records"):
            pair = row["antecedents"] | row["consequents"]
            if pair not in proven:
                by_chance += 1
                continue
            antecedents, consequents = sorted(row["antecedents"]), sorted(row["consequents"])
            support, confidence, lift = float(row["support"]), float(row["confidence"]), float(row["lift"])
            count = int(round(support * transactions))
            rules.append(
                {
                    "antecedents": antecedents,
                    "consequents": consequents,
                    "support": round(support, 4),
                    "confidence": round(confidence, 4),
                    "lift": round(lift, 3),
                    "count": count,
                    "antecedent_support": round(float(row["antecedent support"]), 4),
                    "consequent_support": round(float(row["consequent support"]), 4),
                    "p_value": proven[pair],
                    "explanation": explain_rule(antecedents, consequents, support, confidence, lift, count, transactions),
                }
            )
    total_rules = len(rules)
    if by_chance:
        notes.append(
            f"{by_chance} rule(s) met the support, confidence and lift thresholds but were left out: with this many "
            "transactions their pattern could be a coincidence (Fisher's exact test, 5% false-discovery rate)."
        )
    if not rules:
        notes.append(
            "No product pair is bought together reliably more often than chance in this dataset. "
            "That is a real result, not a failure."
        )
    elif total_rules > MAX_RULES:
        notes.append(f"Showing the {MAX_RULES} strongest of {total_rules} rules.")

    return BasketOutcome(
        model_key=chosen,
        model_name=ALGORITHMS[chosen],
        selection_reason=reason,
        parameters={
            "min_support": round(min_count / transactions, 6),
            "min_count": min_count,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
            "max_itemset_length": MAX_ITEMSET_LENGTH,
            "significance": SIGNIFICANCE,
        },
        metrics={
            "transactions": transactions,
            "multi_item_transactions": multi_item,
            "products": products,
            "frequent_products": int(matrix.shape[1]),
            "frequent_itemsets": int(len(itemsets)),
            "pairs_tested": len(pair_rows),
            "pairs_significant": len(proven),
            "rules": total_rules,
            "max_lift": max((rule["lift"] for rule in rules), default=None),
            "max_confidence": max((rule["confidence"] for rule in rules), default=None),
        },
        result={
            "rules": rules[:MAX_RULES],
            "frequent_pairs": pairs,
            "transactions": transactions,
            "multi_item_transactions": multi_item,
            "average_basket_size": round(float(sizes.mean()), 2),
            "caveat": NOT_CAUSAL,
            "notes": notes,
        },
    )
