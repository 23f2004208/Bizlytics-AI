"""Deterministic synthetic data for the Phase 3 (ML) tests.

Every generator is seeded, and the structure it plants (a weekly pattern, a spike,
two products that sell together, three kinds of customer) is stated here so tests
can assert that the models find exactly what was planted — and nothing else.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.services import feature_engineering_service as features

START = date(2026, 1, 5)  # a Monday
# Added to the level by weekday (Mon..Sun): a clear weekly rhythm with a quiet Sunday.
WEEKLY = np.array([0.0, 5.0, 8.0, 10.0, 20.0, 60.0, -100.0])


def daily_values(
    days: int, *, level: float = 500.0, trend: float = 0.0, weekly: bool = True, noise: float = 25.0, seed: int = 1
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    pattern = WEEKLY[t % 7] if weekly else 0.0
    return np.maximum(level + trend * t + pattern + rng.normal(0.0, noise, days), 0.0)


def series_from(values: np.ndarray | list[float], start: date = START) -> pd.Series:
    return features.daily_series((start + timedelta(days=i), float(value)) for i, value in enumerate(values))


def daily_sales(days: int, **options: Any) -> pd.Series:
    return series_from(daily_values(days, **options))


def day(offset: int) -> str:
    return (START + timedelta(days=offset)).isoformat()


# --- A sheet with everything: products, baskets, customers, a weekly rhythm, one spike -------

RETAIL_HEADERS = ["Date", "Transaction_ID", "Product", "Category", "Quantity", "Sales_Amount", "Customer_ID"]
RETAIL_PRICES = {
    "Coffee": ("Drinks", 3.0),
    "Muffin": ("Bakery", 2.5),
    "Bread": ("Bakery", 4.0),
    "Butter": ("Dairy", 3.5),
    "Milk": ("Dairy", 1.5),
    "Tea": ("Drinks", 2.0),
    "Jam": ("Pantry", 4.5),
}
# Planted: Coffee is usually bought with a Muffin, and Bread with Butter.
PLANTED_PAIRS = {frozenset({"Coffee", "Muffin"}), frozenset({"Bread", "Butter"})}
SPIKE_DAY = 61  # offset from START; a Saturday with roughly five times the usual transactions


def retail_sheet(days: int = 90, seed: int = 5) -> list[list[Any]]:
    """About 10 rows a day (under the 1,000-row test import limit for 90 days).

    * Weekly rhythm: more transactions on Friday and Saturday, fewer on Sunday.
    * Baskets: Coffee -> Muffin (80%), Bread -> Butter (75%); Milk, Tea and Jam are independent extras.
    * Customers: 8 regulars who buy most days, 30 occasional customers, and 12 who only bought in the first 3 weeks.
    * One spike on day ``SPIKE_DAY``.
    """
    rng = random.Random(seed)
    regulars = [f"R{n:02d}" for n in range(1, 9)]
    occasional = [f"O{n:02d}" for n in range(1, 31)]
    early_only = [f"E{n:02d}" for n in range(1, 13)]
    rows: list[list[Any]] = [list(RETAIL_HEADERS)]
    transaction = 0
    for offset in range(days):
        current = START + timedelta(days=offset)
        count = {4: 5, 5: 6, 6: 3}.get(current.weekday(), 4)
        if offset == SPIKE_DAY:
            count *= 5
        for _ in range(count):
            transaction += 1
            roll = rng.random()
            if offset < 21 and roll < 0.25:
                customer = rng.choice(early_only)
            elif roll < 0.6:
                customer = rng.choice(regulars)
            else:
                customer = rng.choice(occasional)
            basket: set[str] = set()
            kind = rng.random()
            if kind < 0.45:
                basket.add("Coffee")
                if rng.random() < 0.8:
                    basket.add("Muffin")
            elif kind < 0.85:
                basket.add("Bread")
                if rng.random() < 0.75:
                    basket.add("Butter")
            for extra in ("Milk", "Tea", "Jam"):
                if rng.random() < 0.12:
                    basket.add(extra)
            if not basket:
                basket.add("Milk")
            for product in sorted(basket):
                category, price = RETAIL_PRICES[product]
                quantity = rng.randint(1, 2)
                rows.append(
                    [current.isoformat(), f"TX{transaction:05d}", product, category, quantity, round(quantity * price, 2), customer]
                )
    return rows
