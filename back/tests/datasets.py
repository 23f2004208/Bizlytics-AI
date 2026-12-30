"""Realistic, deterministic sample sheets used across the Phase 2 tests.

Expected totals are computed from the generated rows themselves (an independent
oracle), never copied from the code under test.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

BAKERY_PRODUCTS = [
    ("Sourdough Loaf", "Bread", 6.50),
    ("Baguette", "Bread", 4.00),
    ("Rye Bread", "Bread", 7.25),
    ("Croissant", "Pastry", 3.25),
    ("Pain au Chocolat", "Pastry", 3.75),
    ("Cinnamon Roll", "Pastry", 4.75),
    ("Blueberry Muffin", "Cakes", 3.50),
    ("Carrot Cake Slice", "Cakes", 5.00),
    ("Espresso", "Beverages", 2.75),
    ("Latte", "Beverages", 4.25),
]

STATIONERY_PRODUCTS = [
    ("Notebook A5", "Paper", 3.20),
    ("Notebook A4", "Paper", 4.50),
    ("Printer Paper Ream", "Paper", 6.90),
    ("Gel Pen Blue", "Writing", 1.20),
    ("Fountain Pen", "Writing", 24.00),
    ("Highlighter Set", "Writing", 5.40),
    ("Stapler", "Office", 8.75),
    ("Sticky Notes", "Office", 2.30),
    ("Desk Organizer", "Office", 15.00),
]

BAKERY_HEADERS = ["Date", "Transaction_ID", "Product", "Category", "Quantity", "Sales_Amount"]
STATIONERY_HEADERS = ["Date", "Transaction_ID", "Product", "Category", "Quantity", "Sales_Amount", "Customer_ID"]


def bakery_sheet(days: int = 45, start: date = date(2026, 1, 1), seed: int = 7) -> list[list[Any]]:
    """Day-first dates ("05/01/2026"), as an en_IN Google Sheet would display them."""
    rng = random.Random(seed)
    rows: list[list[Any]] = [list(BAKERY_HEADERS)]
    transaction = 1000
    for offset in range(days):
        day = start + timedelta(days=offset)
        for _ in range(rng.randint(3, 6)):
            transaction += 1
            for name, category, price in rng.sample(BAKERY_PRODUCTS, rng.randint(1, 3)):
                quantity = rng.randint(1, 4)
                rows.append([day.strftime("%d/%m/%Y"), f"T{transaction}", name, category, quantity, round(quantity * price, 2)])
    return rows


def stationery_sheet(days: int = 60, start: date = date(2026, 1, 1), seed: int = 11) -> list[list[Any]]:
    """ISO dates and a Customer_ID column (30 regular customers)."""
    rng = random.Random(seed)
    customers = [f"C{n:03d}" for n in range(1, 31)]
    rows: list[list[Any]] = [list(STATIONERY_HEADERS)]
    transaction = 5000
    for offset in range(days):
        day = start + timedelta(days=offset)
        for _ in range(rng.randint(2, 5)):
            transaction += 1
            customer = rng.choice(customers)
            for name, category, price in rng.sample(STATIONERY_PRODUCTS, rng.randint(1, 3)):
                quantity = rng.randint(1, 5)
                rows.append(
                    [day.isoformat(), f"INV-{transaction}", name, category, quantity, round(quantity * price, 2), customer]
                )
    return rows


MESSY_HEADERS = ["Order Date", "Invoice #", "Item Name", "Product Category", "Qty", "Unit Price", "Total Amount (₹)", "Store"]
MESSY_SHEET: list[list[Any]] = [
    MESSY_HEADERS,
    ["05/01/2026", "B-1", "Paneer Puff", "Snacks", 2, 25, "₹50.00", "Pune"],
    ["05/01/2026", "B-1", "Masala Chai", "beverages", 1, 15, "₹15.00", "Pune"],
    ["05/01/2026", "B-1", "Masala Chai", "beverages", 1, 15, "₹15.00", "Pune"],  # exact duplicate of row 3
    ["06/01/2026", "B-2", "Cream Roll", "Snacks ", "N/A", 30, "₹30.00", "Mumbai"],  # bad quantity, kept
    ["31/02/2026", "B-3", "Paneer Puff", "Snacks", 1, 25, "₹25.00", "Pune"],  # impossible date
    ["", "B-4", "Veg Sandwich", "Snacks", 1, 60, "₹60.00", "Pune"],  # missing date
    ["07/01/2026", "B-5", "Veg Sandwich", "snacks", 1, 60, "", "Mumbai"],  # missing amount
    ["07/01/2026", "B-6", "Birthday Cake", "Cakes", 1, "1,23,456", "₹1,23,456.00", "Mumbai"],  # Indian grouping
    ["13/01/2026", "B-7", "Masala Chai", "Beverages", 3, 15, "₹45.00", ""],  # day-first evidence; no store
    ["14/01/2026", "B-8", "Cream Roll", "Snacks", 1, 30, "(₹30.00)", "Pune"],  # refund
    ["15/01/2026", "B-9", "Samosa", "Snacks", 2, 12, "abc", "Pune"],  # invalid amount
]
# Row numbers are sheet rows: header is row 1, so data starts at row 2.
MESSY_EXPECTED = {
    "received": 11,
    "duplicates": 1,  # row 4
    "invalid": 4,  # rows 6 (bad date), 7 (no date), 8 (no amount), 12 (amount "abc")
    "accepted": 6,  # rows 2, 3, 5, 9, 10, 11
    "revenue": 50.0 + 15.0 + 30.0 + 123456.0 + 45.0 - 30.0,
}


def totals(rows: list[list[Any]], *, amount: int, transaction: int | None = None, quantity: int | None = None,
           product: int | None = None, customer: int | None = None) -> dict[str, Any]:  # fmt: skip
    data = rows[1:]
    return {
        "records": len(data),
        "revenue": round(sum(row[amount] for row in data), 2),
        "transactions": len({row[transaction] for row in data}) if transaction is not None else None,
        "quantity": sum(row[quantity] for row in data) if quantity is not None else None,
        "products": len({row[product] for row in data}) if product is not None else None,
        "customers": len({row[customer] for row in data}) if customer is not None else None,
    }
