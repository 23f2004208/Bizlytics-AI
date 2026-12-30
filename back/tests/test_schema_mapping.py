"""Column detection and schema mapping."""

from __future__ import annotations

import pytest

from app.services.ingestion_service import analyze_sheet_values
from app.services.profiling_service import RawDataset, profile_dataset
from app.services.schema_mapping import (
    FIELD_RULES,
    MappingError,
    missing_required,
    name_score,
    resolve_mapping,
)
from app.services.value_parsing import normalize_column_name
from tests.datasets import MESSY_SHEET, bakery_sheet, stationery_sheet


def mapped(values, overrides=None, locale=None):
    structure = analyze_sheet_values(values, max_rows=100_000, max_columns=100)
    dataset = RawDataset([c.name for c in structure.columns], [(r.row_number, r.values) for r in structure.rows])
    profile = profile_dataset(dataset, locale)
    return resolve_mapping([column.evidence() for column in profile.columns], overrides)


def columns_of(mappings):
    return {name: m.column for name, m in mappings.items() if m.detected}


class TestNameScoring:
    @pytest.mark.parametrize(
        ("header", "field_name"),
        [
            ("Sales_Amount", "sales_amount"),
            ("Revenue", "sales_amount"),
            ("Net Sales", "sales_amount"),
            ("Invoice Amount", "sales_amount"),
            ("Total", "sales_amount"),
            ("Qty", "quantity"),
            ("Units Sold", "quantity"),
            ("Item Name", "product"),
            ("Article", "product"),
            ("Order Date", "date"),
            ("Transaction Date", "date"),
            ("Txn ID", "transaction_id"),
            ("Invoice #", "transaction_id"),
            ("Cust ID", "customer_id"),
            ("Disc Amt", "discount"),
            ("Branch", "location"),
            ("Product Category", "category"),
        ],
    )
    def test_common_headers(self, header, field_name):
        score, _ = name_score(normalize_column_name(header), FIELD_RULES[field_name])
        assert score >= 0.75

    @pytest.mark.parametrize(
        ("header", "field_name"),
        [
            ("Discount Amount", "sales_amount"),  # an amount, but of discount
            ("Unit Price", "sales_amount"),
            ("Total Qty", "sales_amount"),
            ("Order Date", "transaction_id"),
            ("Product Category", "product"),
            ("Delivery Date", "date"),
        ],
    )
    def test_penalties_prevent_wrong_matches(self, header, field_name):
        score, _ = name_score(normalize_column_name(header), FIELD_RULES[field_name])
        assert score < 0.5

    def test_typos_and_run_together_words(self):
        assert name_score("quantitiy", FIELD_RULES["quantity"])[0] == 0.7
        assert name_score("salesamount", FIELD_RULES["sales_amount"])[0] == 1.0


class TestResolveMapping:
    def test_bakery_columns(self):
        assert columns_of(mapped(bakery_sheet(days=5))) == {
            "date": "Date",
            "transaction_id": "Transaction_ID",
            "product": "Product",
            "category": "Category",
            "quantity": "Quantity",
            "sales_amount": "Sales_Amount",
        }

    def test_stationery_adds_customer(self):
        result = columns_of(mapped(stationery_sheet(days=5)))
        assert result["customer_id"] == "Customer_ID"
        assert "customer_id" not in columns_of(mapped(bakery_sheet(days=5)))

    def test_differently_named_messy_headers(self):
        assert columns_of(mapped(MESSY_SHEET)) == {
            "date": "Order Date",
            "transaction_id": "Invoice #",
            "product": "Item Name",
            "category": "Product Category",
            "quantity": "Qty",
            "unit_price": "Unit Price",
            "sales_amount": "Total Amount (₹)",
            "location": "Store",
        }

    def test_each_column_is_used_once_and_best_score_wins(self):
        result = mapped([["Product", "Product ID", "Date", "Amount"], ["Latte", "P-1", "2026-01-05", 4.25]] * 1)
        assert result["product"].column == "Product"
        assert columns_of(result).get("transaction_id") is None

    def test_header_matching_requires_compatible_values(self):
        # "Sales" contains text, so it can't be the sales amount.
        result = mapped([["Date", "Sales", "Revenue"], ["2026-01-05", "Rahul", 120], ["2026-01-06", "Asha", 80]])
        assert result["sales_amount"].column == "Revenue"
        assert result["sales_amount"].candidates[0]["column"] == "Revenue"

    def test_date_column_found_by_content_when_unnamed(self):
        result = mapped([["When", "Revenue"], ["2026-01-05", 10], ["2026-01-06", 12]])
        assert result["date"].column == "When"
        assert result["date"].reason == "Values are dates"

    def test_day_of_month_numbers_are_not_dates(self):
        result = mapped([["Day", "Revenue"], [5, 10], [6, 12], [7, 9]])
        assert not result["date"].detected
        assert missing_required(result) == ["date"]

    def test_sales_amount_is_derived_from_quantity_and_unit_price(self):
        result = mapped([["Date", "Item", "Qty", "Rate"], ["2026-01-05", "Pen", 2, 1.5]])
        assert result["sales_amount"].method == "derived"
        assert "Quantity × Unit Price" in result["sales_amount"].reason
        assert missing_required(result) == []

    def test_missing_required_fields_are_reported(self):
        result = mapped([["Product", "Category"], ["Pen", "Writing"]])
        assert missing_required(result) == ["date", "sales_amount"]


class TestOverrides:
    values = [["Day", "Value", "Notes"], ["2026-01-05", 10, "ok"], ["2026-01-06", 12, "x"]]

    def test_manual_choice_wins_and_auto_fills_the_rest(self):
        result = mapped(self.values, {"sales_amount": "Value"})
        assert (result["sales_amount"].column, result["sales_amount"].method) == ("Value", "manual")
        assert result["date"].column == "Day"

    def test_field_can_be_turned_off(self):
        result = mapped(self.values, {"date": None})
        assert not result["date"].detected
        assert result["date"].reason == "Turned off manually."

    def test_auto_mapping_never_reuses_a_manually_chosen_column(self):
        result = mapped([["Revenue", "Total", "Date"], [5, 6, "2026-01-05"]], {"discount": "Revenue"})
        assert result["discount"].column == "Revenue"
        assert result["sales_amount"].column == "Total"

    @pytest.mark.parametrize(
        "overrides",
        [{"unknown_field": "Value"}, {"sales_amount": "No Such Column"}, {"sales_amount": "Value", "quantity": "Value"}],
    )
    def test_invalid_overrides_are_rejected(self, overrides):
        with pytest.raises(MappingError):
            mapped(self.values, overrides)
