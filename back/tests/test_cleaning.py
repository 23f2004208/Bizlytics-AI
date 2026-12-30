"""Profiling, cleaning, validation, quarantine and the quality score."""

from __future__ import annotations

from datetime import date

import pytest

from app.services.cleaning_service import clean_dataset
from app.services.ingestion_service import analyze_sheet_values
from app.services.profiling_service import RawDataset, count_duplicate_rows, profile_dataset
from app.services.quality_service import health_label, summarize_quality
from app.services.schema_mapping import resolve_mapping
from tests.datasets import MESSY_EXPECTED, MESSY_SHEET, bakery_sheet, stationery_sheet

TODAY = date(2026, 10, 6)


def run(values, locale=None, overrides=None, today=TODAY):
    structure = analyze_sheet_values(values, max_rows=100_000, max_columns=100)
    dataset = RawDataset([c.name for c in structure.columns], [(r.row_number, r.values) for r in structure.rows])
    profile = profile_dataset(dataset, locale)
    mappings = resolve_mapping([c.evidence() for c in profile.columns], overrides)
    return profile, mappings, clean_dataset(dataset, mappings, locale, today=today)


class TestProfiling:
    def test_column_statistics_and_roles(self):
        profile, _, _ = run(stationery_sheet(days=20))
        by_name = {c.name: c for c in profile.columns}

        quantity = by_name["Quantity"]
        assert quantity.inferred_type == "integer"
        assert quantity.numeric_ratio == 1.0
        assert 1 <= quantity.numeric_stats["min"] <= quantity.numeric_stats["max"] <= 5
        assert quantity.role_candidates[0]["field"] == "quantity"

        date_column = by_name["Date"]
        assert date_column.date_ratio == 1.0
        assert date_column.date_range == {"min": "2026-01-01", "max": "2026-01-20"}

        assert by_name["Category"].is_categorical
        assert {v["value"] for v in by_name["Category"].top_values} == {"Paper", "Writing", "Office"}
        assert by_name["Transaction_ID"].is_identifier
        assert by_name["Customer_ID"].is_identifier
        assert not by_name["Sales_Amount"].is_identifier
        assert profile.columns_with_role("customer_id") == ["Customer_ID"]

    def test_missing_values_and_duplicates_are_counted(self):
        profile, _, _ = run(MESSY_SHEET)
        assert profile.row_count == 11
        assert profile.duplicate_row_count == 1
        assert profile.missing_cell_count == 3  # empty date, empty amount, empty store
        store = next(c for c in profile.columns if c.name == "Store")
        assert (store.missing, store.non_empty) == (1, 10)

    def test_duplicate_detection_ignores_whitespace_only_differences(self):
        assert count_duplicate_rows([(2, ["a", 1]), (3, ["a ", 1]), (4, ["b", 1])]) == 1


class TestCleaningMessySheet:
    def test_row_accounting(self):
        _, _, result = run(MESSY_SHEET)
        assert result.rows_received == MESSY_EXPECTED["received"]
        assert result.duplicate_rows == MESSY_EXPECTED["duplicates"]
        assert result.invalid_records == MESSY_EXPECTED["invalid"]
        assert result.rows_accepted == MESSY_EXPECTED["accepted"]
        assert result.rows_received == result.rows_accepted + result.rows_rejected
        assert round(sum(r.sales_amount for r in result.accepted), 2) == MESSY_EXPECTED["revenue"]

    def test_rejected_rows_keep_their_values_and_reasons(self):
        _, _, result = run(MESSY_SHEET)
        rejected = {row.row_number: row for row in result.rejected}
        assert [r["code"] for r in rejected[4].reasons] == ["DUPLICATE_ROW"]
        assert rejected[4].duplicate_of_row == 3
        assert [r["code"] for r in rejected[6].reasons] == ["INVALID_DATE"]  # 31 February
        assert [r["code"] for r in rejected[7].reasons] == ["MISSING_DATE"]
        assert [r["code"] for r in rejected[8].reasons] == ["MISSING_SALES_AMOUNT"]
        assert [r["code"] for r in rejected[12].reasons] == ["INVALID_SALES_AMOUNT"]
        assert rejected[12].values == MESSY_SHEET[11]  # untouched raw values

    def test_values_are_normalized(self):
        _, _, result = run(MESSY_SHEET)
        rows = {row.row_number: row for row in result.accepted}
        assert rows[2].sale_date == date(2026, 1, 5)  # day-first, proven by 13/01/2026
        assert rows[9].sales_amount == 123456.0  # ₹1,23,456.00
        assert rows[11].sales_amount == -30.0  # (₹30.00) refund kept
        assert rows[5].quantity is None  # "N/A" left empty, row kept
        assert rows[10].location is None
        assert result.currency == "INR"
        assert result.date_decision.source == "data"

    def test_category_spelling_variants_are_merged(self):
        _, _, result = run(MESSY_SHEET)
        assert sorted({row.category for row in result.accepted}) == ["Beverages", "Cakes", "Snacks"]
        merged = next(i for i in result.issues if i.code == "VARIANTS_MERGED")
        assert merged.field == "category"

    def test_issue_report(self):
        _, _, result = run(MESSY_SHEET)
        codes = {issue.code: issue for issue in result.issues}
        assert codes["INVALID_QUANTITY"].count == 1
        assert codes["INVALID_QUANTITY"].examples == [5]
        assert codes["NEGATIVE_SALES"].count == 1
        assert codes["MISSING_LOCATION"].count == 1
        assert result.field_stats["quantity"]["invalid"] == 1


class TestValidationRules:
    def test_future_dates_beyond_a_year_are_rejected(self):
        values = [["Date", "Sales"], ["2026-06-01", 5], ["2031-01-01", 7]]
        _, _, result = run(values, today=date(2026, 10, 6))
        assert [r.row_number for r in result.rejected] == [3]
        assert result.rejected[0].reasons[0]["code"] == "INVALID_DATE"

    def test_percent_values_are_not_sales_amounts(self):
        _, _, result = run([["Date", "Sales"], ["2026-01-05", "15%"], ["2026-01-06", "15"]])
        assert result.rows_accepted == 1
        assert result.rejected[0].reasons[0]["code"] == "INVALID_SALES_AMOUNT"

    def test_derived_sales_amount(self):
        _, _, result = run([["Date", "Item", "Qty", "Price"], ["2026-01-05", "Pen", 3, 1.5], ["2026-01-06", "Pen", "", 1.5]])
        assert result.accepted[0].sales_amount == 4.5
        assert result.accepted[0].sales_amount_derived
        assert result.rejected[0].reasons[0]["code"] == "MISSING_SALES_AMOUNT"

    def test_ambiguous_dates_without_locale_are_flagged(self):
        _, _, result = run([["Date", "Sales"], ["03/04/2026", 5], ["05/06/2026", 6]])
        assert result.accepted[0].sale_date == date(2026, 3, 4)  # month-first default
        assert any(i.code == "AMBIGUOUS_DATES" for i in result.issues)

    def test_spreadsheet_locale_resolves_ambiguous_dates(self):
        _, _, result = run([["Date", "Sales"], ["03/04/2026", 5]], locale="en_GB")
        assert result.accepted[0].sale_date == date(2026, 4, 3)
        assert not any(i.code == "AMBIGUOUS_DATES" for i in result.issues)

    def test_serial_dates_in_a_date_column(self):
        _, mappings, result = run([["Date", "Sales"], [46027, 5], [46028, 6]])
        assert mappings["date"].column == "Date"
        assert [r.sale_date for r in result.accepted] == [date(2026, 1, 5), date(2026, 1, 6)]

    def test_dataset_without_required_fields_is_not_processed(self):
        _, _, result = run([["Product", "Category"], ["Pen", "Writing"]])
        assert not result.processed
        assert result.rows_accepted == result.rows_rejected == 0
        assert result.issues[0].code == "MISSING_REQUIRED_FIELDS"
        assert "Date and Sales Amount could not be detected" in result.issues[0].message


class TestQualityScore:
    def test_formula_components(self):
        _, _, result = run(MESSY_SHEET)
        quality = summarize_quality(result, skipped_empty_rows=2)
        unique_rows = 11 - 1
        assert quality.components["validity"] == round(6 / unique_rows, 4)
        assert quality.components["uniqueness"] == round(1 - 1 / 11, 4)
        assert quality.components["completeness"] == round(1 - result.missing_values / result.checked_cells, 4)
        expected = round(100 * (0.6 * 6 / 10 + 0.25 * quality.components["completeness"] + 0.15 * (1 - 1 / 11)))
        assert quality.health_score == expected
        assert quality.rows_processed == 11
        assert any(issue["code"] == "EMPTY_ROWS_SKIPPED" and issue["count"] == 2 for issue in quality.issues)

    def test_clean_bakery_data_is_fully_healthy(self):
        _, _, result = run(bakery_sheet(days=10), locale="en_IN")
        quality = summarize_quality(result)
        assert quality.health_score == 100
        assert quality.issues == []

    def test_unprocessed_dataset_scores_low(self):
        _, _, result = run([["Product"], ["Pen"]])
        quality = summarize_quality(result)
        assert quality.rows_processed == 0
        assert quality.health_score < 70

    @pytest.mark.parametrize(("score", "label"), [(100, "Healthy"), (90, "Healthy"), (89, "Fair"), (70, "Fair"), (69, "Poor")])
    def test_labels(self, score, label):
        assert health_label(score) == label
