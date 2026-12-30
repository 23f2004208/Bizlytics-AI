"""Locale-aware parsing of raw cell values."""

from __future__ import annotations

from datetime import date

import pytest

from app.services.value_parsing import (
    clean_text,
    default_date_order,
    detect_date_order,
    normalize_column_name,
    parse_date,
    parse_number,
)


class TestColumnNames:
    @pytest.mark.parametrize(
        ("header", "normalized"),
        [
            ("Sales Amount ($)", "sales_amount"),
            ("Total Amount (₹)", "total_amount"),
            ("Sales Amount (INR)", "sales_amount"),
            ("unitPrice", "unit_price"),
            ("Order #", "order_no"),
            ("Qty.", "qty"),
            ("  Customer_ID ", "customer_id"),
            ("Discount %", "discount"),
            ("Profit & Loss", "profit_and_loss"),
        ],
    )
    def test_normalization(self, header, normalized):
        assert normalize_column_name(header) == normalized


class TestNumbers:
    @pytest.mark.parametrize(
        ("raw", "value", "currency"),
        [
            (78, 78.0, None),
            (6.5, 6.5, None),
            ("1,234.50", 1234.5, None),
            ("₹1,23,456.00", 123456.0, "INR"),  # Indian lakh grouping
            ("12,34,567", 1234567.0, None),
            ("$78.00", 78.0, "USD"),
            ("-$12.50", -12.5, "USD"),
            ("$-12.50", -12.5, "USD"),
            ("(45)", -45.0, None),  # accounting negative
            ("(₹30.00)", -30.0, "INR"),
            ("Rs. 120", 120.0, "INR"),
            ("100 USD", 100.0, "USD"),
            ("€1,200", 1200.0, "EUR"),
            ("−7", -7.0, None),  # unicode minus
        ],
    )
    def test_valid_numbers(self, raw, value, currency):
        parsed = parse_number(raw)
        assert parsed is not None
        assert parsed.value == value
        assert parsed.currency == currency

    def test_percent_and_fraction_flags(self):
        assert parse_number("12.5%").is_percent
        assert parse_number("12.50").has_fraction_digits
        assert not parse_number("1,234").has_fraction_digits

    @pytest.mark.parametrize("raw", ["N/A", "abc", "", None, True, "12,34", "1,23,45", "1.2.3", float("nan"), "SKU-123"])
    def test_rejects_non_numbers(self, raw):
        assert parse_number(raw) is None


class TestDates:
    @pytest.mark.parametrize(
        ("raw", "order", "expected"),
        [
            ("2026-01-05", None, date(2026, 1, 5)),
            ("2026/1/5", None, date(2026, 1, 5)),
            ("05/01/2026", "dmy", date(2026, 1, 5)),
            ("05/01/2026", "mdy", date(2026, 5, 1)),
            ("5.1.26", "dmy", date(2026, 1, 5)),
            ("Jan 5, 2026", None, date(2026, 1, 5)),
            ("5 January 2026", None, date(2026, 1, 5)),
            ("5-Jan-26", None, date(2026, 1, 5)),
            ("Sept. 5, 2026", None, date(2026, 9, 5)),
            ("Monday, January 5, 2026", None, date(2026, 1, 5)),
            ("2026-01-05T14:30:00Z", None, date(2026, 1, 5)),
            ("1/5/2026 2:30 PM", "mdy", date(2026, 1, 5)),
        ],
    )
    def test_text_dates(self, raw, order, expected):
        assert parse_date(raw, order).value == expected

    def test_unambiguous_values_override_the_column_order(self):
        # Chosen order is day-first, but 12/25/2026 can only be month-first.
        assert parse_date("12/25/2026", "dmy").value == date(2026, 12, 25)
        assert parse_date("25/12/2026", "mdy").value == date(2026, 12, 25)

    def test_time_component_is_detected(self):
        assert parse_date("2026-01-05 10:00").has_time
        assert not parse_date("2026-01-05").has_time

    @pytest.mark.parametrize("raw", ["31/02/2026", "13/13/2026", "1/5/2026 25:00", "1/5/2026 0:30 PM", "Q1 2026", "Croissant", "May 2026"])
    def test_invalid_dates(self, raw):
        assert parse_date(raw, "dmy") is None

    def test_sheets_serial_numbers_and_yyyymmdd_only_when_allowed(self):
        # Sheets serial dates count days from 1899-12-30.
        assert parse_date(46027, allow_serial=True).value == date(2026, 1, 5)
        assert parse_date(20260105, allow_serial=True).value == date(2026, 1, 5)
        assert parse_date(46027) is None  # a plain number is not a date by default
        # Day-of-month numbers are not plausible serial dates.
        assert parse_date(15, allow_serial=True) is None


class TestDateOrderDetection:
    def test_unambiguous_values_decide(self):
        decision = detect_date_order(["05/01/2026", "13/01/2026"], "en_US")
        assert (decision.order, decision.source) == ("dmy", "data")

    def test_locale_decides_when_data_is_ambiguous(self):
        assert detect_date_order(["05/01/2026", "06/01/2026"], "en_IN").order == "dmy"
        assert detect_date_order(["05/01/2026", "06/01/2026"], "en_US").order == "mdy"

    def test_unknown_locale_falls_back_to_month_first_and_reports_ambiguity(self):
        decision = detect_date_order(["05/01/2026", "06/01/2026"], None)
        assert (decision.order, decision.source, decision.ambiguous_values) == ("mdy", "default", 2)

    def test_conflicting_evidence_uses_the_majority(self):
        decision = detect_date_order(["13/01/2026", "14/01/2026", "01/25/2026"], None)
        assert decision.order == "dmy"
        assert decision.conflicting_values == 1

    def test_locale_defaults(self):
        assert default_date_order("en_US") == "mdy"
        assert default_date_order("en_GB") == "dmy"
        assert default_date_order("de_DE") == "dmy"
        assert default_date_order(None) is None


def test_clean_text():
    assert clean_text("  Bread \n Loaf ") == "Bread Loaf"
    assert clean_text(1001.0) == "1001"
    assert clean_text("   ") is None
    assert clean_text(None) is None
