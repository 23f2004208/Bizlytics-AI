"""Locale-aware parsing of raw spreadsheet values.

One implementation shared by Phase 1 type inference, profiling and cleaning, so a
value is never read one way in the preview and another way in analytics.

Design notes (verified against the Sheets API schema bundled with
google-api-python-client):
* With ``dateTimeRenderOption=FORMATTED_STRING`` dates arrive as text "in their
  given number format (which depends on the spreadsheet locale)", so "1/5/2026"
  is 1 May in an en_IN sheet and January 5 in an en_US sheet. Day/month order is
  therefore decided per column from the data itself, falling back to the locale.
* Serial dates count days since 1899-12-30.
* Month names are matched with a fixed English table, not ``strptime("%b")``,
  whose behaviour depends on the server's C locale.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Literal

# --- Text -------------------------------------------------------------------------


def clean_text(value: Any) -> str | None:
    """Trim, Unicode-normalise and collapse whitespace; blank becomes None."""
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)  # product code 1001.0 -> "1001"
    text = unicodedata.normalize("NFKC", str(value))
    text = " ".join(text.split())
    return text or None


_CURRENCY_TOKENS = {"usd", "inr", "rs", "eur", "gbp", "aud", "cad", "sgd", "aed", "jpy", "cny"}


def normalize_column_name(name: str) -> str:
    """'Sales Amount ($)' -> 'sales_amount'; 'unitPrice' -> 'unit_price'; 'Order #' -> 'order_no'."""
    text = unicodedata.normalize("NFKC", name)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)  # camelCase -> snake
    text = text.lower().replace("#", " no ").replace("&", " and ")
    tokens = [token for token in re.split(r"[^a-z0-9]+", text) if token]
    tokens = [token for token in tokens if token not in _CURRENCY_TOKENS]
    return "_".join(tokens)


# --- Numbers -----------------------------------------------------------------------

# 1,234,567.89 (international) | 12,34,567.89 (Indian lakh/crore grouping) | 1234.5 | .5
_NUMBER_BODY = re.compile(r"^(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?$|^\.\d+$")
CURRENCY_SYMBOLS = {"$": "USD", "₹": "INR", "€": "EUR", "£": "GBP", "¥": "JPY"}
_CODE_TO_CURRENCY = {"usd": "USD", "inr": "INR", "rs": "INR", "eur": "EUR", "gbp": "GBP", "aud": "AUD",
                     "cad": "CAD", "sgd": "SGD", "aed": "AED", "jpy": "JPY", "cny": "CNY"}  # fmt: skip
_CODE_PREFIX = re.compile(r"^(usd|inr|rs\.?|eur|gbp|aud|cad|sgd|aed|jpy|cny)\s*", re.IGNORECASE)
_CODE_SUFFIX = re.compile(r"\s*(usd|inr|rs|eur|gbp|aud|cad|sgd|aed|jpy|cny)$", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedNumber:
    value: float
    has_fraction_digits: bool
    is_percent: bool = False
    currency: str | None = None


def parse_number(value: Any) -> ParsedNumber | None:
    """Parse typed numbers and numeric text such as "$1,234.50", "₹1,23,456", "(45)", "12.5%", "Rs. 120"."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        number = float(value)
        if not math.isfinite(number):
            return None
        return ParsedNumber(number, isinstance(value, float) and not value.is_integer())

    text = unicodedata.normalize("NFKC", str(value)).strip().replace("−", "-")  # unicode minus
    if not text:
        return None
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative, text = True, text[1:-1].strip()
    is_percent = text.endswith("%")
    if is_percent:
        text = text[:-1].strip()

    currency: str | None = None

    def take_sign(t: str) -> tuple[bool, str]:
        if t[:1] in "+-":
            return t[0] == "-", t[1:].strip()
        return False, t

    sign_negative, text = take_sign(text)
    if text[:1] in CURRENCY_SYMBOLS:
        currency, text = CURRENCY_SYMBOLS[text[0]], text[1:].strip()
    elif match := _CODE_PREFIX.match(text):
        currency, text = _CODE_TO_CURRENCY[match.group(1).lower().rstrip(".")], text[match.end():]
    elif match := _CODE_SUFFIX.search(text):
        currency, text = _CODE_TO_CURRENCY[match.group(1).lower()], text[: match.start()]
    elif text[-1:] in CURRENCY_SYMBOLS:
        currency, text = CURRENCY_SYMBOLS[text[-1]], text[:-1].strip()
    if not sign_negative:
        sign_negative, text = take_sign(text)  # "$-12.50"

    if not text or not _NUMBER_BODY.match(text):
        return None
    number = float(text.replace(",", ""))
    if negative or sign_negative:
        number = -number
    return ParsedNumber(number, "." in text, is_percent, currency)


# --- Dates ---------------------------------------------------------------------------

SHEETS_EPOCH = date(1899, 12, 30)
MIN_VALID_DATE = date(1900, 1, 1)
# Serial numbers accepted as dates: 1980-01-01 .. 2100-12-31. Smaller numbers in a
# "date" column are far more likely to be day-of-month or row counters.
SERIAL_DATE_RANGE = (29221, 73415)

DateOrder = Literal["dmy", "mdy"]

# Locales whose short numeric dates are month-first. Everything else is treated as
# day-first (en_GB, en_IN, en_AU, de, fr, es, ...), which covers most of the world.
MONTH_FIRST_LOCALES = {"en_US", "es_US", "en_PH", "fil", "fil_PH", "en_FM", "en_MH", "en_GU", "en_AS", "en_PR"}

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9,
    "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}  # fmt: skip
_WEEKDAYS = {"mon", "monday", "tue", "tues", "tuesday", "wed", "wednesday", "thu", "thur", "thurs",
             "thursday", "fri", "friday", "sat", "saturday", "sun", "sunday"}  # fmt: skip

_TIME_SUFFIX = re.compile(r"[ T](\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?(?:\s?([AaPp]\.?[Mm]\.?))?\s*(?:Z|[+-]\d{2}:?\d{2})?$")
_NUMERIC_DATE = re.compile(r"^(\d{1,4})([/.\-])(\d{1,2})\2(\d{1,4})$")


def default_date_order(locale: str | None) -> DateOrder | None:
    if not locale:
        return None
    if locale in MONTH_FIRST_LOCALES:
        return "mdy"
    return "dmy"


def _expand_year(year: int, digits: int) -> int:
    # POSIX %y convention: 69-99 -> 1900s, 00-68 -> 2000s.
    if digits <= 2:
        return year + (1900 if year >= 69 else 2000)
    return year


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _split_time(text: str) -> tuple[str, bool] | None:
    """Separate an optional trailing time; None if the time part is invalid."""
    match = _TIME_SUFFIX.search(text)
    if not match:
        return text, False
    hour, minute = int(match.group(1)), int(match.group(2))
    second = int(match.group(3)) if match.group(3) else 0
    meridiem = match.group(4)
    if minute > 59 or second > 59 or (hour > 12 or hour == 0 if meridiem else hour > 23):
        return None
    return text[: match.start()].strip(), True


def _numeric_parts(text: str) -> tuple[int, int, int, int] | None:
    """'31/01/2026' -> (31, 1, 2026, year_digits) when shaped day/month/year or month/day/year."""
    match = _NUMERIC_DATE.match(text)
    if not match or len(match.group(1)) == 4:
        return None
    first, second, year_text = int(match.group(1)), int(match.group(3)), match.group(4)
    if len(year_text) not in (2, 4):
        return None
    return first, second, _expand_year(int(year_text), len(year_text)), len(year_text)


def _parse_date_part(text: str, order: DateOrder | None) -> date | None:
    """Parse the date portion. ``order=None`` accepts either day/month order."""
    # ISO-like year first: 2026-01-31, 2026/1/31, 2026.01.31
    match = _NUMERIC_DATE.match(text)
    if match and len(match.group(1)) == 4:
        return _safe_date(int(match.group(1)), int(match.group(3)), int(match.group(4)))

    parts = _numeric_parts(text)
    if parts:
        first, second, year, _ = parts
        day_first = _safe_date(year, second, first)
        month_first = _safe_date(year, first, second)
        if order == "dmy":
            # Fall back to month-first only when the value can't be day-first (e.g. 12/25/2026).
            return day_first or (month_first if first <= 12 < second else None)
        if order == "mdy":
            return month_first or (day_first if second <= 12 < first else None)
        return day_first or month_first

    # Month names: "31 Jan 2026", "Jan 31, 2026", "31-Jan-26", "Wednesday, January 31 2026"
    tokens = re.findall(r"[A-Za-z]+|\d+", text)
    words = [t.lower() for t in tokens if t.isalpha()]
    numbers = [t for t in tokens if t.isdigit()]
    if not words or len(numbers) != 2 or len(tokens) > 4:
        return None
    month_words = [w for w in words if w in _MONTHS]
    if len(month_words) != 1 or any(w not in _MONTHS and w not in _WEEKDAYS for w in words):
        return None
    day_text, year_text = (numbers[0], numbers[1]) if len(numbers[1]) in (2, 4) and len(numbers[0]) <= 2 else (numbers[1], numbers[0])
    if len(day_text) > 2 or len(year_text) not in (2, 4):
        return None
    return _safe_date(_expand_year(int(year_text), len(year_text)), _MONTHS[month_words[0]], int(day_text))


@dataclass(frozen=True)
class ParsedDate:
    value: date
    has_time: bool


def parse_date(value: Any, order: DateOrder | None = None, *, allow_serial: bool = False) -> ParsedDate | None:
    """Parse one cell. ``allow_serial`` reads numbers as Sheets serial dates / yyyymmdd."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        if not allow_serial or not math.isfinite(value):
            return None
        number = int(value)
        if 19000101 <= number <= 21001231:  # 20260131
            parsed = _safe_date(number // 10000, number // 100 % 100, number % 100)
            return ParsedDate(parsed, False) if parsed else None
        if SERIAL_DATE_RANGE[0] <= value <= SERIAL_DATE_RANGE[1]:
            return ParsedDate(SHEETS_EPOCH + timedelta(days=number), not float(value).is_integer())
        return None

    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text or len(text) > 40 or not any(ch.isdigit() for ch in text):
        return None
    if len(text) >= 10 and text[:4].isdigit() and text[4] == "-":
        try:
            parsed_iso = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            pass
        else:
            return ParsedDate(parsed_iso.date(), "T" in text or ":" in text)
    split = _split_time(text)
    if split is None:
        return None
    date_text, has_time = split
    parsed = _parse_date_part(date_text.rstrip(","), order)
    return ParsedDate(parsed, has_time) if parsed else None


@dataclass(frozen=True)
class DateOrderDecision:
    order: DateOrder
    # How the order was chosen: from unambiguous values, the spreadsheet locale, or a default.
    source: Literal["data", "locale", "default"]
    ambiguous_values: int
    conflicting_values: int


def detect_date_order(values: Iterable[Any], locale: str | None) -> DateOrderDecision:
    """Decide day-first vs month-first for a column of short numeric dates.

    Values such as 25/01/2026 prove day-first and 01/25/2026 prove month-first.
    When the data has no such proof, the spreadsheet locale decides; if that is
    unknown too, month-first (Google Sheets' default en_US) is assumed and the
    ambiguity is reported.
    """
    day_first_evidence = month_first_evidence = ambiguous = 0
    for value in values:
        if not isinstance(value, str):
            continue
        split = _split_time(unicodedata.normalize("NFKC", value).strip())
        parts = _numeric_parts(split[0]) if split else None
        if not parts:
            continue
        first, second, _, _ = parts
        if first > 12 >= second:
            day_first_evidence += 1
        elif second > 12 >= first:
            month_first_evidence += 1
        elif first <= 12 and second <= 12 and first != second:
            ambiguous += 1

    if day_first_evidence or month_first_evidence:
        order: DateOrder = "dmy" if day_first_evidence >= month_first_evidence else "mdy"
        conflicting = min(day_first_evidence, month_first_evidence)
        return DateOrderDecision(order, "data", ambiguous, conflicting)
    locale_order = default_date_order(locale)
    if locale_order:
        return DateOrderDecision(locale_order, "locale", ambiguous, 0)
    return DateOrderDecision("mdy", "default", ambiguous, 0)
