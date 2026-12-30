"""Calendar bucketing and histogram helpers used by the dashboard."""

from __future__ import annotations

from datetime import date

import pytest

from app.services.dashboard_service import _bucket, _next_bucket, _nice_step, choose_granularity


@pytest.mark.parametrize(
    ("first", "last", "requested", "expected"),
    [
        (date(2026, 1, 1), date(2026, 2, 14), "auto", "day"),
        (date(2026, 1, 1), date(2026, 6, 30), "auto", "week"),
        (date(2024, 1, 1), date(2026, 6, 30), "auto", "month"),
        (date(2026, 1, 1), date(2026, 2, 14), "month", "month"),
        (date(2010, 1, 1), date(2026, 1, 1), "day", "week"),  # too many daily points: coarsened
    ],
)
def test_granularity(first, last, requested, expected):
    assert choose_granularity(first, last, requested) == expected


def test_buckets_and_rollover():
    assert _bucket(date(2026, 1, 1), "week") == date(2025, 12, 29)  # ISO week starts Monday
    assert _bucket(date(2026, 1, 31), "month") == date(2026, 1, 1)
    assert _next_bucket(date(2026, 12, 1), "month") == date(2027, 1, 1)
    assert _next_bucket(date(2026, 1, 1), "month") == date(2026, 2, 1)
    assert _next_bucket(date(2025, 12, 29), "week") == date(2026, 1, 5)


@pytest.mark.parametrize(("raw", "nice"), [(0.3, 0.5), (1.0, 1.0), (1.4, 2.0), (3.2, 5.0), (7.0, 10.0), (42.0, 50.0), (130.0, 200.0)])
def test_nice_bin_widths(raw, nice):
    assert _nice_step(raw) == pytest.approx(nice)
