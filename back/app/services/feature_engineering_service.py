"""Feature preparation shared by the ML services.

Turns canonical sales records into the inputs each model needs:

* a **regular time series** (daily, weekly or monthly) with its quality checked —
  observations, missing dates, long gaps, frequency — or a plain-language reason why
  the data cannot support one;
* **expected values and deviations** for every period (the baseline behind anomaly
  detection and the outlier count shown with a forecast);
* **design matrices** for the regression and tree models;
* **RFM features** per customer and **baskets** per transaction.

The numeric helpers are pure functions of arrays so they can be tested against
hand-computed values; only the ``load_*`` functions touch the database, and they
always filter by tenant + data source + processed import.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, theilslopes
from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session
from statsmodels.tsa.seasonal import STL

from app.models import Customer, Product, SalesTransaction
from app.services.dataset_service import ResolvedDataset, owned_transactions

DAY, WEEK, MONTH = "day", "week", "month"
# Weeks start on Monday (ISO), months on the 1st — the same buckets the dashboard uses.
PANDAS_FREQ = {DAY: "D", WEEK: "W-MON", MONTH: "MS"}
SEASON_LENGTH = {DAY: 7, WEEK: 52, MONTH: 12}
PERIOD_NOUN = {DAY: ("day", "days"), WEEK: ("week", "weeks"), MONTH: ("month", "months")}

# A calendar bucket size is usable when sales were recorded in at least half of its
# periods; sparser than that, the series is mostly zeros and is aggregated instead.
MIN_COVERAGE = 0.5
# A run of empty days is a break in the records (not just a quiet spell) when it is
# longer than 4 weeks and longer than 4x the business's usual gap between sale dates.
LONG_GAP_FLOOR_DAYS = 28
LONG_GAP_MULTIPLE = 4
# Half-width of the window of surrounding periods used for a period's expected value.
HALF_WINDOW = {DAY: 7, WEEK: 4, MONTH: 3}
# Cycles on each side used for a seasonal expected value (the same weekday in the
# 4 weeks before and the 4 weeks after).
SEASONAL_NEIGHBOUR_CYCLES = 4
# A median of fewer than three values is just their average: one spike among two
# neighbours would make an ordinary day look like a slump. So a seasonal expected
# value needs three same-phase neighbours, which takes four full cycles of history.
MIN_SEASONAL_NEIGHBOURS = 3
MIN_CYCLES_FOR_SEASONAL_BASELINE = 4
# The seasonal expected value is used only when it cuts the prediction errors (their
# 90th percentile) by at least 20%: on pure noise the two baselines differ by a few
# percent either way, and that must not be reported as a "repeating pattern".
SEASONAL_ADVANTAGE = 0.8
# The Theil-Sen slope uses every pair of points; longer series are thinned to this many.
THEIL_SEN_MAX_POINTS = 1_000
# Skewness advantage the log scale must have before it replaces plain differences.
SCALE_PREFERENCE_MARGIN = 0.05
# Scales the median absolute deviation to the standard deviation of a normal distribution.
MAD_TO_SIGMA = 1.4826
# Same for the mean absolute deviation: E|X - mu| = sigma * sqrt(2 / pi).
MEAN_AD_TO_SIGMA = 1.2533
# A period is "unusual" when it is more than 3.5 robust standard deviations from its
# expected value: the cutoff Iglewicz & Hoaglin recommend for the modified z-score
# (NIST/SEMATECH e-Handbook, section 1.3.5.17), which is on this same scale.
ROBUST_Z_THRESHOLD = 3.5

st = SalesTransaction


class InsufficientData(Exception):
    """The data cannot support this analysis; ``reason`` is safe to show to the user."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def plural(count: int, frequency: str) -> str:
    """'1 day', '12 weeks'."""
    singular, many = PERIOD_NOUN[frequency]
    return f"{count} {singular if count == 1 else many}"


# --- Loading ------------------------------------------------------------------------------


def daily_series(rows: Iterable[tuple[date, float | None]]) -> pd.Series:
    """(date, total) pairs -> a float Series indexed by day, sorted, one row per sale date."""
    pairs = sorted((pd.Timestamp(day), float(total or 0.0)) for day, total in rows)
    index = pd.DatetimeIndex([day for day, _ in pairs])
    return pd.Series([total for _, total in pairs], index=index, dtype="float64", name="revenue")


def load_daily_sales(db: Session, dataset: ResolvedDataset, *, product_id: int | None = None) -> pd.Series:
    """Revenue per sale date for the whole dataset or for one product."""
    where = owned_transactions(dataset)
    if product_id is not None:
        where.append(st.product_id == product_id)
    rows = db.execute(select(st.sale_date, func.sum(st.sales_amount)).where(*where).group_by(st.sale_date)).all()
    return daily_series((row[0], row[1]) for row in rows)


def load_daily_measures(db: Session, dataset: ResolvedDataset) -> pd.DataFrame:
    """Per sale date: revenue, plus transactions and units when the dataset has them."""
    rows = db.execute(
        select(
            st.sale_date,
            func.sum(st.sales_amount),
            func.count(distinct(st.transaction_ref)),
            func.sum(st.quantity),
        )
        .where(*owned_transactions(dataset))
        .group_by(st.sale_date)
        .order_by(st.sale_date)
    ).all()
    frame = pd.DataFrame(
        {
            "revenue": [float(row[1] or 0.0) for row in rows],
            "transactions": [float(row[2] or 0) for row in rows],
            "quantity": [float(row[3] or 0.0) for row in rows],
        },
        index=pd.DatetimeIndex([pd.Timestamp(row[0]) for row in rows]),
    )
    keep = ["revenue"]
    if dataset.has("transaction_id"):
        keep.append("transactions")
    if dataset.has("quantity"):
        keep.append("quantity")
    return frame[keep]


def load_product_daily_sales(db: Session, dataset: ResolvedDataset) -> pd.DataFrame:
    """One row per (product, sale date): revenue, units and sales records."""
    rows = db.execute(
        select(st.product_id, st.sale_date, func.sum(st.sales_amount), func.sum(st.quantity), func.count())
        .where(*owned_transactions(dataset), st.product_id.is_not(None))
        .group_by(st.product_id, st.sale_date)
    ).all()
    return pd.DataFrame(
        {
            "product_id": [int(row[0]) for row in rows],
            "date": pd.DatetimeIndex([pd.Timestamp(row[1]) for row in rows]),
            "revenue": [float(row[2] or 0.0) for row in rows],
            "quantity": [float(row[3] or 0.0) for row in rows],
            "records": [int(row[4]) for row in rows],
        }
    )


def load_product_names(db: Session, dataset: ResolvedDataset) -> dict[int, dict[str, Any]]:
    rows = db.execute(
        select(Product.id, Product.name, Product.category).where(
            Product.business_id == dataset.data_source.business_id, Product.data_source_id == dataset.data_source.id
        )
    ).all()
    return {int(row[0]): {"name": row[1], "category": row[2]} for row in rows}


def load_baskets(db: Session, dataset: ResolvedDataset) -> pd.DataFrame:
    """Distinct (transaction, product) pairs — the items of every basket."""
    rows = db.execute(
        select(st.transaction_ref, Product.name)
        .join(Product, Product.id == st.product_id)
        .where(
            *owned_transactions(dataset),
            st.transaction_ref.is_not(None),
            Product.business_id == dataset.data_source.business_id,
        )
        .distinct()
    ).all()
    return pd.DataFrame({"transaction": [row[0] for row in rows], "product": [row[1] for row in rows]})


def last_sale_date(db: Session, dataset: ResolvedDataset) -> date | None:
    return db.scalar(select(func.max(st.sale_date)).where(*owned_transactions(dataset)))


def load_rfm(db: Session, dataset: ResolvedDataset) -> pd.DataFrame:
    """Recency, frequency and monetary value per customer.

    * **Recency** — days between the customer's last purchase and the dataset's last
      sale date (the reference date), so 0 means "bought on the most recent day".
    * **Frequency** — number of transactions when the dataset has a Transaction ID,
      otherwise the number of days on which the customer bought.
    * **Monetary** — net amount spent (refunds reduce it).

    Sales without a Customer ID cannot be attributed and are left out.
    """
    reference = last_sale_date(db, dataset)
    rows = db.execute(
        select(
            Customer.id,
            Customer.external_id,
            func.max(st.sale_date),
            func.count(distinct(st.sale_date)),
            func.count(distinct(st.transaction_ref)),
            func.sum(st.sales_amount),
        )
        .join(Customer, Customer.id == st.customer_id)
        .where(*owned_transactions(dataset), Customer.business_id == dataset.data_source.business_id)
        .group_by(Customer.id, Customer.external_id)
        .order_by(Customer.id)
    ).all()
    use_transactions = dataset.has("transaction_id")
    return rfm_frame(
        [
            {
                "customer": row[1],
                "last_purchase": row[2],
                "purchase_days": int(row[3]),
                "transactions": int(row[4]),
                "monetary": float(row[5] or 0.0),
            }
            for row in rows
        ],
        reference=reference,
        use_transactions=use_transactions,
    )


def rfm_frame(records: list[dict[str, Any]], *, reference: date | None, use_transactions: bool) -> pd.DataFrame:
    """Build the RFM table from per-customer aggregates (pure; used directly by the tests)."""
    columns = ["customer", "last_purchase", "recency", "frequency", "monetary"]
    if not records or reference is None:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(records)
    frame["recency"] = [(reference - last).days for last in frame["last_purchase"]]
    # A customer whose rows carry no transaction reference still bought on some days.
    counted = frame["transactions"].where(frame["transactions"] > 0, frame["purchase_days"])
    frame["frequency"] = (counted if use_transactions else frame["purchase_days"]).astype(int)
    return frame[columns]


# --- Regular time series ----------------------------------------------------------------


@dataclass
class PreparedSeries:
    """A gap-free series at one calendar frequency, ready for a model."""

    values: pd.Series
    frequency: str
    periods_with_sales: int
    first_sale_date: date
    last_sale_date: date
    longest_gap_days: int = 0
    # Set when older history was left out because of a long break in the records.
    trimmed_before: date | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def observations(self) -> int:
        return len(self.values)

    @property
    def filled_periods(self) -> int:
        """Periods inside the range with no recorded sales, counted as zero."""
        return self.observations - self.periods_with_sales

    @property
    def season_length(self) -> int:
        return SEASON_LENGTH[self.frequency]

    @property
    def array(self) -> np.ndarray:
        return self.values.to_numpy(dtype="float64")

    def future_index(self, horizon: int) -> pd.DatetimeIndex:
        return pd.date_range(self.values.index[-1], periods=horizon + 1, freq=PANDAS_FREQ[self.frequency])[1:]

    def describe(self) -> dict[str, Any]:
        array = self.array
        return {
            "frequency": self.frequency,
            "observations": self.observations,
            "start": self.values.index[0].date().isoformat(),
            "end": self.values.index[-1].date().isoformat(),
            "first_sale_date": self.first_sale_date.isoformat(),
            "last_sale_date": self.last_sale_date.isoformat(),
            "periods_with_sales": self.periods_with_sales,
            "filled_periods": self.filled_periods,
            "longest_gap_days": self.longest_gap_days,
            "trimmed_before": self.trimmed_before.isoformat() if self.trimmed_before else None,
            "zero_periods": int(np.sum(array == 0)),
            "negative_periods": int(np.sum(array < 0)),
            "constant": bool(np.ptp(array) == 0),
        }


def _aggregate(daily: pd.Series, frequency: str) -> tuple[pd.Series, int]:
    """Totals per complete week/month, and how many of those periods had any sale.

    A week or month only partly covered by the data would look like a slump, so the
    incomplete periods at both ends are left out.
    """
    first, last = daily.index[0], daily.index[-1]
    if frequency == WEEK:
        start = first + pd.Timedelta(days=(7 - first.weekday()) % 7)  # first Monday on/after the first sale
        end = last - pd.Timedelta(days=(last.weekday() + 1) % 7)  # last Sunday on/before the last sale
    else:
        start = first if first.day == 1 else first + pd.offsets.MonthBegin(1)
        end = last if last.is_month_end else last - pd.offsets.MonthEnd(1)
    if end < start:
        return pd.Series(dtype="float64"), 0
    window = daily.loc[start:end]
    calendar = pd.date_range(start, end, freq="D")
    totals = window.reindex(calendar, fill_value=0.0)
    sold = pd.Series(0.0, index=calendar)
    sold.loc[window.index] = 1.0
    rule = PANDAS_FREQ[frequency]
    with_sales = int((sold.resample(rule, label="left", closed="left").sum() > 0).sum())
    return totals.resample(rule, label="left", closed="left").sum(), with_sales


def prepare_series(daily: pd.Series, minimums: dict[str, int]) -> PreparedSeries:
    """Check a daily revenue series and turn it into a regular one.

    1. **Long gaps** — if the records stop for an unusually long time, only the
       history after the last such break is used (and that is reported).
    2. **Frequency** — daily when sales were recorded on at least half of the days;
       otherwise complete weeks, then complete months.
    3. **Missing dates** — periods inside the range with no recorded sales count as
       zero sales and are reported.
    4. **Enough history** — at least ``minimums[frequency]`` periods with sales.

    Raises ``InsufficientData`` with a plain-language reason when a check fails.
    """
    if daily.empty:
        raise InsufficientData("No dated sales were found.")
    daily = daily.sort_index()
    notes: list[str] = []
    trimmed_before: date | None = None

    empty_runs = (daily.index[1:] - daily.index[:-1]).days.to_numpy() - 1
    if empty_runs.size:
        threshold = max(LONG_GAP_FLOOR_DAYS, LONG_GAP_MULTIPLE * float(np.quantile(empty_runs, 0.9)))
        long_gaps = np.flatnonzero(empty_runs > threshold)
        if long_gaps.size:
            cut = int(long_gaps[-1]) + 1
            gap_days = int(empty_runs[cut - 1])
            trimmed_before = daily.index[cut].date()
            notes.append(
                f"There are no sales records for {gap_days} days before {trimmed_before.isoformat()}, "
                "so only the history after that break was used."
            )
            daily = daily.iloc[cut:]
            empty_runs = empty_runs[cut:]
    longest_gap = int(empty_runs.max()) if empty_runs.size else 0
    first_sale, last_sale = daily.index[0].date(), daily.index[-1].date()
    span_days = (daily.index[-1] - daily.index[0]).days + 1

    def too_short(frequency: str, with_sales: int, context: str = "") -> InsufficientData:
        after = f" after the break in the records on {trimmed_before.isoformat()}" if trimmed_before else ""
        return InsufficientData(
            f"{context}Needs sales in at least {plural(minimums[frequency], frequency)}; "
            f"this dataset has {with_sales}{after}."
        )

    if len(daily) / span_days >= MIN_COVERAGE:
        if len(daily) < minimums[DAY]:
            raise too_short(DAY, len(daily))
        values = daily.asfreq("D", fill_value=0.0)
        prepared = PreparedSeries(values, DAY, len(daily), first_sale, last_sale, longest_gap, trimmed_before, notes)
    else:
        for frequency in (WEEK, MONTH):
            values, with_sales = _aggregate(daily, frequency)
            if len(values) and with_sales / len(values) >= MIN_COVERAGE:
                break
        else:
            raise InsufficientData(
                "Sales are recorded too irregularly: fewer than half of the days, weeks and months in the "
                "date range have any sales."
            )
        if with_sales < minimums[frequency]:
            raise too_short(
                frequency,
                with_sales,
                f"Sales are recorded on fewer than half of the days, so they were grouped into complete "
                f"{PERIOD_NOUN[frequency][1]}. ",
            )
        notes.append(
            f"Sales are recorded on {len(daily)} of {span_days} days, so they were grouped into complete "
            f"{PERIOD_NOUN[frequency][1]} (partial {PERIOD_NOUN[frequency][1]} at the start and end were left out)."
        )
        prepared = PreparedSeries(values, frequency, with_sales, first_sale, last_sale, longest_gap, trimmed_before, notes)

    if prepared.filled_periods:
        notes.append(
            f"{plural(prepared.filled_periods, prepared.frequency)} in the date range "
            f"{'has' if prepared.filled_periods == 1 else 'have'} no recorded sales and "
            f"{'was' if prepared.filled_periods == 1 else 'were'} counted as zero sales."
        )
    return prepared


# --- Series characteristics ---------------------------------------------------------------


def seasonal_strength(values: np.ndarray, period: int) -> float | None:
    """Strength of seasonality F_S = max(0, 1 - Var(R) / Var(S + R)) from an STL decomposition.

    Defined in Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (3rd
    ed.), section 4.3; the seasonal smoothing window of 11 matches the reference
    implementation (feasts) that the 0.64 differencing threshold was calibrated on.
    None when there are not more than two full cycles to estimate a pattern from.
    """
    values = np.asarray(values, dtype="float64")
    if period < 2 or len(values) <= 2 * period:
        return None
    if np.ptp(values) == 0:
        return 0.0
    fit = STL(values, period=period, seasonal=11).fit()
    denominator = float(np.var(fit.seasonal + fit.resid))
    if denominator <= 0:
        return 0.0
    return float(min(1.0, max(0.0, 1.0 - float(np.var(fit.resid)) / denominator)))


def trend_test(values: np.ndarray) -> tuple[float, float]:
    """Mann-Kendall trend test: Kendall's tau between time and value, and its p-value.

    Distribution-free, so it suits skewed sales data. Returns (0, 1) when there are
    too few points or no variation to test.
    """
    values = np.asarray(values, dtype="float64")
    if len(values) < 8 or np.ptp(values) == 0:
        return 0.0, 1.0
    result = kendalltau(np.arange(len(values)), values)
    if not np.isfinite(result.statistic) or not np.isfinite(result.pvalue):
        return 0.0, 1.0
    return float(result.statistic), float(result.pvalue)


def octile_skewness(values: np.ndarray) -> float:
    """Quantile skewness on the 12.5% / 87.5% points: (Q.875 + Q.125 - 2 Q.5) / (Q.875 - Q.125).

    Hinkley's generalisation of Bowley's quartile skewness. Being built on quantiles
    it ignores the most extreme eighth of the values on each side — the outliers we
    are looking for — yet it looks far enough into the tails to tell a proportional
    (log-normal-like) series from an additive one.
    """
    low, middle, high = np.percentile(values, [12.5, 50, 87.5])
    return float((high + low - 2 * middle) / (high - low)) if high > low else 0.0


def robust_sigma(residuals: np.ndarray) -> float:
    """Robust standard deviation: 1.4826 x MAD.

    The MAD is zero when more than half of the values are identical (a very regular
    series); the mean absolute deviation, scaled by sqrt(pi/2) = 1.2533 to estimate a
    normal standard deviation, is used then.
    """
    residuals = np.asarray(residuals, dtype="float64")
    absolute = np.abs(residuals - np.median(residuals))
    mad = float(np.median(absolute))
    return MAD_TO_SIGMA * mad if mad > 0 else MEAN_AD_TO_SIGMA * float(np.mean(absolute))


def tail_spread(residuals: np.ndarray) -> float:
    """The 90th percentile of the absolute errors: how wrong a baseline is on its worse days.

    Used to compare baselines. The MAD would not do: a rhythm carried by one or two
    weekdays (a quiet Sunday, a busy Saturday) touches under half of the days, so the
    MAD cannot see it — yet those are exactly the days a pattern-blind baseline gets
    wrong. The 90th percentile sees any rhythm that affects one weekday in seven,
    while still ignoring the few genuinely unusual days.
    """
    return float(np.quantile(np.abs(residuals), 0.9))


def neighbour_median(values: np.ndarray, offsets: list[int], minimum: int = 1) -> np.ndarray:
    """For each period, the median of the periods at the given offsets from it.

    The period itself is never one of its own neighbours (leave-one-out): an unusual
    value cannot pull its own baseline towards itself, and — because the baseline is
    a median — a neighbouring spike cannot either. NaN where fewer than ``minimum``
    neighbours exist.
    """
    values = np.asarray(values, dtype="float64")
    count = len(values)
    columns = []
    for offset in offsets:
        shifted = np.full(count, np.nan)
        if 0 < offset < count:
            shifted[:-offset] = values[offset:]
        elif -count < offset < 0:
            shifted[-offset:] = values[:offset]
        columns.append(shifted)
    stacked = np.column_stack(columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows with no neighbour at all
        medians = np.nanmedian(stacked, axis=1)
    return np.where(np.sum(~np.isnan(stacked), axis=1) >= minimum, medians, np.nan)


def robust_trend(values: np.ndarray) -> float:
    """Slope per period of the Theil-Sen line: the median of all pairwise slopes.

    Unlike a least-squares line it is not dragged by a few extreme periods. Long
    series are thinned first (the estimate needs every pair of points).
    """
    values = np.asarray(values, dtype="float64")
    if len(values) < 3 or np.ptp(values) == 0:
        return 0.0
    step = max(1, len(values) // THEIL_SEN_MAX_POINTS)
    positions = np.arange(len(values))[::step]
    slope = theilslopes(values[::step], positions).slope
    return float(slope) if np.isfinite(slope) else 0.0


@dataclass
class Deviations:
    """Expected value and deviation of every period of a series."""

    expected: np.ndarray
    # Deviation in robust standard deviations (0 when the series never departs from its baseline).
    z: np.ndarray
    sigma: float
    # "relative": deviations measured as ratios (log scale); "absolute": as differences.
    scale: str
    # "seasonal" (same point of nearby cycles) or "rolling_median" (surrounding periods).
    baseline: str


def _leave_one_out(transformed: np.ndarray, frequency: str) -> tuple[np.ndarray, np.ndarray, str]:
    """(expected, residual, baseline kind) on the given scale.

    1. Remove the overall trend (Theil-Sen line), so periods near either end are not
       compared with a level the series has since moved away from.
    2. Predict every period from other periods only, two ways: the median of the
       surrounding periods, and the median of the same point in nearby cycles (the
       same weekday in the 4 weeks before and after).
    3. Use the second only when it predicts this series clearly better (errors at
       least 20% smaller, see ``tail_spread``). A real weekly pattern does that;
       without one, the surrounding periods are the better guide.
    """
    count = len(transformed)
    trend = robust_trend(transformed) * np.arange(count)
    detrended = transformed - trend
    window = HALF_WINDOW[frequency]
    nearby = neighbour_median(detrended, [o for step in range(1, window + 1) for o in (-step, step)])
    nearby = np.where(np.isnan(nearby), detrended, nearby)
    expected, kind = nearby, "rolling_median"

    period = SEASON_LENGTH[frequency]
    if period >= 2 and count >= MIN_CYCLES_FOR_SEASONAL_BASELINE * period:
        offsets = [o for cycle in range(1, SEASONAL_NEIGHBOUR_CYCLES + 1) for o in (-cycle * period, cycle * period)]
        same_phase = neighbour_median(detrended, offsets, minimum=MIN_SEASONAL_NEIGHBOURS)
        same_phase = np.where(np.isnan(same_phase), nearby, same_phase)
        if tail_spread(detrended - same_phase) < SEASONAL_ADVANTAGE * tail_spread(detrended - nearby):
            expected, kind = same_phase, "seasonal"
    return expected + trend, detrended - expected, kind


def deviations(values: np.ndarray, frequency: str) -> Deviations:
    """How far each period is from what the other periods say it should have been.

    * **Expected value** — see ``_leave_one_out``: a leave-one-out median, which makes
      the deviations honest (a model fitted to all points would partly absorb each
      point's own noise and make ordinary periods look unusual).
    * **Scale** — deviations are measured as ratios (on a log scale) when that makes
      them more symmetric and every value is non-negative, because sales typically
      vary in proportion to their level; otherwise as plain differences.
    * **z** — the deviation divided by a robust standard deviation (1.4826 x MAD), so
      the yardstick is not inflated by the unusual periods themselves.
    """
    values = np.asarray(values, dtype="float64")
    expected, residual, kind = _leave_one_out(values, frequency)
    scale = "absolute"
    if values.min() >= 0 and np.median(values) > 0:
        log_expected, log_residual, log_kind = _leave_one_out(np.log1p(values), frequency)
        # Prefer plain differences unless ratios are clearly more symmetric.
        if abs(octile_skewness(log_residual)) + SCALE_PREFERENCE_MARGIN < abs(octile_skewness(residual)):
            expected, residual, kind, scale = np.expm1(log_expected), log_residual, log_kind, "relative"
    # Days that are always closed (nothing sold, nothing expected) say nothing about how
    # much open days vary; counting their exact zeros would shrink the yardstick.
    open_periods = ~((values == 0) & (np.abs(expected) < 1e-9))
    sigma = robust_sigma(residual[open_periods] if open_periods.sum() >= 3 else residual)
    z = residual / sigma if sigma > 0 else np.zeros_like(residual)
    return Deviations(expected=expected, z=z, sigma=sigma, scale=scale, baseline=kind)


# --- Design matrices ----------------------------------------------------------------------

# Lagged values and trailing means the tree model sees for each period.
LAGS = {DAY: (1, 2, 3, 7, 14), WEEK: (1, 2, 3, 4), MONTH: (1, 2, 3)}
TRAILING_MEANS = {DAY: (7, 28), WEEK: (4,), MONTH: (3,)}


def lag_warmup(frequency: str) -> int:
    """Periods of history needed before the first row of lag features can be built."""
    return max(*LAGS[frequency], *TRAILING_MEANS[frequency])


def lag_feature_names(frequency: str) -> list[str]:
    names = [f"lag_{lag}" for lag in LAGS[frequency]] + [f"mean_last_{window}" for window in TRAILING_MEANS[frequency]]
    calendar = {DAY: ["day_of_week", "day_of_month", "month", "is_weekend"], WEEK: ["week_of_year", "month"], MONTH: ["month"]}
    return names + calendar[frequency]


def lag_feature_row(history: np.ndarray, timestamp: pd.Timestamp, frequency: str) -> list[float]:
    """Features for the period right after ``history`` — only values known before it."""
    row = [float(history[-lag]) for lag in LAGS[frequency]]
    row += [float(np.mean(history[-window:])) for window in TRAILING_MEANS[frequency]]
    if frequency == DAY:
        row += [timestamp.dayofweek, timestamp.day, timestamp.month, float(timestamp.dayofweek >= 5)]
    elif frequency == WEEK:
        row += [timestamp.isocalendar().week, timestamp.month]
    else:
        row += [timestamp.month]
    return [float(value) for value in row]


def lag_training_matrix(values: np.ndarray, index: pd.DatetimeIndex, frequency: str) -> tuple[np.ndarray, np.ndarray]:
    """(X, y) where row t holds the features for period t built from periods before t."""
    start = lag_warmup(frequency)
    rows = [lag_feature_row(values[:t], index[t], frequency) for t in range(start, len(values))]
    return np.asarray(rows, dtype="float64"), np.asarray(values[start:], dtype="float64")


def periods_since(index: pd.DatetimeIndex, origin: pd.Timestamp, frequency: str) -> np.ndarray:
    """Whole periods between ``origin`` and each timestamp (the linear trend variable)."""
    if frequency == MONTH:
        return ((index.year - origin.year) * 12 + (index.month - origin.month)).to_numpy(dtype="float64")
    days = (index - origin).days.to_numpy(dtype="float64")
    return days / 7.0 if frequency == WEEK else days


def trend_seasonal_design(
    index: pd.DatetimeIndex, origin: pd.Timestamp, frequency: str, *, weekday: bool, month: bool
) -> tuple[np.ndarray, list[str]]:
    """Regression design: linear trend plus optional weekday / month dummy variables.

    The first level of each dummy set is the reference (dropped), which avoids the
    dummy-variable trap with an intercept. Every column is known for future dates.
    """
    columns = [periods_since(index, origin, frequency)]
    names = ["trend"]
    if weekday:
        for day in range(1, 7):
            columns.append((index.dayofweek == day).astype("float64"))
            names.append(f"weekday_{day}")
    if month:
        for number in range(2, 13):
            columns.append((index.month == number).astype("float64"))
            names.append(f"month_{number}")
    return np.column_stack(columns), names
