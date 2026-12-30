"""Calculations for Ask Bizlytics: whatever period, product, customer or comparison a question is about.

The stored evidence answers the questions the analyses were built for ("the last 30
days", "the top products"). A question about anything else ("the last 4 days", "on
Fridays", "how did gloves sell in October", "why did this product fall") needs a
calculation of its own, and this module makes it.

A question becomes a ``Query``: a small form (what to measure, from when to when, for
which product, split by what). It is filled in by the app's own reading of the question
(``interpret``, no language model needed) or by the language model. Either way the form
can only hold these fields, it is validated, and the numbers are computed here from the
caller's own records: a language model never writes a database query and never sees a
sales record. The result is a list of *facts* in the same shape as the stored evidence,
so an answer about them is held to the same grounding checks.

``explain`` says where a change came from: how much of it is more or fewer transactions,
bigger or smaller ones, units or price, and which products and customers moved most.
That is arithmetic on the records, and it adds up exactly. It is not a claim about outside
reasons (a competitor, a festival, a stock-out), which no sales sheet contains.

Customer identifiers are shown to the owner and withheld from the language model:
``for_model`` replaces them with aliases and ``for_owner`` puts them back.
"""

from __future__ import annotations

import difflib
import logging
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session

from app.models import Customer, Product, SalesTransaction
from app.services import dashboard_service
from app.services.ai_evidence_service import count, day, direction, fact, money, percent
from app.services.ai_grounding import EXTREME_DECLINE, EXTREME_GAIN, EXTREME_TOP
from app.services.dataset_service import ResolvedDataset, owned_transactions

logger = logging.getLogger("bizlytics.ai.query")

SOURCE = "Calculated from your sales records"
MAX_QUERIES = 3
MAX_ITEMS = 10
MAX_BUCKETS = 31
MAX_CONTRIBUTORS = 3
# A product or customer that moved the other way is worth a mention from this share of the change.
COUNTER_SHARE = 0.10
MAX_DIMENSION_TEXT = 200
# Beyond ten times, a percentage says less than the two amounts do.
MAX_STATED_CHANGE = 10.0

Metric = Literal[
    "revenue", "quantity", "transactions", "average_transaction", "average_price", "customers", "new_customers", "products"
]
GroupBy = Literal["day", "week", "month", "weekday", "product", "customer", "category", "location"]

# metric -> (what it is called, the dataset fields it needs)
METRICS: dict[str, tuple[str, tuple[str, ...]]] = {
    "revenue": ("Revenue", ()),
    "quantity": ("The number of units sold", ("quantity",)),
    "transactions": ("The number of transactions", ("transaction_id",)),
    "average_transaction": ("The average transaction value", ("transaction_id",)),
    "average_price": ("The average revenue per unit", ("quantity",)),
    "customers": ("The number of customers who bought", ("customer_id",)),
    "new_customers": ("The number of first-time customers", ("customer_id",)),
    "products": ("The number of different products sold", ("product",)),
}
MONEY_METRICS = frozenset({"revenue", "average_transaction", "average_price"})
# What a breakdown by product, customer, category or location can rank.
ITEM_METRICS = frozenset({"revenue", "quantity", "transactions"})
DIMENSION_FIELD = {"product": "product", "customer": "customer_id", "category": "category", "location": "location"}
WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTH_NAMES = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
               "november", "december")  # fmt: skip
PLURAL = {"product": "products", "customer": "customers", "category": "categories", "location": "locations"}

# Said after an explanation: what the records can and cannot show.
BEHIND_NOTE = (
    "This shows where the change came from in your sales records. "
    "It does not show outside reasons, such as competitors, stock or festivals."
)


# --- The form -------------------------------------------------------------------------------------


class Query(BaseModel):
    """One calculation. Anything that is not one of these fields cannot be asked for."""

    model_config = ConfigDict(extra="ignore")

    operation: Literal["total", "compare", "breakdown", "explain"] = "total"
    metric: Metric = "revenue"
    start: date | None = None
    end: date | None = None
    compare_start: date | None = None
    compare_end: date | None = None
    group_by: GroupBy | None = None
    order: Literal["highest", "lowest", "growth", "decline", "date"] = "highest"
    limit: int = Field(default=5, ge=1, le=MAX_BUCKETS)
    product: str | None = Field(default=None, max_length=MAX_DIMENSION_TEXT)
    customer: str | None = Field(default=None, max_length=MAX_DIMENSION_TEXT)
    category: str | None = Field(default=None, max_length=MAX_DIMENSION_TEXT)
    location: str | None = Field(default=None, max_length=MAX_DIMENSION_TEXT)

    @field_validator("start", "end", "compare_start", "compare_end", "group_by", "product", "customer", "category", "location",
                     mode="before")  # fmt: skip
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().casefold() in ("", "null", "none", "n/a", "all"):
            return None
        return value

    @field_validator("limit", mode="before")
    @classmethod
    def _limit_in_range(cls, value: Any) -> Any:
        if value is None:
            return 5
        return min(max(value, 1), MAX_BUCKETS) if isinstance(value, int) and not isinstance(value, bool) else value


def parse_queries(raw: Any) -> list[Query]:
    """The valid queries among what a language model asked for. Never raises."""
    if not isinstance(raw, list):
        return []
    queries = []
    for item in raw[:MAX_QUERIES]:
        if not isinstance(item, dict):
            continue
        # A null where a default exists means "the default".
        cleaned = {key: value for key, value in item.items() if value is not None}
        try:
            queries.append(Query.model_validate(cleaned))
        except ValidationError as exc:
            logger.info("Ignored a malformed query: %s", "; ".join(error["msg"] for error in exc.errors()[:3]))
    return queries


# --- Small helpers --------------------------------------------------------------------------------


@dataclass
class Period:
    start: date
    end: date

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    @property
    def text(self) -> str:
        if self.start == self.end:
            return f"{WEEKDAY_NAMES[self.start.weekday()]} {day(self.start)}"
        return f"{day(self.start)} to {day(self.end)} ({count(self.days, 'day')})"

    @property
    def phrase(self) -> str:
        return f"on {self.text}" if self.start == self.end else f"from {self.text}"

    def values(self, prefix: str = "") -> dict[str, str]:
        return {f"{prefix}start": self.start.isoformat(), f"{prefix}end": self.end.isoformat()}


@dataclass
class Filters:
    """The records a query is about, and how to say so."""

    where: list[Any] = field(default_factory=list)
    text: str = ""
    entities: list[str] = field(default_factory=list)
    topic: str = "sales"
    product: bool = False
    customer: bool = False
    problem: str | None = None


def _month_end(value: date) -> date:
    following = date(value.year + value.month // 12, value.month % 12 + 1, 1)
    return following - timedelta(days=1)


def _months_back(value: date, months: int) -> date:
    """The same day ``months`` earlier, or the last day of that month when it is shorter."""
    index = value.year * 12 + value.month - 1 - months
    first = date(index // 12, index % 12 + 1, 1)
    return first.replace(day=min(value.day, _month_end(first).day))


def _quantity(value: float) -> str:
    rounded = round(float(value), 2)
    return f"{rounded:,.0f}" if rounded == int(rounded) else f"{rounded:,.2f}"


def _key(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9.]+", text.casefold()))


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("es") and token[-3] in "sxz":
        return token[:-2]
    return token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token


def customer_label(external_id: str) -> str:
    """A name as it is; a bare code ("1042") said to be a customer."""
    return external_id if sum(letter.isalpha() for letter in external_id) >= 3 else f"customer {external_id}"


# --- The engine -----------------------------------------------------------------------------------


class SalesQueries:
    """Answers queries about one dataset — always and only the caller's own (``owned_transactions``)."""

    def __init__(self, db: Session, dataset: ResolvedDataset):
        self._db = db
        self._dataset = dataset
        self._business_id = dataset.data_source.business_id
        self._currency = dataset.profile.currency
        self._products: list[str] | None = None
        self._customers: list[str] | None = None
        self._aliases: dict[str, str] = {}
        self._number = 0
        st = SalesTransaction
        self.first, self.last = db.execute(
            select(func.min(st.sale_date), func.max(st.sale_date)).where(*owned_transactions(dataset))
        ).one()

    @property
    def ready(self) -> bool:
        return self.first is not None and self.last is not None

    def has(self, name: str) -> bool:
        return self._dataset.has(name)

    # --- Customer identifiers: for the owner's eyes only ---

    def _alias(self, label: str) -> str:
        if label not in self._aliases:
            self._aliases[label] = f"Customer Q{len(self._aliases) + 1}"
        return self._aliases[label]

    def _swap(self, text: str, pairs: Iterable[tuple[str, str]]) -> str:
        for old, new in sorted(pairs, key=lambda pair: -len(pair[0])):
            text = re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda _match, new=new: new, text, flags=re.IGNORECASE)
        return text

    def for_model(self, item: dict[str, Any]) -> dict[str, Any]:
        """The fact as a language model may see it: customers under an alias."""
        if not self._aliases:
            return item
        pairs = list(self._aliases.items())
        return {
            **item,
            "statement": self._swap(item["statement"], pairs),
            "entities": [self._swap(name, pairs) for name in item["entities"]],
            "values": {key: self._swap(value, pairs) if isinstance(value, str) else value for key, value in item["values"].items()},
        }

    def text_for_model(self, text: str) -> str:
        """The owner's question, with any customer it names under an alias."""
        return self._swap(text, self._aliases.items())

    def for_owner(self, text: str) -> str:
        return self._swap(text, [(alias, label) for label, alias in self._aliases.items()])

    # --- Names in the dataset ---

    def product_names(self) -> list[str]:
        if self._products is None:
            st = SalesTransaction
            self._products = list(
                self._db.scalars(
                    select(Product.name).distinct()
                    .join(st, st.product_id == Product.id)
                    .where(*owned_transactions(self._dataset), Product.business_id == self._business_id)
                )
            ) if self.has("product") else []  # fmt: skip
        return self._products

    def customer_ids(self) -> list[str]:
        if self._customers is None:
            st = SalesTransaction
            self._customers = list(
                self._db.scalars(
                    select(Customer.external_id).distinct()
                    .join(st, st.customer_id == Customer.id)
                    .where(*owned_transactions(self._dataset), Customer.business_id == self._business_id)
                )
            ) if self.has("customer_id") else []  # fmt: skip
        return self._customers

    def _column_values(self, column: Any) -> list[str]:
        return list(
            self._db.scalars(select(column).distinct().where(*owned_transactions(self._dataset), column.is_not(None)))
        )

    @staticmethod
    def match(term: str, names: list[str]) -> list[str]:
        """The names ``term`` means: the name itself, every name containing its words, or a close spelling."""
        wanted = _key(term)
        if not wanted:
            return []
        exact = [name for name in names if _key(name) == wanted]
        if exact:
            return exact
        tokens = [_stem(token) for token in wanted.split()]
        containing = []
        for name in names:
            words = {_stem(word) for word in _key(name).split()}
            if all(token in words or any(len(token) >= 4 and word.startswith(token) for word in words) for token in tokens):
                containing.append(name)
        if containing:
            return sorted(containing)
        by_key = {_key(name): name for name in names}
        close = difflib.get_close_matches(wanted, list(by_key), n=1, cutoff=0.78)
        return [by_key[close[0]]] if close else []

    def _filters(self, query: Query) -> Filters:
        result = Filters()
        st = SalesTransaction
        if query.product:
            if not self.has("product"):
                result.problem = f"Products cannot be looked up. {self._dataset.missing_reason(['product'])}"
                return result
            names = self.match(query.product, self.product_names())
            if not names:
                result.problem = f'No product matching "{query.product}" is in the sheet.'
                return result
            ids = select(Product.id).where(
                Product.data_source_id == self._dataset.data_source.id, Product.business_id == self._business_id,
                Product.name.in_(names),
            )  # fmt: skip
            result.where.append(st.product_id.in_(ids))
            result.product, result.topic = True, "products"
            if len(names) == 1:
                result.text += f" for {names[0]}"
                result.entities.append(names[0])
            else:
                result.text += f' for the {len(names)} products matching "{query.product}"'
        if query.customer:
            if not self.has("customer_id"):
                result.problem = f"Customers cannot be looked up. {self._dataset.missing_reason(['customer_id'])}"
                return result
            term = re.sub(r"^\s*customer\s+", "", self.for_owner(query.customer), flags=re.IGNORECASE)
            names = self.match(term, self.customer_ids())
            if not names:
                result.problem = "No customer matching that name is in the sheet."
                return result
            ids = select(Customer.id).where(
                Customer.data_source_id == self._dataset.data_source.id, Customer.business_id == self._business_id,
                Customer.external_id.in_(names),
            )  # fmt: skip
            result.where.append(st.customer_id.in_(ids))
            result.customer, result.topic = True, "customers"
            if len(names) == 1:
                label = customer_label(names[0])
                self._alias(label)
                result.text += f" from {label}"
                result.entities.append(label)
            else:
                result.text += f" from {len(names)} matching customers"
        for name, value, column in (("category", query.category, st.category), ("location", query.location, st.location)):
            if not value:
                continue
            if not self.has(name):
                result.problem = f"This cannot be looked up by {name}. {self._dataset.missing_reason([name])}"
                return result
            names = self.match(value, self._column_values(column))
            if not names:
                result.problem = f'No {name} matching "{value}" is in the sheet.'
                return result
            result.where.append(column.in_(names))
            result.text += f" in {names[0]}" if len(names) == 1 else f' in the {len(names)} {PLURAL[name]} matching "{value}"'
            if len(names) == 1:
                result.entities.append(names[0])
        return result

    # --- Measuring ---

    def _within(self, period: Period | None, extra: list[Any]) -> list[Any]:
        st = SalesTransaction
        where = [*owned_transactions(self._dataset), *extra]
        if period is not None:
            where += [st.sale_date >= period.start, st.sale_date <= period.end]
        return where

    def measure(self, period: Period | None, extra: list[Any]) -> dict[str, float]:
        st = SalesTransaction
        row = self._db.execute(
            select(
                func.sum(st.sales_amount), func.sum(st.quantity), func.count(distinct(st.transaction_ref)), func.count(),
                func.count(distinct(st.customer_id)), func.count(distinct(st.product_id)), func.count(distinct(st.sale_date)),
            ).where(*self._within(period, extra))
        ).one()  # fmt: skip
        revenue, quantity, transactions, records, customers, products, days = (float(value or 0) for value in row)
        return {
            "revenue": round(revenue, 2), "quantity": round(quantity, 4), "transactions": transactions, "records": records,
            "customers": customers, "products": products, "days": days,
            "average_transaction": round(revenue / transactions, 2) if transactions else 0.0,
            "average_price": round(revenue / quantity, 2) if quantity else 0.0,
        }  # fmt: skip

    def _new_customers(self, period: Period, extra: list[Any]) -> int:
        st = SalesTransaction
        firsts = (
            select(func.min(st.sale_date).label("first"))
            .where(*owned_transactions(self._dataset), *extra, st.customer_id.is_not(None))
            .group_by(st.customer_id)
            .subquery()
        )
        return self._db.scalar(
            select(func.count()).select_from(firsts).where(firsts.c.first >= period.start, firsts.c.first <= period.end)
        ) or 0  # fmt: skip

    def _value(self, metric: str, measured: dict[str, float], period: Period, extra: list[Any]) -> float:
        return float(self._new_customers(period, extra)) if metric == "new_customers" else measured[metric]

    def say(self, metric: str, value: float) -> str:
        return money(value, self._currency) if metric in MONEY_METRICS else _quantity(value)

    def _by(self, group: str, period: Period | None, extra: list[Any]) -> dict[str, dict[str, float]]:
        """Measures per product, customer, category or location."""
        st = SalesTransaction
        measures = (func.sum(st.sales_amount), func.sum(st.quantity), func.count(distinct(st.transaction_ref)))
        where = self._within(period, extra)
        if group == "product":
            statement = (
                select(Product.name, *measures).join(Product, Product.id == st.product_id)
                .where(*where, Product.business_id == self._business_id).group_by(Product.id, Product.name)
            )  # fmt: skip
        elif group == "customer":
            statement = (
                select(Customer.external_id, *measures).join(Customer, Customer.id == st.customer_id)
                .where(*where, Customer.business_id == self._business_id).group_by(Customer.id, Customer.external_id)
            )  # fmt: skip
        else:
            column = st.category if group == "category" else st.location
            statement = select(column, *measures).where(*where, column.is_not(None)).group_by(column)
        found = {}
        for name, revenue, quantity, transactions in self._db.execute(statement).all():
            label = customer_label(name) if group == "customer" else name
            found[label] = {"revenue": round(float(revenue or 0), 2), "quantity": round(float(quantity or 0), 4),
                            "transactions": float(transactions or 0)}  # fmt: skip
        return found

    # --- Periods ---

    def _period(self, start: date | None, end: date | None) -> tuple[Period | None, str | None]:
        """(the part of the asked period the sheet covers, why there is none)."""
        assert self.first is not None and self.last is not None
        asked_start, asked_end = start or self.first, end or self.last
        if asked_start > asked_end:
            asked_start, asked_end = asked_end, asked_start
        covered = f"The sheet covers {day(self.first)} to {day(self.last)}"
        if asked_start > self.last:
            return None, f"{covered}, so there are no sales to measure after {day(self.last)}. Later dates can only be forecast."
        if asked_end < self.first:
            return None, f"{covered}, so there are no sales to measure before {day(self.first)}."
        return Period(max(asked_start, self.first), min(asked_end, self.last)), None

    def _previous(self, query: Query, period: Period) -> tuple[Period | None, str]:
        """(the period to compare with, what to call it)."""
        assert self.first is not None
        if query.compare_start and query.compare_end:
            other, _ = self._period(query.compare_start, query.compare_end)
            return other, "" if other else ""
        if query.start is None and query.end is None and query.operation != "explain":
            return None, ""
        if period.days == 1:
            other, name = Period(period.start - timedelta(days=7), period.end - timedelta(days=7)), "the same weekday one week before"
        elif period.start.day == 1 and period.start.month == period.end.month and period.start.year == period.end.year and period.days >= 7:
            start = _months_back(period.start, 1)
            whole = period.end == _month_end(period.end)
            end = _month_end(start) if whole else start.replace(day=min(period.end.day, _month_end(start).day))
            other, name = Period(start, end), "the month before" if whole else "the same days of the month before"
        else:
            other = Period(period.start - timedelta(days=period.days), period.start - timedelta(days=1))
            name = f"the {count(period.days, 'day')} before"
        return (other, name) if other.start >= self.first else (None, "")

    # --- Facts ---

    def _fact(self, statement: str, *, part: str = "", topic: str = "sales", values: dict[str, Any] | None = None,
              entities: list[str] | None = None, available: bool = True, extreme: str | None = None) -> dict[str, Any]:  # fmt: skip
        return fact(f"query.{self._number}{f'.{part}' if part else ''}", topic, statement, SOURCE, values=values,
                    entities=entities, available=available, extreme=extreme)  # fmt: skip

    def _missing(self, *fields: str) -> list[dict[str, Any]]:
        return [self._fact(f"This cannot be calculated. {self._dataset.missing_reason(list(fields))}", available=False)]

    def run(self, query: Query) -> list[dict[str, Any]]:
        """The facts that answer ``query``. Always at least one, if only to say why it cannot be answered."""
        self._number += 1
        if not self.ready:
            return [self._fact("There are no sales to measure yet.", available=False)]
        needed = [name for name in METRICS[query.metric][1] if not self.has(name)]
        if query.group_by in DIMENSION_FIELD and not self.has(DIMENSION_FIELD[query.group_by]):
            needed.append(DIMENSION_FIELD[query.group_by])
        if needed:
            return self._missing(*dict.fromkeys(needed))
        filters = self._filters(query)
        if filters.problem:
            return [self._fact(filters.problem, available=False)]
        period, problem = self._period(query.start, query.end)
        if period is None:
            return [self._fact(problem or "", available=False)]
        if query.operation == "explain":
            return self._explain(query, period, filters)
        if query.operation == "breakdown" or query.group_by:
            if query.group_by in DIMENSION_FIELD:
                return self._items(query, period, filters)
            return self._over_time(query, period, filters)
        return [self._total(query, period, filters)]

    def run_all(self, queries: Iterable[Query]) -> list[dict[str, Any]]:
        facts: list[dict[str, Any]] = []
        for query in list(queries)[:MAX_QUERIES]:
            facts += self.run(query)
        return facts

    # A figure for a period, next to the period before.

    def _total(self, query: Query, period: Period, filters: Filters) -> dict[str, Any]:
        metric, label = query.metric, METRICS[query.metric][0]
        measured = self.measure(period, filters.where)
        value = self._value(metric, measured, period, filters.where)
        whole = period.start == self.first and period.end == self.last and query.start is None and query.end is None
        when = f"over the whole sheet, {period.text}," if whole else period.phrase
        statement = f"{label}{filters.text} {when} was {self.say(metric, value)}"
        if metric == "revenue" and self.has("transaction_id") and measured["transactions"]:
            statement += f" from {count(int(measured['transactions']), 'transaction')}"
        statement += "."
        values: dict[str, Any] = {"metric": metric, "value": value, **period.values()}
        if measured["records"] == 0:
            statement += (
                " No sales are recorded then. The sheet does not say whether the business was closed or the sales were not entered."
            )
        previous, name = self._previous(query, period)
        if previous is not None:
            before = self._value(metric, self.measure(previous, filters.where), previous, filters.where)
            values.update({"previous": before, **previous.values("previous_")})
            statement += " " + self._versus(metric, value, before, previous, name)
        elif query.start is not None or query.compare_start is not None:
            statement += " The sheet has no full earlier period to compare it with."
        return self._fact(statement, topic=filters.topic, values=values, entities=filters.entities)

    def _versus(self, metric: str, value: float, before: float, previous: Period, name: str) -> str:
        named = f"{name}, {previous.text}," if name else f"{previous.text},"
        difference = round(value - before, 2)
        if difference == 0:
            return f"That is the same as {named} which had {self.say(metric, before)}."
        relative = f" ({percent(difference / before)})" if before and abs(difference / before) <= MAX_STATED_CHANGE else ""
        return (
            f"That is {direction(difference)} by {self.say(metric, abs(difference))}{relative} than {named} "
            f"which had {self.say(metric, before)}."
        )

    # Products, customers, categories or locations.

    def _items(self, query: Query, period: Period, filters: Filters) -> list[dict[str, Any]]:
        group = query.group_by or "product"
        metric = query.metric if query.metric in ITEM_METRICS else "revenue"
        topic = "customers" if group == "customer" else "products" if group == "product" else group
        current = self._by(group, period, filters.where)
        if not current:
            return [self._fact(f"No {PLURAL[group]} have sales{filters.text} {period.phrase}.", available=False)]
        limit = min(query.limit, MAX_ITEMS)
        what = {"revenue": "revenue", "quantity": "units sold", "transactions": "transactions"}[metric]
        if query.order in ("growth", "decline"):
            return self._movers(query, period, filters, current, metric, what, topic, limit)

        total = sum(row[metric] for row in current.values())
        ranked = sorted(current.items(), key=lambda item: (item[1][metric] if query.order == "lowest" else -item[1][metric], item[0]))
        chosen = ranked[:limit]
        rank_word = "lowest" if query.order == "lowest" else "highest"
        summary = self._fact(
            f"{count(len(current), group, PLURAL[group])} had sales{filters.text} {period.phrase}. "
            f"The {len(chosen)} with the {rank_word} {what} {'is' if len(chosen) == 1 else 'are'} listed here.",
            topic=topic, values=period.values(),
        )  # fmt: skip
        facts = [summary]
        for rank, (name, row) in enumerate(chosen, start=1):
            if group == "customer":
                self._alias(name)
            part_of = row[metric] / total if total and metric != "transactions" else 0.0
            share = f" ({percent(part_of)} of the total)" if part_of >= 0.0005 else ""
            place = f"#{rank} by {rank_word} {what}" if query.order == "lowest" else f"#{rank}"
            facts.append(
                self._fact(
                    f"{place}: {name} with {self.say(metric, row[metric]) if metric == 'revenue' else f'{_quantity(row[metric])} {what}'}{share}.",
                    part=str(rank), topic=topic, values={"rank": rank, "value": row[metric], **period.values()}, entities=[name],
                    extreme=EXTREME_TOP if rank == 1 and query.order != "lowest" else None,
                )
            )  # fmt: skip
        return facts

    def _movers(self, query: Query, period: Period, filters: Filters, current: dict[str, dict[str, float]], metric: str, what: str,
                topic: str, limit: int) -> list[dict[str, Any]]:  # fmt: skip
        group = query.group_by or "product"
        if query.start is None and query.end is None:
            period = self._default_window()
            current = self._by(group, period, filters.where)
        previous, name = self._previous(query.model_copy(update={"start": period.start, "end": period.end}), period)
        if previous is None:
            return [self._fact("The sheet has no full earlier period to compare with.", available=False)]
        before = self._by(group, previous, filters.where)
        rows = []
        for item in current.keys() | before.keys():
            now, then = current.get(item, {}).get(metric, 0.0), before.get(item, {}).get(metric, 0.0)
            rows.append((item, now, then, round(now - then, 2)))
        rising = query.order == "growth"
        rows = sorted((row for row in rows if (row[3] > 0) == rising and row[3] != 0), key=lambda row: (-abs(row[3]), row[0]))
        chosen = rows[:limit]
        compared = f"{name}, {previous.text}" if name else previous.text
        way = "rose" if rising else "fell"
        if not chosen:
            return [self._fact(f"No {group} {way} in {what}{filters.text} {period.phrase}, compared with {compared}.", topic=topic,
                               values={**period.values(), **previous.values("previous_")})]  # fmt: skip
        facts = [
            self._fact(
                f"{count(len(rows), group, PLURAL[group])} {way} in {what}{filters.text} {period.phrase}, compared with {compared}. "
                f"The {len(chosen)} that moved the most {'is' if len(chosen) == 1 else 'are'} listed here.",
                topic=topic, values={**period.values(), **previous.values("previous_")},
            )  # fmt: skip
        ]
        for rank, (item, now, then, change) in enumerate(chosen, start=1):
            if group == "customer":
                self._alias(item)
            facts.append(
                self._fact(
                    self._moved(item, metric, now, then, change, most=rank == 1),
                    part=str(rank), topic=topic, entities=[item],
                    values={"rank": rank, "value": now, "previous": then, **period.values(), **previous.values("previous_")},
                    extreme=(EXTREME_GAIN if rising else EXTREME_DECLINE) if rank == 1 else None,
                )
            )  # fmt: skip
        return facts

    def _moved(self, name: str, metric: str, now: float, then: float, change: float, *, most: bool = False) -> str:
        way = ("rose" if change > 0 else "fell") + (" the most," if most else "")
        relative = f" ({percent(change / then)})" if then and abs(change / then) <= MAX_STATED_CHANGE else ""
        tail = " None was bought in the later period." if now == 0 else " None was bought in the earlier period." if then == 0 else ""
        return f"{name} {way} by {self.say(metric, abs(change))}{relative}, from {self.say(metric, then)} to {self.say(metric, now)}.{tail}"

    # Days, weeks, months, weekdays.

    def _over_time(self, query: Query, period: Period, filters: Filters) -> list[dict[str, Any]]:
        metric = query.metric
        if query.group_by == "weekday":
            return self._weekdays(query, period, filters)
        buckets, unit = self._buckets(query.group_by or "day", period)
        rows = [(bucket, self._value(metric, self.measure(bucket, filters.where), bucket, filters.where)) for bucket in buckets]
        what = METRICS[metric][0][0].lower() + METRICS[metric][0][1:]
        complete = [row for row in rows if unit == "day" or self._is_whole(row[0], unit)] or rows
        best, worst = max(complete, key=lambda row: row[1]), min(complete, key=lambda row: row[1])
        statement = f"This is {what}{filters.text} per {unit} {period.phrase}, {count(len(rows), unit)} in all."
        if len(complete) > 1 and best[1] != worst[1]:
            statement += (
                f" The highest was {best[0].text} with {self.say(metric, best[1])} and the lowest was {worst[0].text} "
                f"with {self.say(metric, worst[1])}."
            )
        facts = [self._fact(statement, topic=filters.topic, values=period.values(), entities=filters.entities)]
        if query.order == "date" or len(rows) <= query.limit:
            chosen = rows[:MAX_BUCKETS]
        else:
            chosen = sorted(complete, key=lambda row: row[1], reverse=query.order not in ("lowest", "decline"))[: query.limit]
        for number, (bucket, value) in enumerate(chosen, start=1):
            facts.append(
                self._fact(f"{bucket.text}: {self.say(metric, value)}.", part=str(number), topic=filters.topic,
                           values={"value": value, **bucket.values()}, entities=filters.entities)  # fmt: skip
            )
        return facts

    def _buckets(self, unit: str, period: Period) -> tuple[list[Period], str]:
        # Never more than MAX_BUCKETS: a longer span is read in weeks, then months.
        if unit == "day" and period.days > MAX_BUCKETS * 5:
            unit = "week"
        if unit == "week" and period.days > MAX_BUCKETS * 7:
            unit = "month"
        buckets, cursor = [], period.start
        while cursor <= period.end:
            if unit == "day":
                stop = cursor
            elif unit == "week":
                stop = cursor + timedelta(days=6 - cursor.weekday())
            else:
                stop = _month_end(cursor)
            buckets.append(Period(cursor, min(stop, period.end)))
            cursor = stop + timedelta(days=1)
        return buckets, unit

    @staticmethod
    def _is_whole(bucket: Period, unit: str) -> bool:
        return bucket.days == 7 if unit == "week" else bucket.start.day == 1 and bucket.end == _month_end(bucket.start)

    def _weekdays(self, query: Query, period: Period, filters: Filters) -> list[dict[str, Any]]:
        metric = query.metric if query.metric in ("revenue", "quantity", "transactions") else "revenue"
        st = SalesTransaction
        rows = self._db.execute(
            select(st.sale_date, func.sum(st.sales_amount), func.sum(st.quantity), func.count(distinct(st.transaction_ref)))
            .where(*self._within(period, filters.where)).group_by(st.sale_date)
        ).all()  # fmt: skip
        position = {"revenue": 1, "quantity": 2, "transactions": 3}[metric]
        totals: dict[int, float] = defaultdict(float)
        for row in rows:
            totals[row[0].weekday()] += float(row[position] or 0)
        # Every such day in the period counts, with or without sales.
        occurrences: dict[int, int] = defaultdict(int)
        for offset in range(period.days):
            occurrences[(period.start + timedelta(days=offset)).weekday()] += 1
        averages = {number: totals[number] / occurrences[number] for number in occurrences}
        ranked = sorted(averages, key=lambda number: -averages[number])
        what = {"revenue": "revenue", "quantity": "units sold", "transactions": "transactions"}[metric]
        best, worst = ranked[0], ranked[-1]
        facts = [
            self._fact(
                f"This is the average {what}{filters.text} by weekday {period.phrase}. {WEEKDAY_NAMES[best]} is the highest with "
                f"{self.say(metric, averages[best])} and {WEEKDAY_NAMES[worst]} is the lowest with {self.say(metric, averages[worst])}.",
                topic=filters.topic, entities=filters.entities,
                values={**period.values(), "weekdays": " ".join(f"{WEEKDAY_NAMES[n]} {WEEKDAY_NAMES[n]}s" for n in averages)},
            )  # fmt: skip
        ]
        for number in ranked if query.order != "date" else sorted(averages):
            name = WEEKDAY_NAMES[number]
            facts.append(
                self._fact(
                    f"{name}: an average of {self.say(metric, averages[number])} over {count(occurrences[number], name)}, "
                    f"{self.say(metric, totals[number])} in total.",
                    part=str(number + 1), topic=filters.topic, entities=filters.entities,
                    values={**period.values(), "weekday": f"{name} {name}s"},
                )
            )  # fmt: skip
        return facts

    # --- Where a change came from ---

    def _explain(self, query: Query, period: Period, filters: Filters) -> list[dict[str, Any]]:
        if query.start is None and query.end is None:
            period = self._default_window()
        previous, name = self._previous(query.model_copy(update={"start": period.start, "end": period.end}), period)
        headline = self._total(
            query.model_copy(update={"metric": "revenue", "start": period.start, "end": period.end}), period, filters
        )
        if previous is None:
            return [headline]
        now, before = self.measure(period, filters.where), self.measure(previous, filters.where)
        change = round(now["revenue"] - before["revenue"], 2)
        headline["values"]["change"] = change
        # With nothing sold in one of the periods there is nothing to split up: the headline says so.
        facts = [headline]
        if change == 0 or now["revenue"] <= 0 or before["revenue"] <= 0:
            return facts
        topic, dates = filters.topic, {**period.values(), **previous.values("previous_")}
        by_units = filters.product and self.has("quantity") and now["quantity"] > 0 and before["quantity"] > 0
        if not by_units and self.has("transaction_id") and now["transactions"] and before["transactions"]:
            facts.append(self._two_parts("transactions", filters, topic, dates, change, "The number of transactions",
                                         before["transactions"], now["transactions"], "the average transaction",
                                         before["average_transaction"], now["average_transaction"],
                                         before["revenue"], now["revenue"]))  # fmt: skip
        if by_units:
            facts.append(self._two_parts("units", filters, topic, dates, change, "The number of units sold",
                                         before["quantity"], now["quantity"], "the average revenue per unit",
                                         before["average_price"], now["average_price"],
                                         before["revenue"], now["revenue"]))  # fmt: skip
        for group in ("product", "customer"):
            # Split by whatever the question has not already fixed.
            if not self.has(DIMENSION_FIELD[group]) or (group == "product" and filters.product) or (group == "customer" and filters.customer):
                continue
            facts += self._contributors(group, period, previous, filters, change, dates)
        return facts

    def _default_window(self) -> Period:
        assert self.first is not None and self.last is not None
        growth = dashboard_service.revenue_growth(self._db, self._dataset, self.first, self.last)
        days = growth.get("window_days") or max(((self.last - self.first).days + 1) // 2, 1)
        return Period(self.last - timedelta(days=days - 1), self.last)

    def _two_parts(self, part: str, filters: Filters, topic: str, dates: dict[str, str], change: float, volume: str, volume_before: float,
                   volume_now: float, rate: str, rate_before: float, rate_now: float, before: float, now: float) -> dict[str, Any]:  # fmt: skip
        """Split a change in revenue = volume x rate into its two parts, which add up to it exactly (logarithmic mean)."""
        weight = (now - before) / math.log(now / before) if now != before else now
        from_volume = round(weight * math.log(volume_now / volume_before), 2)
        from_rate = round(change - from_volume, 2)

        def moved(name: str, then: float, later: float, shown: Any) -> str:
            if round(then, 2) == round(later, 2):
                return f"{name} stayed at {shown(later)}"
            return f"{name} went from {shown(then)} to {shown(later)} ({percent((later - then) / then)} {direction(later - then)})"

        def effect(amount: float, what: str) -> str:
            if round(amount, 2) == 0:
                return f"{what} made no difference"
            return f"{what} {'added' if amount > 0 else 'took away'} {money(abs(amount), self._currency)}"

        main = volume[0].lower() + volume[1:] if abs(from_volume) >= abs(from_rate) else rate
        statement = (
            f"{moved(volume, volume_before, volume_now, _quantity)}, and "
            f"{moved(rate, rate_before, rate_now, lambda value: money(value, self._currency))}. "
            f"{effect(from_volume, volume)} and {effect(from_rate, rate)}. The larger part of the change came from {main}."
        )
        if filters.text:
            statement = f"Looking only{filters.text}: {statement[0].lower()}{statement[1:]}"
        return self._fact(statement, part=part, topic=topic, values={**dates, "from_volume": from_volume, "from_rate": from_rate},
                          entities=filters.entities)  # fmt: skip

    def _contributors(self, group: str, period: Period, previous: Period, filters: Filters, change: float,
                      dates: dict[str, str]) -> list[dict[str, Any]]:  # fmt: skip
        now, before = self._by(group, period, filters.where), self._by(group, previous, filters.where)
        rows = []
        for name in now.keys() | before.keys():
            later, then = now.get(name, {}).get("revenue", 0.0), before.get(name, {}).get("revenue", 0.0)
            rows.append((name, later, then, round(later - then, 2)))
        same = sorted((row for row in rows if row[3] * change > 0), key=lambda row: (-abs(row[3]), row[0]))[:MAX_CONTRIBUTORS]
        against = sorted((row for row in rows if row[3] * change < 0), key=lambda row: (-abs(row[3]), row[0]))[:1]
        against = [row for row in against if abs(row[3]) >= COUNTER_SHARE * abs(change)]
        topic = "customers" if group == "customer" else "products"
        facts = []
        for number, (name, later, then, moved) in enumerate([*same, *against], start=1):
            if group == "customer":
                self._alias(name)
            share = abs(moved) / abs(change)
            opposite = moved * change < 0
            first = number == 1 and not opposite
            note = f" It moved the other way, against {percent(share)} of the overall change." if opposite else (
                f" That equals {percent(share)} of the overall change.")  # fmt: skip
            facts.append(
                self._fact(
                    f"Among {PLURAL[group]}, {self._moved(name, 'revenue', later, then, moved, most=first)}{note}",
                    part=f"{group}.{number}", topic=topic, entities=[name, *filters.entities],
                    values={**dates, "change": moved, "opposite": opposite},
                    extreme=(EXTREME_GAIN if moved > 0 else EXTREME_DECLINE) if first else None,
                )
            )  # fmt: skip
        return facts


# --- Reading a question without a language model ---------------------------------------------------

_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "couple of": 2, "couple": 2, "three": 3, "few": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fourteen": 14, "fifteen": 15, "twenty": 20, "thirty": 30,
            "sixty": 60, "ninety": 90}  # fmt: skip
_COUNT = r"(\d{1,4}|" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + r")"
_LAST_N = re.compile(rf"\b(?:last|past|previous|recent|latest|prior)\s+{_COUNT}\s*(day|week|month|year)s?\b", re.I)
_N_AGO = re.compile(rf"\b{_COUNT}\s*(day|week|month)s?\s+ago\b", re.I)
_UNIT = re.compile(r"\b(last|past|previous|this|current)\s+(week|month|year)\b", re.I)
_LAST_WEEKDAY = re.compile(r"(?:last|past|previous|this)\s+(mon|tues|wednes|thurs|fri|satur|sun)day", re.I)
_ONE_WEEKDAY = re.compile(r"(?:mon|tues|wednes|thurs|fri|satur|sun)day", re.I)
_DAY_WORD = re.compile(r"\b(today|yesterday)\b", re.I)
_MONTH_TOKEN = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_DM = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_TOKEN}\b\.?(?:,?\s+(\d{{4}}))?", re.I)
_DATE_MD = re.compile(rf"\b{_MONTH_TOKEN}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?!\d)(?:,?\s+(\d{{4}}))?", re.I)
_PART_OF_MONTH = re.compile(
    rf"\b(first|second|third|fourth|fifth|last|1st|2nd|3rd|4th|5th)\s+(week|half)(?:\s+(?:of|in)\s+(?:the\s+month\s+of\s+)?{_MONTH_TOKEN}\b\.?(?:\s+(\d{{4}}))?)?",
    re.I,
)
_ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_ONLY = re.compile(rf"\b{_MONTH_TOKEN}\b\.?(?:\s+(\d{{4}})\b)?", re.I)
_RANGE_WORD = re.compile(r"\b(from|between|to|until|till|through|and|-|–)\b", re.I)
_COMPARE_WORD = re.compile(r"\b(compar\w+|vs\.?|versus|than|against)\b", re.I)
_FUTURE = re.compile(r"\b(next|tomorrow|upcoming|forecast\w*|predict\w*|projection\w*|future|expect\w*|will)\b", re.I)
_TOGETHER = re.compile(r"\b(together|bundle\w*|baskets?|pairs?|pairing\w*|combos?|cross-?sell\w*)\b", re.I)
_WHY = re.compile(r"\b(why|reasons?|cause[sd]?|because|explain|behind|what happened|how come)\b", re.I)
_UNITS = re.compile(r"\b(units?|quantit(?:y|ies)|pieces|pcs|volume)\b", re.I)
_BILLS = re.compile(r"\b(bills?|transactions?|orders?|invoices?|receipts?)\b", re.I)
_AVERAGE = re.compile(r"\b(average|avg|mean|typical)\b", re.I)
_NEW_CUSTOMERS = re.compile(r"\b(new|first[- ]time)\s+(customers?|buyers?|clients?)\b", re.I)
_HOW_MANY_CUSTOMERS = re.compile(r"\bhow many\s+(?:\w+\s+){0,2}(customers?|buyers?|clients?)\b", re.I)
_HOW_MANY_PRODUCTS = re.compile(r"\bhow many\s+(?:different\s+|distinct\s+|unique\s+)?(products?|items?)\b", re.I)
_PRICE = re.compile(r"\b(prices?|per unit|per piece)\b", re.I)
_HOW_MANY_SOLD = re.compile(r"\bhow many\b[^?.]*\b(?:sold|sell|bought|buy|purchased)\b", re.I)
_LOW = re.compile(r"\b(worst|lowest|least|slowest|weakest|bottom|poorest|quietest)\b", re.I)
_FALL = re.compile(
    r"\b(decreas\w*|declin\w*|drop\w*|fall\w*|fell|went down|go(?:ing|es)? down|los(?:e|ing|t)|shrink\w*|stop(?:ped|ping)?|reduc\w*|"
    r"buying less|bought less|less often|worr\w+|at risk|slow(?:ed|ing) down)\b", re.I
)  # fmt: skip
_RISE = re.compile(r"\b(grow\w*|grew|increas\w*|ris(?:e|es|ing)|rose|improv\w*|gain\w*)\b", re.I)
_RANK = re.compile(r"\b(which|what|who|top|best|worst|highest|lowest|most|least|biggest|largest|busiest|slowest|list|rank\w*)\b", re.I)
_LIMIT = re.compile(r"\b(?:top|bottom|best|worst|first)\s+(\d{1,2})\b", re.I)
_WEEKDAY_GROUP = re.compile(
    r"\bdays? of (?:the )?week\b|\bweekdays?\b|\bweekends?\b|\bby day of\b|\b(?:mon|tues|wednes|thurs|fri|satur|sun)days?\b|"
    r"\b(?:which|what) (?:week)?day (?:is|do|does|sells?|has|have|are)\b", re.I
)  # fmt: skip
_DAY_GROUP = re.compile(r"\b(?:which|what|best|worst|highest|lowest|busiest|slowest) (?:single )?(?:sales )?day\b|\bday[- ]by[- ]day\b|"
                        r"\b(?:daily|per day|each day|every day|by day)\b", re.I)  # fmt: skip
_WEEK_GROUP = re.compile(r"\b(?:weekly|per week|each week|every week|by week|week[- ]by[- ]week|(?:which|best|worst) week)\b", re.I)
_MONTH_GROUP = re.compile(r"\b(?:monthly|per month|each month|every month|by month|month[- ]by[- ]month|(?:which|best|worst) month)\b", re.I)
_ITEM_GROUPS = (
    ("customer", re.compile(r"\b(customers?|buyers?|clients?)\b", re.I)),
    ("product", re.compile(r"\b(products?|items?|sellers?|skus?)\b", re.I)),
    ("category", re.compile(r"\bcategor\w+\b", re.I)),
    ("location", re.compile(r"\b(locations?|stores?|branch\w*|regions?|cit(?:y|ies)|outlets?)\b", re.I)),
)
_BEST_CUSTOMERS = re.compile(
    r"\b(?:who|which|top|best|biggest|largest|main|most valuable)\b[^?.]*\b(?:customers?|buyers?|clients?)\b", re.I
)
_SEGMENT_WORDS = re.compile(r"\b(segments?|rfm|churn\w*|loyal\w*|prefer\w*|groups?)\b", re.I)
_SALES_WORDS = re.compile(r"\b(sales?|sell\w*|sold|revenue|turnover|income|earn\w*|business|made|make|bought|buy\w*|purchas\w*|spen[dt])\b", re.I)
_OTHER_TOPICS = re.compile(r"\b(quality|duplicates?|invalid|set aside|segments?|clusters?|unusual|anomal\w*|outliers?)\b", re.I)
# Words of a question that are never part of a product's name on their own.
_COMMON = frozenset(
    "sales sale sell sells selling sold revenue turnover business product products item items customer customers buyer buyers day days "
    "week weeks month months year years today yesterday last past previous this current that which what when where does have with from "
    "been were many much more most less least best worst highest lowest total average growth grow growing decline declining drop "
    "increase decrease compare compared between show tell give list about doing happened happening reason reasons explain because "
    "unit units quantity price prices bill bills transaction transactions order orders forecast trend trends category categories "
    "good better going your their them they make made earn earned bought together should could would there these those over under "
    "than into only same other some every each daily weekly monthly weekday number value amount money performance performing people "
    "area stock shop store high low large small medium".split()
)  # fmt: skip


def _number_in(text: str) -> int:
    return int(text) if text.isdigit() else _NUMBERS.get(re.sub(r"\s+", " ", text.casefold()), 1)


def _month_number(token: str) -> int:
    return next(index for index, name in enumerate(MONTH_NAMES, start=1) if name.startswith(token.casefold()[:3]))


def _safe_date(year: int, month: int, day_number: int) -> date | None:
    try:
        return date(year, month, day_number)
    except ValueError:
        return None


def _dated(month: int, day_number: int, year: str | None, last: date) -> date | None:
    """A date written without a year is the most recent one the sheet can contain."""
    if year:
        return _safe_date(int(year), month, day_number)
    for candidate_year in (last.year, last.year - 1):
        found = _safe_date(candidate_year, month, day_number)
        if found and found <= last:
            return found
    return None


def read_periods(question: str, last: date) -> list[Period]:
    """The past periods a question names, in the order it names them. Relative ones end at the sheet's last day."""
    found: list[tuple[int, Period]] = []
    rest = question

    def blank(match: re.Match[str]) -> str:
        return " " * len(match.group(0))

    parts = [match for match in _PART_OF_MONTH.finditer(rest) if match[3] or any(other[3] for other in _PART_OF_MONTH.finditer(rest))]
    for match in parts:
        # "the second week of November … the first week": the month is said once.
        dated = match if match[3] else next(other for other in parts if other[3])
        first_day = _dated(_month_number(dated[3]), 1, dated[4], last)
        if first_day is None:
            continue
        month_end, word = _month_end(first_day), match[1].casefold()
        if match[2].casefold() == "half":
            middle = first_day.replace(day=15)
            period = Period(first_day, middle) if _ORDINALS.get(word, 2) == 1 else Period(middle + timedelta(days=1), month_end)
        else:
            number = _ORDINALS.get(word)
            start = first_day + timedelta(days=7 * (number - 1)) if number else month_end - timedelta(days=6)
            if start > month_end:
                continue
            period = Period(start, min(start + timedelta(days=6), month_end))
        found.append((match.start(), period))
    if parts:
        rest = "".join(" " if any(match.start() <= index < match.end() for match in parts) else letter for index, letter in enumerate(rest))

    dates: list[tuple[int, int, date]] = []
    for pattern, build in (
        (_DATE_ISO, lambda m: _safe_date(int(m[1]), int(m[2]), int(m[3]))),
        (_DATE_DM, lambda m: _dated(_month_number(m[2]), int(m[1]), m[3], last)),
        (_DATE_MD, lambda m: _dated(_month_number(m[1]), int(m[2]), m[3], last)),
    ):
        for match in pattern.finditer(rest):
            value = build(match)
            if value:
                dates.append((match.start(), match.end(), value))
        rest = pattern.sub(blank, rest)
    dates.sort()
    if len(dates) == 2 and _RANGE_WORD.search(question) and not _COMPARE_WORD.search(question):
        start, end = sorted((dates[0][2], dates[1][2]))
        found.append((dates[0][0], Period(start, end)))
    else:
        found += [(position, Period(value, value)) for position, _, value in dates]

    for match in _LAST_N.finditer(rest):
        number, unit = max(_number_in(match[1]), 1), match[2].casefold()
        if unit == "day":
            start = last - timedelta(days=min(number, 3660) - 1)
        elif unit == "week":
            start = last - timedelta(days=7 * min(number, 520) - 1)
        else:
            months = min(number, 120) * (12 if unit == "year" else 1)
            start = _months_back(last, months) + timedelta(days=1)
        found.append((match.start(), Period(start, last)))
    rest = _LAST_N.sub(blank, rest)

    for match in _N_AGO.finditer(rest):
        number, unit = _number_in(match[1]), match[2].casefold()
        value = last - timedelta(days=number) if unit == "day" else last - timedelta(weeks=number) if unit == "week" else _months_back(last, number)
        found.append((match.start(), Period(value, value)))
    rest = _N_AGO.sub(blank, rest)

    for match in _UNIT.finditer(rest):
        current, unit = match[1].casefold() in ("this", "current"), match[2].casefold()
        if unit == "week":
            monday = last - timedelta(days=last.weekday())
            period = Period(monday, last) if current else Period(monday - timedelta(days=7), monday - timedelta(days=1))
        elif unit == "month":
            first = last.replace(day=1)
            period = Period(first, last) if current else Period(_months_back(first, 1), first - timedelta(days=1))
        else:
            first = date(last.year, 1, 1)
            period = Period(first, last) if current else Period(date(last.year - 1, 1, 1), first - timedelta(days=1))
        found.append((match.start(), period))
    rest = _UNIT.sub(blank, rest)

    for match in _LAST_WEEKDAY.finditer(rest):
        wanted = next(n for n, name in enumerate(WEEKDAY_NAMES) if name.casefold() == f"{match[1].casefold()}day")
        value = last - timedelta(days=(last.weekday() - wanted) % 7)
        found.append((match.start(), Period(value, value)))
    rest = _LAST_WEEKDAY.sub(blank, rest)

    for match in _DAY_WORD.finditer(rest):
        value = last if match[1].casefold() == "today" else last - timedelta(days=1)
        found.append((match.start(), Period(value, value)))

    for match in _MONTH_ONLY.finditer(rest):
        token, year = match[1], match[2]
        # "may" and "march" are also ordinary words: a month when capitalised mid-sentence, dated, or after "in".
        before = rest[: match.start()].rstrip().casefold()
        if token.casefold() in ("may", "mar", "march", "sep", "dec", "jan") and not (
            year or before.endswith((" in", " during", " of", " for", " since", " and", " to", " than", " vs", " with", " between"))
            or (token[0].isupper() and match.start() > 0)
        ):
            continue
        month = _month_number(token)
        first_day = _dated(month, 1, year, last)
        if first_day:
            found.append((match.start(), Period(first_day, _month_end(first_day))))
    found.sort(key=lambda item: item[0])
    return [period for _, period in found]


class Reader:
    """Turns an ordinary question into queries, by its words. Returns none when it is not sure it should."""

    def __init__(self, engine: SalesQueries):
        self._engine = engine

    def _named_product(self, question: str) -> str | None:
        padded = f" {_key(question)} "
        names = [name for name in self._engine.product_names() if len(_key(name)) >= 3 and f" {_key(name)} " in padded]
        if names:
            return max(names, key=lambda name: len(_key(name)))
        # Otherwise one distinctive word of a product's name: "gloves", "syringe".
        words = {_stem(word) for name in self._engine.product_names() for word in re.findall(r"[a-z]{4,}", name.casefold())}
        tokens = [token for token in re.findall(r"[a-z]{4,}", question.casefold())
                  if token not in _COMMON and _stem(token) not in _COMMON and _stem(token) in words]  # fmt: skip
        return " ".join(dict.fromkeys(tokens)) if tokens and len(tokens) <= 4 else None

    def _named_customer(self, question: str) -> str | None:
        padded = f" {_key(question)} "
        found = []
        for name in self._engine.customer_ids():
            key = _key(name)
            if not key:
                continue
            # A bare code must be introduced as a customer, or "1042" in a question could be anything.
            said = f" customer {key} " if len(key) < 4 or key.isdigit() else f" {key} "
            if said in padded:
                found.append(name)
        return max(found, key=len) if found else None

    def _metric(self, question: str) -> str:
        engine = self._engine
        if _NEW_CUSTOMERS.search(question) and engine.has("customer_id"):
            return "new_customers"
        if _HOW_MANY_CUSTOMERS.search(question) and engine.has("customer_id"):
            return "customers"
        if _HOW_MANY_PRODUCTS.search(question) and engine.has("product"):
            return "products"
        if _BILLS.search(question):
            return "average_transaction" if _AVERAGE.search(question) else "transactions"
        if _PRICE.search(question) and engine.has("quantity"):
            return "average_price"
        if (_UNITS.search(question) or _HOW_MANY_SOLD.search(question)) and engine.has("quantity"):
            return "quantity"
        return "revenue"

    def queries(self, question: str) -> list[Query]:
        engine = self._engine
        if not engine.ready or engine.last is None:
            return []
        if _FUTURE.search(question) or _TOGETHER.search(question):
            return []  # the forecast and the basket analysis answer these
        periods = [] if _OTHER_TOPICS.search(question) and not _WHY.search(question) else read_periods(question, engine.last)
        product, customer = self._named_product(question), self._named_customer(question)
        metric = self._metric(question)
        group, order = self._grouping(question, bool(periods), bool(product or customer))
        limit = _LIMIT.search(question)
        form: dict[str, Any] = {"metric": metric, "product": product, "customer": customer}
        if periods:
            form.update({"start": periods[0].start, "end": periods[0].end})
            if len(periods) == 2:
                # "October against September", "compare September and October": the later one is the subject.
                later, earlier = sorted(periods, key=lambda period: period.start, reverse=True)
                form.update({"start": later.start, "end": later.end, "compare_start": earlier.start, "compare_end": earlier.end})
        if _WHY.search(question) and not _OTHER_TOPICS.search(question) and (
            periods or product or customer or _SALES_WORDS.search(question) or _FALL.search(question) or _RISE.search(question)
        ) and not (_BEST_CUSTOMERS.search(question) and not customer):  # fmt: skip
            return [Query(**{**form, "operation": "explain", "metric": "revenue"})]
        if group:
            if group in ("product", "category", "location") and product:
                form["product"] = None
            return [Query(**{**form, "operation": "breakdown", "group_by": group, "order": order,
                             "limit": max(1, min(int(limit[1]), MAX_ITEMS)) if limit else 5})]  # fmt: skip
        if periods or customer:
            return [Query(**form)]
        if product:
            # A product on its own: all its sales, and how the recent ones compare.
            window = engine._default_window()
            recent = Query(**{**form, "start": window.start, "end": window.end})
            return [Query(**form), recent]
        if metric != "revenue" and engine.ready:
            return [Query(**form)]
        return []

    def _grouping(self, question: str, dated: bool, named: bool) -> tuple[str | None, str]:
        order = "lowest" if _LOW.search(question) else "highest"
        # "Sunday 15 November" and "last Friday" are dates; "Sunday" on its own is a kind of day.
        if _WEEKDAY_GROUP.search(question) and not (dated and _ONE_WEEKDAY.search(question)):
            return "weekday", order
        for group, pattern in (("day", _DAY_GROUP), ("week", _WEEK_GROUP), ("month", _MONTH_GROUP)):
            if pattern.search(question):
                ranked = re.search(r"\b(which|what|best|worst|highest|lowest|busiest|slowest)\b", question, re.I)
                return group, order if ranked else "date"
        if _BEST_CUSTOMERS.search(question) and not _SEGMENT_WORDS.search(question) and not named and self._engine.has("customer_id"):
            if not _HOW_MANY_CUSTOMERS.search(question) and not _NEW_CUSTOMERS.search(question):
                return "customer", self._moving(question, order)
        # "Which products…" on its own is answered by the stored analyses; with a period it needs a calculation.
        if dated and _RANK.search(question) and not re.search(r"\bhow many\b", question, re.I):
            for group, pattern in _ITEM_GROUPS:
                if pattern.search(question) and self._engine.has(DIMENSION_FIELD[group]):
                    return group, self._moving(question, order)
        return None, order

    @staticmethod
    def _moving(question: str, order: str) -> str:
        if _FALL.search(question):
            return "decline"
        return "growth" if _RISE.search(question) else order


def asks_for_best_customers(question: str) -> bool:
    """Whether the question is the plain "who are my best customers?", with no period of its own."""
    dated = _LAST_N.search(question) or _UNIT.search(question) or _DAY_WORD.search(question) or _MONTH_ONLY.search(question)
    return bool(_BEST_CUSTOMERS.search(question)) and not dated


def counts_back_from(engine: SalesQueries, question: str, today: date) -> str | None:
    """A note for a question about "yesterday" or "the last week" when the sheet's latest day is not today."""
    relative = any(pattern.search(question) for pattern in (_LAST_N, _N_AGO, _UNIT, _DAY_WORD))
    if not relative or engine.last is None or engine.last >= today:
        return None
    return f"Dates are counted back from {day(engine.last)}, the latest day in your sheet."


def interpret(engine: SalesQueries, question: str) -> list[Query]:
    """The queries a question calls for, read from its words alone. Never raises for an odd question."""
    try:
        return Reader(engine).queries(question)
    except (ValidationError, ValueError, OverflowError) as exc:
        logger.info("Could not read the question's calculation: %s", exc)
        return []
