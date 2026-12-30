"""AI insights: "what should the business consider doing?"

    evidence  ->  insights drafted by rule  ->  wording by a language model (optional)
              ->  every model sentence checked against its facts  ->  stored

Which insights exist, their type, title, evidence, source and caveat are decided by
rules from the computed evidence — never by a language model. That is what makes
them safe: an insight about customer segments cannot appear for a sheet without
customer IDs, because no rule can fire without the fact it rests on.

A language model, when one is configured, is given each drafted insight with its
facts — one insight per request — and asked for a better-worded summary. Each summary is then checked
(``ai_grounding``); one that states a number, date or name its facts do not contain,
promises an outcome or claims a cause is thrown away and the rule-written summary is
used instead. Every insight records which of the two wrote it.

With ``AI_PROVIDER=none`` the rule-written summaries are the insights. They are less
fluent and equally grounded.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.orm.exc import StaleDataError

from app.core.config import Settings
from app.core.database import utcnow
from app.models import AIInsightSet, DataImport, DataSource, MLStatus
from app.services import ai_evidence_service, ai_grounding, ai_prompts, ml_service
from app.services.ai_evidence_service import count, day, percent
from app.services import explainability_service as xai
from app.services.ai_provider import AIProvider, AIProviderError, parse_json_object
from app.services.dataset_service import ANALYSED, ResolvedDataset, load_dataset

logger = logging.getLogger("bizlytics.ai.insights")

SALES_GROWTH, SALES_DECLINE, ANOMALY, FORECAST = "SALES_GROWTH", "SALES_DECLINE", "ANOMALY", "FORECAST"
PRODUCT_PERFORMANCE, PRODUCT_ASSOCIATION = "PRODUCT_PERFORMANCE", "PRODUCT_ASSOCIATION"
CUSTOMER_SEGMENT, RECOMMENDATION = "CUSTOMER_SEGMENT", "RECOMMENDATION"
OBSERVATION, PREDICTION, ADVICE = "observation", "prediction", "recommendation"

MAX_ANOMALY_INSIGHTS = 3
MAX_SUMMARY_CHARS = 700
# Insights worded per language-model request (see ``_narrate_each``).
INSIGHTS_PER_REQUEST = 1
# Failures of one reply, as opposed to the provider itself: the next request may well succeed.
REPLY_FAILURES = frozenset({"bad_response", "truncated"})
# A recommendation about the rows set aside is made when they are at least this share of the sheet.
SET_ASIDE_SHARE = 0.02
HEALTHY_SCORE = 90

NEEDS_MAPPING_MESSAGE = "Map a date and a sales amount column first; this dataset has no sales records yet."
FAILURE_MESSAGE = "The insights could not be prepared. Please try again."
INTERRUPTED_MESSAGE = "Preparing the insights was interrupted before it finished. Run it again."
NO_MODEL_NOTE = (
    "No language model is configured on this server, so these insights were written by Bizlytics' "
    "built-in rule-based summariser from the same evidence."
)

# Explainable AI: how each kind of insight comes about, shown under "Why am I seeing this?".
RULES_BY_TYPE = {
    SALES_GROWTH: "Bizlytics compares revenue in the latest period with the period of the same length just before it. "
                  "This insight appears whenever both periods have sales.",
    SALES_DECLINE: "Bizlytics compares revenue in the latest period with the period of the same length just before it. "
                   "This insight appears whenever both periods have sales.",
    FORECAST: "The forecasting model with the lowest error on past data it had not seen was used to project the next "
              "periods. This insight appears whenever a forecast could be made.",
    ANOMALY: "A period is reported when its sales are far from what the same weekday or the surrounding periods "
             "usually show — more than 3.5 robust standard deviations, or flagged by Isolation Forest and that far.",
    PRODUCT_PERFORMANCE: "Products are ranked by revenue, and their trends tested with the Mann-Kendall test; only "
                         "statistically significant changes are reported as rising or falling.",
    PRODUCT_ASSOCIATION: "Pairs of products are reported only when they are bought together more often than chance "
                         "would explain (Fisher's exact test, false discovery rate controlled at 5%).",
    CUSTOMER_SEGMENT: "Customers are grouped by recency, frequency and spend with K-Means; groups are reported only "
                      "when they are clearly separated (silhouette above 0.25).",
    RECOMMENDATION: "Recommendations are written only from findings above, and suggest something to test or check, "
                    "never a guaranteed outcome.",
}  # fmt: skip

# What each missing analysis means for the owner (the reason follows from the evidence).
CANNOT_ASSESS = {
    "forecast": (FORECAST, "Future sales cannot be forecast"),
    "anomalies": (ANOMALY, "Unusual sales periods cannot be identified"),
    "products": (PRODUCT_PERFORMANCE, "Product performance cannot be assessed"),
    "basket": (PRODUCT_ASSOCIATION, "Products bought together cannot be identified"),
    "customers": (CUSTOMER_SEGMENT, "Customer-level behaviour cannot be assessed"),
    "sales": (SALES_GROWTH, "Sales growth cannot be measured"),
}

_TENTATIVE = re.compile(r"\b(consider|could|might|may|test|try|explore|review|investigate|look into|check|worth)\b", re.I)
_ESTIMATE = re.compile(r"\b(forecast\w*|expect\w*|estimate\w*|predict\w*|project\w*|likely|may|might|could)\b", re.I)


@dataclass
class Draft:
    """An insight as the rules wrote it: complete and showable without any language model."""

    id: str
    type: str
    kind: str
    title: str
    summary: str
    fact_ids: list[str]
    qualification: str | None = None


# --- Drafting insights from the evidence -----------------------------------------------------


class _Facts:
    def __init__(self, evidence: dict[str, Any]):
        self.all: list[dict[str, Any]] = evidence["facts"]
        self._by_id = {fact["id"]: fact for fact in self.all}

    def get(self, fact_id: str) -> dict[str, Any] | None:
        """The fact, if its analysis is available for this dataset."""
        fact = self._by_id.get(fact_id)
        return fact if fact and fact["available"] else None

    def numbered(self, prefix: str) -> list[dict[str, Any]]:
        found = []
        for number in range(1, 20):
            fact = self.get(f"{prefix}.{number}")
            if fact is None:
                break
            found.append(fact)
        return found

    def say(self, *fact_ids: str) -> str:
        return " ".join(self._by_id[fact_id]["statement"] for fact_id in fact_ids)

    def cited(self, fact_ids: list[str]) -> list[dict[str, Any]]:
        return [self._by_id[fact_id] for fact_id in fact_ids]


def _names(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _sales_drafts(facts: _Facts) -> list[Draft]:
    growth = facts.get("sales.growth")
    if growth is None:
        return []
    change, window = growth["values"]["change"], growth["values"]["window_days"]
    ids = ["sales.growth", *(["sales.trend"] if facts.get("sales.trend") else [])]
    if change > 0:
        kind, title = SALES_GROWTH, f"Sales increased by {percent(change)} over the last {window} days"
    elif change < 0:
        kind, title = SALES_DECLINE, f"Sales decreased by {percent(change)} over the last {window} days"
    else:
        kind, title = SALES_GROWTH, f"Sales were unchanged over the last {window} days"
    return [
        Draft(
            "sales.change", kind, OBSERVATION, title, facts.say(*ids), ids,
            f"This compares two consecutive {window}-day periods. It does not adjust for seasons, holidays or one-off events.",
        )  # fmt: skip
    ]


def _forecast_drafts(facts: _Facts, currency: str | None) -> list[Draft]:
    total = facts.get("forecast.total")
    if total is None:
        return []
    values = total["values"]
    ids = [fact_id for fact_id in ("forecast.total", "forecast.range", "forecast.accuracy") if facts.get(fact_id)]
    periods = ai_evidence_service.periods(values["horizon"], values["frequency"])
    return [
        Draft(
            "forecast.total", FORECAST, PREDICTION,
            f"Forecast: {ai_evidence_service.money(values['total_forecast'], currency)} over the next {periods}",
            facts.say(*ids), ids,
            "A forecast is an estimate, not a guarantee: actual sales can fall outside the range shown.",
        )  # fmt: skip
    ]


def _anomaly_drafts(facts: _Facts) -> list[Draft]:
    summary = facts.get("anomaly.summary")
    if summary is None:
        return []
    caveat = (
        "Anomaly detection has no accuracy score, because the sheet has no labelled anomalies to check against. "
        "An unusual period is a prompt to look, not proof that something went wrong."
    )
    found = facts.numbered("anomaly")
    if not found:
        return [Draft("anomaly.none", ANOMALY, OBSERVATION, "No unusual sales periods were found",
                      summary["statement"], ["anomaly.summary"], caveat)]  # fmt: skip
    drafts = []
    for fact in found[:MAX_ANOMALY_INSIGHTS]:
        level = "high" if fact["values"]["direction"] == "spike" else "low"
        drafts.append(
            Draft(fact["id"], ANOMALY, OBSERVATION, f"Unusually {level} sales {_when(fact['values'])}",
                  fact["statement"], [fact["id"], "anomaly.summary"], caveat)  # fmt: skip
        )
    return drafts


def _when(anomaly: dict[str, Any]) -> str:
    """'on 7 March 2026' for a day; 'in the week starting 2 March 2026' for a longer period."""
    period, frequency = day(anomaly["period"]), anomaly.get("frequency", "day")
    return f"on {period}" if frequency == "day" else f"in the {frequency} starting {period}"


def _product_drafts(facts: _Facts) -> list[Draft]:
    drafts = []
    top = facts.get("product.top.1")
    if top is not None:
        share = top["values"]["share"]
        title = f"{top['values']['name']} is the top-selling product"
        if share is not None:
            title += f" with {percent(share)} of revenue"
        ids = ["product.top.1", *(["product.concentration"] if facts.get("product.concentration") else [])]
        drafts.append(Draft("product.top", PRODUCT_PERFORMANCE, OBSERVATION, title, facts.say(*ids), ids))
    for fact_id, verb in (("product.gain", "grew"), ("product.decline", "declined")):
        fact = facts.get(fact_id)
        if fact is not None:
            values = fact["values"]
            drafts.append(
                Draft(fact_id, PRODUCT_PERFORMANCE, OBSERVATION,
                      f"{values['name']} {verb} the most in the last {values['window_days']} days", fact["statement"],
                      [fact_id], "This compares two consecutive periods and does not adjust for seasons or one-off events.")  # fmt: skip
            )
    for way in ("rising", "falling"):
        trending = facts.numbered(f"product.{way}")
        if trending:
            names = [fact["values"]["name"] for fact in trending]
            title = (
                f"{names[0]} shows a {way} sales trend" if len(names) == 1
                else f"{count(len(names), 'product')} show a {way} sales trend: {_names(names)}"
            )  # fmt: skip
            ids = [fact["id"] for fact in trending]
            drafts.append(
                Draft(f"product.{way}", PRODUCT_PERFORMANCE, OBSERVATION, title, facts.say(*ids), ids,
                      "A trend is reported only when a statistical test finds it unlikely to be chance.")  # fmt: skip
            )
    return drafts


def _basket_drafts(facts: _Facts) -> list[Draft]:
    rules = facts.numbered("basket.rule")
    if not rules:
        none = facts.get("basket.none")
        if none is None:
            return []
        ids = ["basket.none", *(["basket.summary"] if facts.get("basket.summary") else [])]
        return [Draft("basket.none", PRODUCT_ASSOCIATION, OBSERVATION, "No reliable product pairings were found",
                      facts.say(*ids), ids)]  # fmt: skip
    return [
        Draft(fact["id"], PRODUCT_ASSOCIATION, OBSERVATION,
              f"{_names(fact['entities'])} are often bought together", fact["statement"], [fact["id"]],
              "Bought together does not mean that buying one leads to buying the other.")
        for fact in rules
    ]  # fmt: skip


def _customer_drafts(facts: _Facts) -> list[Draft]:
    overview = facts.get("customer.overview")
    if overview is None:
        return []
    drafts = [
        Draft("customer.overview", CUSTOMER_SEGMENT, OBSERVATION,
              f"{percent(overview['values']['repeat_share'])} of customers bought more than once",
              overview["statement"], ["customer.overview"])  # fmt: skip
    ]
    quality = facts.get("segment.quality")
    caveat = None
    if quality is not None and quality["values"].get("quality") == "weak":
        caveat = "These groups overlap, so treat them as a rough guide rather than firm categories."
    for fact in facts.numbered("segment"):
        values = fact["values"]
        ids = [fact["id"], *(["segment.quality"] if quality else [])]
        drafts.append(
            Draft(fact["id"], CUSTOMER_SEGMENT, OBSERVATION,
                  f"{values['label']}: {count(values['customers'], 'customer')} ({percent(values['customer_share'])} of customers)",
                  fact["statement"], ids, caveat)  # fmt: skip
        )
    if facts.get("segment.none") is not None:
        drafts.append(
            Draft("segment.none", CUSTOMER_SEGMENT, OBSERVATION, "Customers do not form distinct groups",
                  facts.say("segment.none"), ["segment.none"])  # fmt: skip
        )
    return drafts


def _recommendation_drafts(facts: _Facts) -> list[Draft]:
    """Things to consider, each resting on a fact that exists for this dataset. None promises an outcome."""
    drafts = []
    growth = facts.get("sales.growth")
    if growth is not None and growth["values"]["change"] < 0:
        values = growth["values"]
        ids = ["sales.growth", *(["product.decline"] if facts.get("product.decline") else [])]
        drafts.append(
            Draft(
                "recommend.sales_decline", RECOMMENDATION, ADVICE, "Consider investigating the recent drop in sales",
                f"Revenue was {percent(values['change'])} lower than in the previous {values['window_days']} days. "
                "Consider checking which products and which days account for the difference before deciding what to change.",
                ids, "The data shows that sales fell, not why.",
            )  # fmt: skip
        )
    rule = facts.get("basket.rule.1")
    if rule is not None:
        pair = _names(rule["entities"])
        drafts.append(
            Draft(
                "recommend.bundle", RECOMMENDATION, ADVICE, f"Consider testing a bundle of {pair}",
                f"{pair} are frequently purchased together. Consider testing a bundle promotion, or presenting them "
                "side by side, and comparing sales before and after.",
                ["basket.rule.1"],
                "This is something to test, not a predicted result: the data shows the products are bought together, "
                "not that a bundle would raise revenue.",
            )  # fmt: skip
        )
    decline = facts.get("product.decline")
    if decline is not None:
        values = decline["values"]
        drafts.append(
            Draft(
                "recommend.product_decline", RECOMMENDATION, ADVICE, f"Consider reviewing {values['name']}",
                f"Revenue from {values['name']} was {percent(values['growth'])} lower than in the previous "
                f"{values['window_days']} days. Consider reviewing its price and how it is presented, and whether "
                "another product has taken its place.",
                ["product.decline"], "The data shows the decline, not its reason.",
            )  # fmt: skip
        )
    severe = next((fact for fact in facts.numbered("anomaly") if fact["values"]["severity"] == "high"), None)
    if severe is not None:
        values = severe["values"]
        side = "above" if values["direction"] == "spike" else "below"
        drafts.append(
            Draft(
                "recommend.anomaly", RECOMMENDATION, ADVICE, f"Consider looking into the sales {_when(values)}",
                f"Sales {_when(values)} were far {side} what was expected. Consider checking what was different then, "
                "such as a promotion, an event, a closure or a data-entry mistake.",
                [severe["id"]], "The data shows that the period was unusual, not why.",
            )  # fmt: skip
        )
    for fact in facts.numbered("segment"):
        levels = fact["values"].get("levels") or {}
        if levels.get("recency") == "low" and "high" in (levels.get("monetary"), levels.get("frequency")):
            label = fact["values"]["label"]
            drafts.append(
                Draft(
                    "recommend.win_back", RECOMMENDATION, ADVICE, f"Consider a win-back offer for {label}",
                    f"{label} have not bought for longer than most customers. Consider testing a targeted offer "
                    "with a small part of this group first, and comparing who returns.",
                    [fact["id"]], "This is something to test, not a predicted result.",
                )  # fmt: skip
            )
            break
    quality = facts.get("quality.summary")
    if quality is not None:
        values = quality["values"]
        share = values["rows_rejected"] / values["rows_received"] if values["rows_received"] else 0.0
        if values["rows_rejected"] and (share >= SET_ASIDE_SHARE or values["health_score"] < HEALTHY_SCORE):
            drafts.append(
                Draft(
                    "recommend.data_quality", RECOMMENDATION, ADVICE, "Consider fixing the rows that were set aside",
                    f"{count(values['rows_rejected'], 'sheet row')} could not be used as sales records. Consider correcting "
                    "them in the sheet so that they count in your analytics; the Data Source page lists each one with the reason.",
                    ["quality.summary"],
                )  # fmt: skip
            )
    return drafts


def build_drafts(evidence: dict[str, Any]) -> list[Draft]:
    """Every insight this dataset's evidence supports, recommendations first."""
    facts = _Facts(evidence)
    currency = evidence["dataset"]["currency"]
    return [
        *_recommendation_drafts(facts),
        *_sales_drafts(facts),
        *_forecast_drafts(facts, currency),
        *_anomaly_drafts(facts),
        *_product_drafts(facts),
        *_basket_drafts(facts),
        *_customer_drafts(facts),
    ]


def build_unavailable(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    """What cannot be assessed for this dataset, and why — instead of an invented insight."""
    unavailable = []
    for fact in evidence["facts"]:
        if fact["available"] or fact["topic"] not in CANNOT_ASSESS:
            continue
        insight_type, title = CANNOT_ASSESS[fact["topic"]]
        unavailable.append({"type": insight_type, "title": title, "reason": fact["statement"], "evidence_id": fact["id"]})
    return unavailable


# --- Wording by a language model, under verification ----------------------------------------------


def kind_violations(kind: str, text: str) -> list[str]:
    """Rules 8 and 9: a prediction reads as an estimate, a recommendation as something to consider."""
    if kind == ADVICE and not _TENTATIVE.search(text):
        return ["a recommendation must be phrased as something to consider or test"]
    if kind == PREDICTION and not _ESTIMATE.search(text):
        return ["a prediction must be phrased as an estimate"]
    return []


def narrate(provider: AIProvider, evidence: dict[str, Any], drafts: list[Draft]) -> dict[str, str]:
    """Ask the model for a summary of each draft: {draft id: text}. Raises ``AIProviderError``."""
    reply = parse_json_object(
        provider.complete(
            ai_prompts.INSIGHTS_SYSTEM,
            ai_prompts.insights_prompt(evidence, drafts),
            schema=ai_prompts.INSIGHTS_SCHEMA,
            # A ceiling, not a target: three sentences are about 100 tokens, and a reply that hits the
            # ceiling is thrown away whole, so it is set well above what a summary needs.
            max_output_tokens=400 + 250 * len(drafts),
        )
    )
    items = reply.get("insights")
    if not isinstance(items, list):
        raise AIProviderError("bad_response", "the reply had no 'insights' list")
    wanted = {draft.id for draft in drafts}
    return {
        item["id"]: item["summary"].strip()
        for item in items
        if isinstance(item, dict) and item.get("id") in wanted and isinstance(item.get("summary"), str)
    }


def _narrate_each(provider: AIProvider, evidence: dict[str, Any], drafts: list[Draft]) -> tuple[dict[str, str], str | None]:
    """Ask for each insight's wording in its own request: ({draft id: text}, a note for the owner or None).

    One request per insight, because measured with a real 1-billion-parameter model, asking for all
    eight insights of a dataset at once returned one of them, while one at a time returned all eight —
    in the same total time, since each prompt is shorter. It also keeps each request to the facts of
    one insight, so one insight's figures cannot drift into another's summary.

    A reply that cannot be used costs only its own insight. A provider that stops answering
    (unreachable, rate-limited, rejected key…) is not asked again for the rest.
    """
    narration: dict[str, str] = {}
    unusable: list[AIProviderError] = []
    failure: AIProviderError | None = None
    for start in range(0, len(drafts), INSIGHTS_PER_REQUEST):
        group = drafts[start : start + INSIGHTS_PER_REQUEST]
        try:
            narration.update(narrate(provider, evidence, group))
        except AIProviderError as exc:
            logger.warning("Language model %s/%s failed: %s", provider.name, provider.model, exc)
            if exc.kind in REPLY_FAILURES:
                unusable.append(exc)
                continue
            failure = exc
            break
    if failure is not None or (unusable and not narration):
        reason = (failure or unusable[0]).user_message
        if narration:
            return narration, f"{reason} The insights it had not worded were written by the built-in summariser instead."
        return narration, f"{reason} These insights were written by the built-in summariser instead."
    if unusable:
        return narration, (
            f"The language model's reply for {count(len(unusable) * INSIGHTS_PER_REQUEST, 'insight')} could not be used, "
            "so the built-in summariser's wording is shown instead."
        )
    return narration, None


def generate(evidence: dict[str, Any], provider: AIProvider | None) -> dict[str, Any]:
    """The stored result: insights, what cannot be assessed, and notes on how they were written."""
    facts = _Facts(evidence)
    drafts = build_drafts(evidence)
    notes: list[str] = []
    narration: dict[str, str] = {}
    if provider is None:
        notes.append(NO_MODEL_NOTE)
    elif drafts:
        narration, note = _narrate_each(provider, evidence, drafts)
        if note:
            notes.append(note)

    insights = []
    discarded = 0
    for draft in drafts:
        cited = facts.cited(draft.fact_ids)
        summary, written_by = draft.summary, "rules"
        text = narration.get(draft.id)
        rejected: list[str] = []
        if text:
            scope = ai_grounding.build_scope(cited, facts.all, extra_text=[draft.title])
            problems = ai_grounding.violations(text, scope, max_chars=MAX_SUMMARY_CHARS) + kind_violations(draft.kind, text)
            if problems:
                discarded += 1
                rejected = problems
                logger.info("Discarded the model's wording for %s: %s", draft.id, "; ".join(problems))
            else:
                summary, written_by = text, "model"
        insights.append(
            {
                "id": draft.id,
                "type": draft.type,
                "kind": draft.kind,
                "title": draft.title,
                "summary": summary,
                "evidence": [{"id": fact["id"], "statement": fact["statement"]} for fact in cited],
                "source": " · ".join(dict.fromkeys(fact["source"] for fact in cited)),
                "qualification": draft.qualification,
                "written_by": written_by,
                "explanation": _explanation(draft, summary, cited, facts, written_by, rejected),
            }
        )
    if discarded:
        notes.append(
            f"The language model's wording of {count(discarded, 'insight')} stated something its evidence does not "
            "support, so the built-in summariser's wording is shown for "
            f"{'it' if discarded == 1 else 'them'}."
        )
    return {
        "insights": insights,
        "unavailable": build_unavailable(evidence),
        "notes": notes,
        "written_by": {
            "model": sum(1 for insight in insights if insight["written_by"] == "model"),
            "rules": sum(1 for insight in insights if insight["written_by"] == "rules"),
        },
    }


def _explanation(draft: Draft, summary: str, cited: list[dict[str, Any]], facts: _Facts, written_by: str,
                 rejected: list[str]) -> dict[str, Any]:  # fmt: skip
    """Explainable AI for one insight: the rule behind it, what supports each sentence, and who worded it."""
    try:
        trace = xai.insight_trace(summary, cited, facts.all)
    except Exception:  # noqa: BLE001 - an explanation failing must never lose the insight
        logger.exception("Insight trace failed for %s", draft.id)
        trace = []
    wording = {
        "rules": "Written by Bizlytics' rules directly from the evidence.",
        "model": "Reworded by the language model, then checked: every figure, name, date and claim matched the "
                 "evidence, so its wording is shown.",
    }[written_by]
    if rejected:
        wording = ("The language model's wording was rejected because it " + "; ".join(rejected[:3])
                   + ". The rules' wording is shown instead.")  # fmt: skip
    return {
        "rule": RULES_BY_TYPE.get(draft.type, "Derived from the computed analytics shown as evidence."),
        "kind": {OBSERVATION: "An observation about past sales.", PREDICTION: "An estimate about the future.",
                 ADVICE: "A suggestion to test or check — not a guaranteed outcome."}.get(draft.kind),  # fmt: skip
        "sources": list(dict.fromkeys(fact["source"] for fact in cited)),
        "trace": trace,
        "wording": wording,
        "model_wording_rejected": rejected,
    }


# --- Storage and background work --------------------------------------------------------------------


def find_set(db: Session, dataset: ResolvedDataset) -> AIInsightSet | None:
    """The stored insights for this exact processed import — never another tenant's or an older import's."""
    return db.scalar(
        select(AIInsightSet).where(
            AIInsightSet.business_id == dataset.data_source.business_id,
            AIInsightSet.data_source_id == dataset.data_source.id,
            AIInsightSet.data_import_id == dataset.data_import.id,
        )
    )


def _in_progress(row: AIInsightSet, timeout_seconds: int) -> bool:
    if row.status not in (MLStatus.PENDING, MLStatus.RUNNING):
        return False
    return utcnow() - (row.started_at or row.created_at) < timedelta(seconds=timeout_seconds)


def settle_interrupted(db: Session, row: AIInsightSet | None, timeout_seconds: int) -> AIInsightSet | None:
    """A job that never finished (a restart mid-run) is reported as failed, so the page stops waiting."""
    if row is not None and row.status in (MLStatus.PENDING, MLStatus.RUNNING) and not _in_progress(row, timeout_seconds):
        row.status = MLStatus.FAILED
        row.message = INTERRUPTED_MESSAGE
        row.completed_at = utcnow()
        db.commit()
    return row


def _queue(db: Session, dataset: ResolvedDataset, row: AIInsightSet | None) -> AIInsightSet | None:
    """Create or reset the row as PENDING. Returns None if another request created it first."""
    if row is None:
        row = AIInsightSet(
            business_id=dataset.data_source.business_id,
            data_source_id=dataset.data_source.id,
            data_import_id=dataset.data_import.id,
        )
        db.add(row)
    row.status = MLStatus.PENDING
    row.provider = row.model = row.message = None
    row.result = row.evidence = None
    row.created_at = utcnow()
    row.started_at = row.completed_at = row.duration_ms = None
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        return None
    return row


def request_insights(
    db: Session,
    dataset: ResolvedDataset,
    *,
    runner: ml_service.JobRunner,
    session_factory: sessionmaker[Session],
    settings: Settings,
    provider: AIProvider | None,
    force: bool = False,
) -> tuple[AIInsightSet, bool]:
    """The stored insights if there are any; otherwise start preparing them in the background.

    The second value is True when a run was started. A run in progress is never
    duplicated; ``force`` regenerates finished insights (the ML results they rest on
    are reused, not retrained).
    """
    row = find_set(db, dataset)
    if row is not None:
        if _in_progress(row, settings.ml_job_timeout_seconds):
            return row, False
        if row.status in (MLStatus.COMPLETED, MLStatus.UNAVAILABLE) and not force:
            return row, False
    queued = _queue(db, dataset, row)
    if queued is None:
        existing = find_set(db, dataset)
        if existing is None:
            raise RuntimeError("the insight set vanished while it was being created")
        return existing, False
    set_id = queued.id
    runner.submit(lambda: execute(session_factory, set_id, settings, provider))
    db.refresh(queued)
    return queued, True


def execute(session_factory: sessionmaker[Session], set_id: int, settings: Settings, provider: AIProvider | None) -> None:
    """Prepare one queued insight set in its own session and store the outcome. Never raises."""
    with session_factory() as db:
        row = db.get(AIInsightSet, set_id)
        if row is None or row.status != MLStatus.PENDING:
            return
        row.status = MLStatus.RUNNING
        row.started_at = utcnow()
        db.commit()
        source_id, import_id = row.data_source_id, row.data_import_id

        started = time.perf_counter()
        status, message = MLStatus.COMPLETED, None
        evidence: dict[str, Any] | None = None
        result: dict[str, Any] | None = None
        try:
            data_source, data_import = db.get(DataSource, source_id), db.get(DataImport, import_id)
            dataset = load_dataset(db, data_source, data_import) if data_source and data_import else None
            if dataset is None or not dataset.completed:
                status, message = MLStatus.UNAVAILABLE, NEEDS_MAPPING_MESSAGE
            else:
                # The ML results the insights rest on: stored ones are reused, missing ones computed now.
                results = ml_service.ensure_default_results(
                    db, dataset, session_factory, timeout_seconds=settings.ml_job_timeout_seconds
                )
                evidence = ai_evidence_service.build_evidence(db, dataset, results)
                result = generate(evidence, provider)
        except Exception:  # noqa: BLE001 - a failure here must never take the worker down
            logger.exception("Preparing AI insights failed for set %s", set_id)
            db.rollback()
            status, message = MLStatus.FAILED, FAILURE_MESSAGE

        # The data source may have been re-processed while we worked; its insights are gone then.
        row = db.get(AIInsightSet, set_id)
        if row is None:
            return
        row.status = status
        row.message = message
        if result is not None:
            row.evidence = ml_service.jsonable(evidence)
            row.result = ml_service.jsonable(result)
            row.provider = provider.name if provider else None
            row.model = provider.model[:160] if provider else None
        row.completed_at = utcnow()
        row.duration_ms = int((time.perf_counter() - started) * 1000)
        try:
            db.commit()
        except StaleDataError:
            db.rollback()  # deleted between the read above and this write


def refresh(
    session_factory: sessionmaker[Session], data_source_id: int, settings: Settings, provider: AIProvider | None
) -> None:
    """After a sync rewrote the sales records: bring the stored analytics up to date. Never raises.

    Stored results whose inputs did not change were kept by the sync, so this only
    computes what is missing — the ML results first, then the insights that cite them.
    """
    try:
        with session_factory() as db:
            data_source = db.get(DataSource, data_source_id)
            if data_source is None:
                return
            data_import = db.scalar(
                select(DataImport)
                .where(DataImport.data_source_id == data_source.id, DataImport.processing_status.in_(ANALYSED))
                .order_by(DataImport.id.desc())
                .limit(1)
            )
            dataset = load_dataset(db, data_source, data_import) if data_import else None
            if dataset is None or not dataset.completed:
                return
            row = find_set(db, dataset)
            if row is not None and (row.status == MLStatus.COMPLETED or _in_progress(row, settings.ml_job_timeout_seconds)):
                return
            queued = _queue(db, dataset, row)
            if queued is None:
                return
            set_id = queued.id
        execute(session_factory, set_id, settings, provider)
    except Exception:  # noqa: BLE001
        logger.exception("Refreshing analytics for data source %s failed", data_source_id)
