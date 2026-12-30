"""Ask Bizlytics: answer a question from the dataset's computed evidence.

The question is answered from facts: the evidence stored with the AI insights, and,
when the question is about something else (another period, one product, a customer, a
weekday, a comparison, where a change came from), facts calculated for it from the
caller's own sales records (``ai_query_service``). Never from general knowledge. Each
question stands alone: no conversation history is sent to a model or kept on the server.

The app reads the question first and calculates what it recognises. With a language
model configured, the model then writes the answer and names the few facts it used, or
asks once for further calculations, which the app makes. The answer is shown only if it
is a real sentence, rests on a handful of facts (a model that cites everything has
verified nothing), and every number, date and name in it is found in those facts
(``ai_grounding``). Otherwise — no model, a model error, or an answer that fails a check
— the calculated facts, or else the analyses matched by keyword, are quoted as they
stand. Either way the reply carries its evidence, and says which of the two produced it.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from app.core.database import utcnow
from app.services import ai_grounding, ai_prompts, ai_query_service
from app.services.ai_provider import AIProvider, AIProviderError, parse_json_object
from app.services.ai_query_service import BEHIND_NOTE, SalesQueries

logger = logging.getLogger("bizlytics.ai.chat")

MAX_QUESTION_CHARS = 500
MAX_ANSWER_CHARS = 1200
# An answer rests on a few facts. The same limit applies to a model's citations: its answer is checked
# against the facts it cites, so citing all of them would make every figure in the dataset "its evidence".
MAX_FACTS_IN_ANSWER = 6
# Calculated facts were made for this very question, so a ranking or an explanation may use more of them.
MAX_CALCULATED_IN_ANSWER = 16
# One question to the app may take this many requests to a model: calculate, reconsider, correct.
MAX_MODEL_REQUESTS = 3
# Fewer words than this is a fragment ("Cinnamon Roll"), not an answer that can be checked.
MIN_ANSWER_WORDS = 4

NO_CAUSE = "The analytics show what changed, not why it changed."
NO_MATCH = (
    "I can only answer from this dataset's computed analytics, and I could not match your question to them. "
    "Try asking about sales, the forecast, unusual days, products, products bought together, customers or data quality."
)

# What a question is about, by keyword.
_ABOUT: dict[str, re.Pattern[str]] = {
    "basket": re.compile(r"\b(together|bundle\w*|baskets?|pairs?|pairing\w*|combos?|cross-?sell\w*)\b", re.I),
    "forecast": re.compile(
        r"\b(forecast\w*|predict\w*|projection\w*|next (week|month|days?|quarter|year)|future|expect\w*|upcoming)\b", re.I
    ),
    "customers": re.compile(r"\b(customers?|shoppers?|buyers?|clients?|segments?|loyal\w*|rfm|churn\w*)\b", re.I),
    "investigate": re.compile(
        r"\b(investigat\w*|look into|attention|unusual\w*|anomal\w*|spikes?|outliers?|wrong|problems?|concern\w*|worr\w*)\b",
        re.I,
    ),
    "decline": re.compile(
        r"\b(decreas\w*|declin\w*|drop\w*|fall\w*|fell|down|lower|worse|worst|slow\w*|los(e|ing|t)|weak\w*|shrink\w*)\b", re.I
    ),
    "growth": re.compile(r"\b(grow\w*|increas\w*|ris(e|es|ing)|rose|up|higher|improv\w*|gain\w*|strong\w*)\b", re.I),
    "products": re.compile(r"\b(products?|items?|sellers?|sell\w*|sold|skus?|popular|best|top)\b", re.I),
    "category": re.compile(r"\b(categor\w+)\b", re.I),
    "location": re.compile(r"\b(locations?|stores?|branch\w*|regions?|cit(y|ies)|outlets?)\b", re.I),
    "quality": re.compile(r"\b(quality|clean\w*|duplicates?|invalid|rows?|set aside|errors?)\b", re.I),
    "sales": re.compile(
        r"\b(sales|revenue|turnover|income|earn\w*|total|trend\w*|perform\w*|business|doing|overview|summar\w+)\b", re.I
    ),
}
_WHY = re.compile(r"\b(why|reasons?|cause[sd]?|because|explain|how come)\b", re.I)
# An answer that already says the cause is not known ("…does not show why").
_SAYS_NO_CAUSE = re.compile(
    r"\b(not|cannot|can't|doesn't|don't|unknown|unclear)\b[^.!?]*\b(why|caus\w+|reasons?|explain\w*)\b|"
    r"\b(why|caus\w+|reasons?)\b[^.!?]*\b(not|cannot|unknown|unclear)\b",
    re.I,
)
# A sentence that says something is missing or cannot be worked out.
_SAYS_MISSING = re.compile(r"\b(cannot|can't|not|no|unable|unavailable|missing|insufficient|lacks?|without)\b", re.I)
_EXPLAIN_PART = re.compile(r"^query\.\d+\.(transactions|units|product\.\d+|customer\.\d+)$")
_IDS_IN_TEXT = re.compile(r"\s*[(\[](?:[a-z]+\.[a-z0-9_.]+(?:\s*(?:,|and|;)\s*)?)+[)\]]")
_ANSWER_WORD = re.compile(r"[A-Za-z]{2,}")


def _evidence_out(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"id": fact["id"], "statement": fact["statement"], "source": fact["source"]} for fact in facts]


def _relevant(about: set[str]) -> list[str]:
    """Fact-id prefixes that answer a question about ``about``, the most specific combination first."""
    if "basket" in about:
        return ["basket."]
    if "forecast" in about:
        return ["forecast."]
    if "customers" in about:
        return ["customer.", "segment.", "customers."]
    # Before products: "which category sells best?" is about categories, though "sells" and "best" are product words.
    for topic in ("category", "location"):
        if topic in about:
            return [f"{topic}."]
    if "products" in about and "decline" in about:
        return ["product.decline", "product.falling.", "products."]
    if "products" in about and "growth" in about:
        return ["product.gain", "product.rising.", "products."]
    if "investigate" in about:
        return ["anomaly.", "anomalies.", "product.decline", "product.falling.", "quality."]
    if "decline" in about:
        return ["sales.growth", "sales.trend", "product.decline", "anomaly.drop"]
    if "growth" in about:
        return ["sales.growth", "sales.trend", "product.gain"]
    if "products" in about:
        return ["product.top.", "product.concentration", "products."]
    if "quality" in about:
        return ["quality."]
    return ["sales."] if "sales" in about else []


def _matches(fact: dict[str, Any], prefix: str) -> bool:
    if prefix == "anomaly.drop":  # only the unusual periods that were drops
        return fact["id"].startswith("anomaly.") and fact["values"].get("direction") == "drop"
    return fact["id"].startswith(prefix)


def lookup_answer(evidence: dict[str, Any], question: str) -> tuple[str, list[dict[str, Any]]]:
    """Answer by matching the question's keywords to analyses and quoting their facts. No language model."""
    facts: list[dict[str, Any]] = evidence["facts"]
    about = {topic for topic, pattern in _ABOUT.items() if pattern.search(question)}
    chosen: list[dict[str, Any]] = []
    for prefix in _relevant(about):
        chosen += [fact for fact in facts if _matches(fact, prefix) and fact not in chosen]
    if not chosen:
        return NO_MATCH, []
    # Facts that exist come before statements that an analysis is unavailable.
    chosen.sort(key=lambda fact: not fact["available"])
    chosen = chosen[:MAX_FACTS_IN_ANSWER]
    parts = [fact["statement"] for fact in chosen]
    answerable = any(fact["available"] for fact in chosen)

    # A question can assume something the numbers contradict ("why did sales decrease?" when they rose).
    growth = next((fact for fact in chosen if fact["id"] == "sales.growth" and fact["available"]), None)
    if growth is not None and "products" not in about:
        change = growth["values"]["change"]
        if "decline" in about and change > 0:
            parts.insert(0, "The latest comparison shows an increase in sales, not a decrease.")
        elif "growth" in about and "decline" not in about and change < 0:
            parts.insert(0, "The latest comparison shows a decrease in sales, not an increase.")
    if _WHY.search(question) and answerable:
        parts.insert(0, NO_CAUSE)
    return " ".join(parts), chosen


def _calculated(fact: dict[str, Any]) -> bool:
    return fact["id"].startswith("query.")


def _explains(facts: list[dict[str, Any]]) -> bool:
    """Whether these facts include the parts of a change (``ai_query_service``, "explain")."""
    return any(_EXPLAIN_PART.match(fact["id"]) for fact in facts)


def _calculated_answer(facts: list[dict[str, Any]], question: str) -> tuple[str, list[dict[str, Any]]]:
    """The calculated facts as they stand, one to a line."""
    shown = facts[:MAX_CALCULATED_IN_ANSWER]
    parts = [f"• {fact['statement']}" if fact["id"].count(".") > 1 else fact["statement"] for fact in shown]
    # A question can assume something the numbers contradict ("why did sales decrease?" when they rose).
    change = next((fact["values"]["change"] for fact in shown if fact["id"].count(".") == 1 and "change" in fact["values"]), None)
    if _WHY.search(question) and change is not None:
        falling, rising = _ABOUT["decline"].search(question), _ABOUT["growth"].search(question)
        if falling and change > 0:
            parts.insert(0, "The latest comparison shows an increase in sales, not a decrease.")
        elif rising and not falling and change < 0:
            parts.insert(0, "The latest comparison shows a decrease in sales, not an increase.")
    if _explains(shown):
        parts.append(BEHIND_NOTE)
    elif _WHY.search(question) and any(fact["available"] for fact in shown):
        parts.append(NO_CAUSE)
    return "\n".join(parts), shown


def _without_echoes(text: str, question: str) -> str:
    """``text`` without figures and dates it only repeats from the question in order to say it cannot answer.

    "Sales for the last 4 days cannot be determined" states nothing about sales, so the question's own 4 is not a
    claim. A figure in a sentence that does not say something is missing is still checked like any other.
    """
    dates, _, undated = ai_grounding.extract_dates(question)
    asked = {number.value for number in ai_grounding.extract_numbers(undated) if not number.percent}
    named = {mention.text.strip().casefold() for mention in dates} | set(re.findall(r"[a-z]+", question.casefold()))
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if _SAYS_MISSING.search(sentence):
            for mention in ai_grounding.extract_dates(sentence)[0]:
                if mention.text.strip().casefold() in named:
                    sentence = sentence.replace(mention.text.strip(), "then", 1)
            for number in ai_grounding.extract_numbers(ai_grounding.extract_dates(sentence)[2]):
                if number.value in asked and not number.percent:
                    figure = re.escape(number.text.strip())
                    sentence = re.sub(rf"(?<![\w.,]){figure}(?![\w%]|[.,]\d)", "those", sentence, count=1)
        kept.append(sentence)
    return " ".join(kept)


def _ask_model(provider: AIProvider, prompt: str) -> dict[str, Any]:
    return parse_json_object(
        provider.complete(ai_prompts.ASK_SYSTEM, prompt, schema=ai_prompts.ASK_SCHEMA, max_output_tokens=700)
    )


@dataclass
class _Checked:
    """A model's reply and what the checks found wrong with it."""

    text: str
    cited_ids: list[str]
    insufficient: bool
    problems: list[str]


def _check(reply: dict[str, Any], shown: list[dict[str, Any]], question: str) -> _Checked:
    """Hold a reply to the facts it cites. Raises ``AIProviderError`` when it is not an answer at all."""
    by_id = {fact["id"]: fact for fact in shown}
    text, ids = reply.get("answer"), reply.get("evidence_ids")
    insufficient = reply.get("insufficient") is True
    if not isinstance(text, str) or not text.strip() or not isinstance(ids, list):
        raise AIProviderError("bad_response", "the reply had no answer or no evidence_ids")
    # A fact's id is for citing, not for reading.
    text = _IDS_IN_TEXT.sub("", text).strip()
    cited_ids = list(dict.fromkeys(item for item in ids if isinstance(item, str)))
    problems = [f"cites unknown evidence: {item}" for item in cited_ids if item not in by_id]
    cited = [by_id[item] for item in cited_ids if item in by_id]
    if not cited and not insufficient:
        problems.append("cites no evidence")
    stored = sum(not _calculated(fact) for fact in cited)
    if stored > MAX_FACTS_IN_ANSWER:
        problems.append(f"cites {stored} facts; an answer may rest on at most {MAX_FACTS_IN_ANSWER}")
    # A list of names ("Bread, Butter, and Muffin") is not an answer that says what the evidence shows.
    if len(_ANSWER_WORD.findall(text)) < MIN_ANSWER_WORDS or not text.rstrip("\"')”’").endswith((".", "!", "?")):
        problems.append("is a fragment, not a sentence")
    if not problems:
        scope = ai_grounding.build_scope(cited, shown, extra_vocabulary=[question])
        checked = _without_echoes(text, question) if insufficient else text
        problems = ai_grounding.violations(checked, scope, max_chars=MAX_ANSWER_CHARS)
    return _Checked(text, cited_ids, insufficient, problems)


def _model_answer(
    evidence: dict[str, Any],
    question: str,
    provider: AIProvider,
    engine: SalesQueries | None,
    calculated: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], bool] | None:
    """(answer, cited facts, insufficient) if the model's answer passes every check; otherwise None.

    The model may ask once for calculations, is asked once to look at them again if it says it cannot answer, and may
    correct an answer that failed a check once; never more than ``MAX_MODEL_REQUESTS`` requests in all. What it has
    calculated is added to ``calculated``, so that it can be quoted even when the model's wording is not used.
    """

    def hidden(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [engine.for_model(fact) for fact in facts] if engine else facts

    facts: list[dict[str, Any]] = [*calculated, *evidence["facts"]]
    # A question the app already calculated needs those facts and the related analyses, not everything there is: hosted
    # models limit how much may be sent per minute.
    related = lookup_answer(evidence, question)[1]
    offered = [*calculated, *related] if calculated else facts
    done, check, rejected = False, False, []  # type: bool, bool, list[str]
    honest: _Checked | None = None  # "this cannot be answered", already checked
    for request in range(1, MAX_MODEL_REQUESTS + 1):
        asked = engine.text_for_model(question) if engine else question
        prompt = ai_prompts.ask_prompt(evidence, asked, facts=hidden(offered), done=done, check=check, rejected=rejected)
        try:
            reply = _ask_model(provider, prompt)
            wanted = ai_query_service.parse_queries(reply.get("queries")) if engine and not done else []
            if engine and wanted and request < MAX_MODEL_REQUESTS:
                named = reply.get("evidence_ids")
                meant = {item for item in named if isinstance(item, str)} if isinstance(named, list) else set()
                calculated += engine.run_all(wanted)
                facts = [*calculated, *evidence["facts"]]
                # From here on: the results and whatever the model already meant to use, not everything again.
                offered = [fact for fact in facts if _calculated(fact) or fact["id"] in meant]
                done, check, rejected = True, False, []
                continue
            checked = _check(reply, hidden(facts), asked)
        except AIProviderError:
            if honest is None:
                raise
            break
        if checked.insufficient and not checked.problems and honest is None and engine and not done:
            honest, check = checked, True
            continue
        if not checked.problems:
            honest = checked
            break
        logger.info("Refused the model's answer: %s", "; ".join(checked.problems))
        if rejected:
            break
        rejected = checked.problems
        cited = set(checked.cited_ids)
        offered = [fact for fact in facts if _calculated(fact) or fact["id"] in cited] if cited else offered
    if honest is None:
        return None
    text = engine.for_owner(honest.text) if engine else honest.text
    originals = {fact["id"]: fact for fact in facts}
    cited_facts = [originals[item] for item in honest.cited_ids]
    # Asked why, a model tends to describe what happened as if it were the explanation. Say what it is.
    if _WHY.search(question) and not honest.insufficient and not _SAYS_NO_CAUSE.search(text):
        text = f"{text} {BEHIND_NOTE}" if _explains(cited_facts) else f"{NO_CAUSE} {text}"
    return text, cited_facts, honest.insufficient


def answer(
    evidence: dict[str, Any], question: str, provider: AIProvider | None, engine: SalesQueries | None = None
) -> dict[str, Any]:
    """Answer ``question`` from ``evidence`` and, given an ``engine``, from calculations made for it.

    Always returns an answer with the facts it rests on.
    """
    notes: list[str] = []
    calculated: list[dict[str, Any]] = []
    if engine is not None:
        calculated = engine.run_all(ai_query_service.interpret(engine, question))
        if note := ai_query_service.counts_back_from(engine, question, utcnow().date()):
            notes.append(note)
    if provider is not None:
        try:
            verified = _model_answer(evidence, question, provider, engine, calculated)
        except AIProviderError as exc:
            logger.warning("Language model %s/%s failed: %s", provider.name, provider.model, exc)
            verified = None
            notes.append(f"{exc.user_message} This answer quotes the computed analytics directly instead.")
        else:
            if verified is None:
                notes.append(
                    "The language model's answer stated something the evidence does not support, so it was discarded. "
                    "This answer quotes the computed analytics directly instead."
                )
        if verified is not None:
            text, cited, insufficient = verified
            return {
                "answer": text,
                "evidence": _evidence_out(cited),
                "answered_by": "model",
                "insufficient": insufficient,
                "notes": notes,
            }
    if calculated:
        text, chosen = _calculated_answer(calculated, question)
        if ai_query_service.asks_for_best_customers(question) and not _WHY.search(question):
            # The ranking, then what the customer analysis says about them.
            extra, more = lookup_answer(evidence, question)
            if more:
                text, chosen = f"{text}\n{extra}", [*chosen, *more]
    else:
        text, chosen = lookup_answer(evidence, question)
    return {
        "answer": text,
        "evidence": _evidence_out(chosen),
        "answered_by": "rules",
        "insufficient": not any(fact["available"] for fact in chosen),
        "notes": notes,
    }
