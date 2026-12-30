"""Checks that text written by a language model says only what its evidence says.

A system prompt asks a model not to invent anything; this module does not take its
word for it. Every piece of model-written text is checked against the *facts it
cites* (its "scope") before anyone sees it, and text that fails is discarded in
favour of the rule-based wording of the same facts.

=====================  =========================================================
Numbers                Every number in the text must be a number from the cited
                       facts, exactly or correctly rounded ("14%" for 14.2%,
                       "12.3k" for 12,345.50). Number words count ("four weeks").
Dates                  Every date, month and weekday must belong to a date in the
                       cited facts.
Names                  A capitalised word must occur in the cited facts or be
                       ordinary vocabulary (the first word of a sentence may also
                       be a common opener such as "The" or "Consider"), and a
                       product, category, location, customer or segment that exists
                       in the dataset but not in the cited facts may not be
                       mentioned.
Whose number           In a sentence that names a product (or category, location,
                       segment), every figure must come from a fact about one of
                       the names in that sentence — not from another item's fact,
                       nor from a fact about the dataset as a whole.
Superlatives           Calling something the top, best, biggest, worst… needs a
                       fact that establishes exactly that about the name nearest
                       to the word ("#1 product", "grew the most").
Overstatement          No amount presented as a change ("fell by 260.00") unless a
                       fact gives it as one; nothing called "significant" unless a
                       cited test found significance; no "trend" unless cited
                       wording reports one other than to deny it; no sweeping
                       words ("throughout the year", "consistently", "seasonal")
                       that the cited wording does not itself use; a share that
                       holds only under a condition (a basket rule's "79% of the
                       time" when Bread is bought) stated with that condition.
Certainty              No guarantees and no statement of what "will" happen.
Causality              No claim that one thing caused another, unless negated
                       ("this does not show that…").
Missing data           Nothing about an analysis the dataset cannot support unless
                       the sentence says it is unavailable — whether or not the
                       text cites that; no customer-level claims without customer
                       evidence.
Form                   Plain text only: no links, addresses or markup.
=====================  =========================================================

The number, date and "known name outside its evidence" checks are exact. The others
are deliberately conservative heuristics: they can reject a harmless sentence (the
rule-based text is used instead, so nothing is lost), and they cannot recognise
every possible false statement. Known gaps: a made-up name written without a
capital letter ("the bagels sold well"); a comparison stated without figures or
superlatives ("Butter outsells Bread" when both are cited); two cited items whose
figures are swapped within one sentence; and, beyond the cases guarded above, a
cited figure given the wrong meaning, or an evaluation the evidence does not make
("a strong association"). So this is a second line of defence
behind the prompt and behind the fact that a model is only ever shown computed
evidence — not a replacement for either, and not a proof that a text is true.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

Fact = Mapping[str, Any]

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")  # fmt: skip
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTH_NUMBER = {name: index for index, name in enumerate(MONTHS, start=1)}
_MONTH_NUMBER.update({name[:3]: index for name, index in list(_MONTH_NUMBER.items())})
_MONTH_NUMBER["sept"] = 9
# Capitalised only: "may" and "march" are ordinary words in lower case.
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
_ORDINAL = r"(?:st|nd|rd|th)?"
# A number ends where no further digit, letter or decimal follows — a full stop that ends the sentence is fine.
_END = r"(?![\w]|[.,]\d)"
_ISO_DATE = re.compile(rf"(?<![\w.])(\d{{4}})-(\d{{2}})-(\d{{2}}){_END}")
_DAY_MONTH = re.compile(rf"(?<![\w.])(\d{{1,2}}){_ORDINAL}\s+(?:of\s+)?({_MONTH})(?![a-z])(?:,?\s+(\d{{4}}){_END})?")
_MONTH_DAY = re.compile(rf"\b({_MONTH})\s+(\d{{1,2}}){_ORDINAL}{_END}(?:,?\s+(\d{{4}}){_END})?")
_MONTH_YEAR = re.compile(rf"\b({_MONTH})\s+(\d{{4}}){_END}")
_BARE_MONTH = re.compile(rf"\b({_MONTH})(?![a-z])")
_WEEKDAY = re.compile(r"\b(Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)days?\b")

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_PERCENT = re.compile(r"\s?(?:%|percent\b|per cent\b)")
_SCALE_SUFFIX = re.compile(r"(k|m|bn|b)(?![A-Za-z])", re.IGNORECASE)
_SCALE_WORD = re.compile(r"\s(thousand|million|billion|lakhs?|crores?)\b", re.IGNORECASE)
_SCALES = {"k": 1e3, "m": 1e6, "b": 1e9, "bn": 1e9, "thousand": 1e3, "million": 1e6, "billion": 1e9,
           "lakh": 1e5, "lakhs": 1e5, "crore": 1e7, "crores": 1e7}  # fmt: skip
# Words that state a quantity. "one" is left out: it is far more often a pronoun than a count.
_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000, "million": 1e6, "billion": 1e9, "dozen": 12,
    "half": 0.5, "halved": 0.5, "twice": 2, "double": 2, "doubled": 2, "triple": 3, "tripled": 3,
}  # fmt: skip
_NUMBER_WORD = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)

_WORD = re.compile(r"[A-Za-z][A-Za-z'’]*(?:-[A-Za-z][A-Za-z'’]*)*")
_SENTENCE_END = ".!?:\n"
# A sentence ends at ., ! or ? followed by a space, or at a line break — not at the point in "833.75".
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_BREAK = re.compile(r"[;:,()]|\s[-–—]\s|\b(?:and|but|while|whereas)\b", re.IGNORECASE)
# Application vocabulary a model may capitalise without it being a claim about the business.
APP_VOCABULARY = frozenset(
    "i ai bizlytics google sheets sheet id ids ml rfm ok dashboard analytics analysis product products anomaly "
    "anomalies detection market basket forecast forecasting customer customers segmentation segment segments data "
    "source insights insight sales revenue recommendation recommendations note k means transactions transaction".split()
)

# Ordinary words a sentence may begin with. The first word of a sentence is capitalised whatever it
# is, so it cannot be judged by its capital: it must be one of these, application vocabulary, or a
# word of the evidence. Anything else there ("Croissants are your best seller.") is treated as a
# name the evidence does not contain. An unlisted but harmless opener only costs the model that
# sentence — the rule-written text is shown instead.
SENTENCE_OPENERS = frozenset(
    """
    a about above according across actual actually additionally after again against all almost along already also
    although altogether among an and another any anyone anything apart are around as aside at average based be because
    been before behind being below beside besides between beyond both bought briefly but buying by can cannot checking
    clearly combined compared comparing consider considering consistent could currently daily data despite did do does
    doing done due during each earlier either else enough especially even every everything except few finally first
    five following for four from further furthermore given had half has have having he hence her here high higher
    highest his how however if in including indeed instead into is it its itself just keep keeping last lastly later
    least less let like likely likewise look looking low lower lowest mainly many may maybe meanwhile might more
    moreover most mostly much my near nearly neither nevertheless next no nobody none nor not notably note nothing now
    of off often on once one only or other others otherwise our out over overall part particularly per perhaps please
    possibly previously rather recent recently regarding relative review reviewing roughly same second see seen several
    she should similarly since six so some someone something sometimes soon still such taken ten test testing than
    that the their them then there therefore these they third this those though three through throughout thus to
    today together too total toward towards try trying two typical typically under unless unlike until up upon us
    usually very was we weekly were what whatever when whenever where whereas whether which while who whose why with
    within without would yes yet you your
    """.split()
)

_NEGATION = re.compile(
    r"\b(not|no|never|cannot|can't|couldn't|doesn't|don't|didn't|isn't|aren't|wasn't|weren't|won't|without|"
    r"unavailable|unknown|unclear|missing|neither|nor|unable|insufficient)\b|n’t\b",
    re.IGNORECASE,
)
# Any "will" is a statement about the future as fact; "will not" (a limitation) is the one exception.
_CERTAINTY = re.compile(
    r"\bguarantee[sd]?\b|\b(definitely|certainly|undoubtedly|surely|inevitably)\b|\bwithout (a )?doubt\b|"
    r"\b(is|are) (certain|sure|bound|going) to\b|\bproven to\b|\brisk-free\b|\bno risk\b|"
    r"\bwill\b(?!\s+not\b)|\b\w+'ll\b",
    re.IGNORECASE,
)
_CAUSAL = re.compile(
    r"\bcaus(e|es|ed|ing)\b|\bbecause of\b|\bdue (?:\w+ )?to\b|\bthanks to\b|\bas a result of\b|\bled to\b|\bleads? to\b|"
    r"\bresult(s|ed|ing)? in\b|\bdriven (?:\w+ )?by\b|\bdrove\b|\battribut(ed|able) to\b|\bexplained by\b|\bowing to\b|"
    r"\bresponsible for\b|\bis why\b|\bthe reason (for|why)\b",
    re.IGNORECASE,
)
# A sentence that says something is missing or cannot be done (wider than a plain negation).
_ABSENCE = re.compile(
    _NEGATION.pattern + r"|\b(needs?|needed|requires?|required|lacks?|lacking|absent|would need|to enable)\b", re.IGNORECASE
)
# Words that rank something first or last. "top 3" counts things; it ranks none of them.
_SUPERLATIVE = re.compile(
    r"\b(?:top(?!\s+(?:\d|two|three|four|five|six|ten)\b)|best|leading|leader|highest|largest|biggest|greatest|"
    r"strongest|most(?!\s+recent\b)|worst|lowest|smallest|weakest|least|bottom|fastest|slowest|number one|no\.? ?1)\b|#1(?!\d)",
    re.IGNORECASE,
)
_LAST_PLACE = frozenset({"worst", "lowest", "smallest", "weakest", "least", "bottom", "slowest"})
# What a superlative ranks, when its clause says so: "fell the most", "the biggest gain".
_FALLING = re.compile(r"\b(fell|fall(?:s|en|ing)?|declin\w*|drop\w*|decreas\w*|los[est]\w*|shrank|shrink\w*)\b", re.I)
_GROWING = re.compile(r"\b(grew|grow\w*|gain\w*|increas\w*|rose|ris(?:e|es|ing)|improv\w*)\b", re.I)
# "fell by 260.00": an amount of change. The evidence states changes as percentages and states amounts as
# levels ("260.00 in the last 30 days against 325.00"), so an amount after "by" is a level misread as a change
# unless a cited fact itself says "by" that amount.
_CHANGE_BY = re.compile(
    r"\bby\s+(?:about |around |roughly |nearly |almost |some |over |under )?(?:(?-i:[A-Z]{2,3})\s?|Rs\.?\s?|[₹$€£]\s?)?"
    r"(\d[\d,]*(?:\.\d+)?)(?!\s*(?:%|percent\b|per cent\b|times\b|x\b|-fold\b|[\d,.]))",
    re.IGNORECASE,
)
_SIGNIFICANT = re.compile(r"\bsignifican(?:t|tly|ce)\b", re.IGNORECASE)
# A test result that found significance ("shows a statistically significant upward trend"), not "no … significant".
_SIGNIFICANCE_FOUND = re.compile(r"(?<!\bno )\bstatistically significant\b", re.IGNORECASE)
_TREND = re.compile(r"\btrend(?:s|ed|ing)?\b", re.IGNORECASE)
# Wording that keeps a conditional share conditional ("when a transaction includes Bread, … 79% of the time").
_CONDITION = re.compile(
    r"\b(when|whenever|if|given|among|of the time|of (?:the )?(?:transactions|baskets|purchases|orders|sales) "
    r"(?:that|which|with|containing|including))\b",
    re.IGNORECASE,
)
# Claims about long periods or lasting patterns ("consistent throughout the year" from 60 days of data). Allowed
# only in words the cited wording itself uses, or in a clause that denies them ("does not adjust for seasons").
_SWEEPING = re.compile(
    r"\b(years?|yearly|annual(?:ly)?|seasons?|seasonal(?:ly|ity)?|quarters?|quarterly|holidays?|always|"
    r"consistent(?:ly)?|all-time|historically)\b",
    re.IGNORECASE,
)
_NO_TREND = re.compile(r"\bno\b[^.]*\btrend", re.IGNORECASE)
# The kinds of extreme a fact can establish about the thing it names (``fact["extreme"]``).
EXTREME_TOP, EXTREME_GAIN, EXTREME_DECLINE = "top", "gain", "decline"
_MARKUP = re.compile(r"https?://|www\.|[\w.+-]+@[\w-]+\.\w+|<\s*/?\s*[A-Za-z!]|\]\(|```")
# Statements about individual customers or kinds of customer (as opposed to "customers buy A with B").
_CUSTOMER_LEVEL = re.compile(
    r"\b(loyal|repeat|returning|regular|new|best|top|high-value|lapsed|frequent|vip|valuable)\s+"
    r"(customers?|shoppers?|buyers?|clients?)\b|\bcustomer (segments?|base|loyalty|retention|lifetime|churn)\b|"
    r"\bper customer\b|\b(customers?|shoppers?|buyers?|clients?) (prefer|love|like|favou?r)s?\b",
    re.IGNORECASE,
)
# Words that show a text is talking about an analysis (used when that analysis is unavailable).
TOPIC_WORDS: dict[str, re.Pattern[str]] = {
    "customers": re.compile(r"\b(customers?|shoppers?|buyers?|clients?|segments?|loyal\w*)\b", re.IGNORECASE),
    "forecast": re.compile(r"\b(forecasts?|forecasted|predict\w*|projection\w*|projected|expected to)\b", re.IGNORECASE),
    "anomalies": re.compile(r"\b(anomal\w+|unusual\w*|outliers?|spikes?)\b", re.IGNORECASE),
    "products": re.compile(r"\b(products?|items?|best-?sellers?|top sellers?)\b", re.IGNORECASE),
    "basket": re.compile(r"\b(bought together|purchased together|bundles?|baskets?|pairs?|cross-sell\w*)\b", re.IGNORECASE),
}  # fmt: skip


def _normalise(text: str) -> str:
    return (
        text.replace(" ", " ").replace(" ", " ").replace("‑", "-").replace("−", "-")
        .replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    )  # fmt: skip


# --- Dates ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DateMention:
    """A date as written in a text; any part may be missing ("August", "17 August", "August 2026")."""

    day: int | None
    month: int
    year: int | None
    text: str

    def matches(self, candidate: date) -> bool:
        return (
            candidate.month == self.month
            and (self.day is None or candidate.day == self.day)
            and (self.year is None or candidate.year == self.year)
        )


def _month(text: str) -> int:
    return _MONTH_NUMBER[text.rstrip(".").lower()]


def extract_dates(text: str) -> tuple[list[DateMention], list[str], str]:
    """(dates, weekday names, the text with both blanked out)."""
    found: list[DateMention] = []

    def take(pattern: re.Pattern[str], build: Any, source: str) -> str:
        def replace(match: re.Match[str]) -> str:
            found.append(build(match))
            return " " * len(match.group(0))

        return pattern.sub(replace, source)

    rest = take(_ISO_DATE, lambda m: DateMention(int(m[3]), int(m[2]), int(m[1]), m[0]), text)
    rest = take(_DAY_MONTH, lambda m: DateMention(int(m[1]), _month(m[2]), int(m[3]) if m[3] else None, m[0]), rest)
    rest = take(_MONTH_DAY, lambda m: DateMention(int(m[2]), _month(m[1]), int(m[3]) if m[3] else None, m[0]), rest)
    rest = take(_MONTH_YEAR, lambda m: DateMention(None, _month(m[1]), int(m[2]), m[0]), rest)
    # A bare "May" is far more often the verb than the month; "March" and the rest are checked.
    rest = take(_BARE_MONTH, lambda m: DateMention(None, _month(m[1]), None, m[0]), rest.replace("May ", "\x00ay "))
    rest = rest.replace("\x00ay ", "May ")
    weekdays = [match.group(0) for match in _WEEKDAY.finditer(rest)]
    return found, weekdays, _WEEKDAY.sub(lambda m: " " * len(m.group(0)), rest)


# --- Numbers ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class NumberMention:
    value: float
    # Half a unit of the last written digit: how far a correctly rounded figure can be from the truth.
    tolerance: float
    percent: bool
    text: str


def extract_numbers(text: str) -> list[NumberMention]:
    """Every figure in ``text`` (dates must already have been removed), including number words."""
    mentions: list[NumberMention] = []
    # A list marker ("1." / "2)") at the start of a line is layout, not a claim.
    text = re.sub(r"(?m)^\s*\d{1,2}[.)]\s+", " ", text)
    without_digits = list(text)
    for match in _NUMBER.finditer(text):
        raw = match.group(0).rstrip(",")
        digits = raw.replace(",", "")
        decimals = len(digits.partition(".")[2])
        value, scale, end = float(digits), 1.0, match.start() + len(raw)
        suffix = _SCALE_SUFFIX.match(text, end) or _SCALE_WORD.match(text, end)
        if suffix:
            scale = _SCALES[suffix.group(1).lower()]
            end = suffix.end()
        percent = _PERCENT.match(text, end)
        if percent:
            end = percent.end()
        mentions.append(
            NumberMention(value * scale, 0.5 * 10**-decimals * scale, percent is not None, text[match.start() : end])
        )
        # "5 million" is one figure: its scale word must not be read again as a number word below.
        without_digits[match.start() : end] = " " * (end - match.start())
    for match in _NUMBER_WORD.finditer("".join(without_digits)):
        word = match.group(1).lower()
        mentions.append(NumberMention(float(_NUMBER_WORDS[word]), 0.0, word in ("half", "halved"), match.group(0)))
    return mentions


# --- Scope --------------------------------------------------------------------------------------


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _words(text: str) -> set[str]:
    words: set[str] = set()
    for token in _WORD.findall(_normalise(text)):
        lowered = token.casefold()
        words.add(lowered)
        words.add(lowered.removesuffix("'s"))
        words.update(part.removesuffix("'s") for part in lowered.split("-"))
    return words


@dataclass(frozen=True)
class Scope:
    """What a text is allowed to say: everything in the facts it cites."""

    numbers: frozenset[float]
    dates: frozenset[date]
    weekdays: frozenset[str]
    vocabulary: frozenset[str]
    # Names (products, categories, segments…) in the cited facts, longest first.
    names: tuple[str, ...]
    # Names in the dataset that are *not* in the cited facts: mentioning one is a misattribution.
    foreign_entities: frozenset[str]
    available_topics: frozenset[str]
    unavailable_topics: frozenset[str]
    # For each cited fact that names something: (its names, the figures it states, the superlatives it uses).
    bound: tuple[tuple[frozenset[str], frozenset[float], frozenset[tuple[str, str | None]]], ...] = ()
    # Figures in trusted wording written for this very text (an insight's rule-written title, about its own subject).
    title_numbers: frozenset[float] = frozenset()
    # Figures that hold only under a condition (a basket rule's confidence), and every other cited figure.
    conditional_numbers: frozenset[float] = frozenset()
    plain_numbers: frozenset[float] = frozenset()
    # (name, kind of extreme) pairs a cited fact establishes: the #1 product, the biggest gain, the biggest decline.
    extremes: frozenset[tuple[str, str]] = frozenset()
    # Analyses this dataset cannot support at all, whether or not the text cites that.
    dataset_unavailable_topics: frozenset[str] = frozenset()
    # Amounts the cited wording itself states as a change ("by 65.00").
    stated_changes: frozenset[float] = frozenset()
    # Whether a cited statistical test found something significant, and whether cited wording speaks of a trend
    # other than to deny one.
    significance_found: bool = False
    trend_supported: bool = False
    # Superlative words the trusted wording itself uses (any cited statement or the title).
    superlatives_said: frozenset[str] = frozenset()


def _blank_names(text: str, names: Iterable[str]) -> str:
    """Replace each name with spaces, so a digit inside a name ("7 Up", "Notebook A5") is not read as a figure.

    This also means a name can never vouch for a number: a product called "Sales
    rose 500%" does not put 500 among the figures a text may state.
    """
    for name in names:
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", lambda match: " " * len(match.group(0)), text, flags=re.IGNORECASE)
    return text


def build_scope(
    cited: Sequence[Fact],
    all_facts: Sequence[Fact],
    *,
    extra_text: Sequence[str] = (),
    extra_vocabulary: Sequence[str] = (),
) -> Scope:
    """The scope of a text that cites ``cited``, within a dataset described by ``all_facts``.

    ``extra_text`` is other trusted wording whose figures and words the text may use
    (an insight's rule-written title). ``extra_vocabulary`` lends only its words — the
    owner's question may name a product, but a number in a question proves nothing.
    """
    names = sorted({str(name).casefold() for fact in cited for name in fact.get("entities") or ()}, key=len, reverse=True)
    numbers: set[float] = set()
    dates: set[date] = set()
    vocabulary: set[str] = set()
    bound: list[tuple[frozenset[str], frozenset[float], frozenset[tuple[str, str | None]]]] = []
    extremes: set[tuple[str, str]] = set()

    def stated(text: str) -> set[float]:
        """The figures ``text`` states; its dates and words are collected on the way."""
        figures: set[float] = set()
        mentions, _, rest = extract_dates(_blank_names(_normalise(text), names))
        for mention in mentions:
            if mention.day is not None and mention.year is not None:
                dates.add(date(mention.year, mention.month, mention.day))
        for number in extract_numbers(rest):
            figures.add(abs(number.value))
            if number.percent:
                figures.add(abs(number.value) / 100)
        vocabulary.update(_words(text))
        return figures

    for fact in cited:
        statement = str(fact.get("statement", ""))
        figures = stated(statement)
        numbers |= figures
        named = frozenset(str(name).casefold() for name in fact.get("entities") or ())
        if named:
            said = frozenset((word, kind) for _, _, word, kind in _superlatives(_normalise(statement)))
            bound.append((named, frozenset(figures), said))
            if fact.get("extreme"):
                extremes.update((name, str(fact["extreme"])) for name in named)
    title_numbers: set[float] = set()
    for text in extra_text:
        title_numbers |= stated(text)
    numbers |= title_numbers
    conditional = {form for fact in cited for share in fact.get("conditional") or () for form in (float(share), share / 100)}
    plain = {number for number in numbers if not any(abs(number - form) < 1e-9 for form in conditional)}
    for fact in cited:
        for text in (*_strings(fact.get("values")), *_strings(fact.get("entities")), str(fact.get("source", ""))):
            vocabulary |= _words(text)
            for match in _ISO_DATE.finditer(text):
                dates.add(date(int(match[1]), int(match[2]), int(match[3])))
    for text in extra_vocabulary:
        vocabulary |= _words(text)

    everywhere = {str(name).casefold() for fact in all_facts for name in fact.get("entities") or ()}
    # A name that is also an ordinary word of the cited statements ("bread") cannot be told apart from it.
    foreign = {name for name in everywhere - set(names) if len(name) >= 3 and not _words(name) <= vocabulary}
    available = {str(fact.get("topic")) for fact in cited if fact.get("available", True)}
    unavailable = {str(fact.get("topic")) for fact in cited if not fact.get("available", True)} - available
    possible = {str(fact.get("topic")) for fact in all_facts if fact.get("available", True)}
    impossible = {str(fact.get("topic")) for fact in all_facts if not fact.get("available", True)} - possible
    trusted = [_normalise(str(fact.get("statement", ""))) for fact in cited] + [_normalise(text) for text in extra_text]
    stated_changes = {float(match.group(1).replace(",", "")) for text in trusted for match in _CHANGE_BY.finditer(text)}
    return Scope(
        numbers=frozenset(numbers),
        dates=frozenset(dates),
        weekdays=frozenset(WEEKDAYS[day.weekday()] for day in dates),
        vocabulary=frozenset(vocabulary),
        names=tuple(names),
        foreign_entities=frozenset(foreign),
        available_topics=frozenset(available),
        unavailable_topics=frozenset(unavailable),
        bound=tuple(bound),
        extremes=frozenset(extremes),
        title_numbers=frozenset(title_numbers),
        conditional_numbers=frozenset(conditional),
        plain_numbers=frozenset(plain),
        dataset_unavailable_topics=frozenset(impossible),
        stated_changes=frozenset(stated_changes),
        significance_found=any(_SIGNIFICANCE_FOUND.search(text) for text in trusted),
        trend_supported=any(
            _TREND.search(sentence) and not _NO_TREND.search(sentence) for text in trusted for sentence in _sentences(text)
        ),
        superlatives_said=frozenset(word for text in trusted for _, _, word, _ in _superlatives(text)),
    )


# --- The checks ---------------------------------------------------------------------------------


def _number_is_grounded(mention: NumberMention, numbers: Iterable[float], dates: Iterable[date]) -> bool:
    value = abs(mention.value)
    forms = [value, value / 100] if mention.percent else [value]
    for form in forms:
        tolerance = (mention.tolerance / 100 if form is not value else mention.tolerance) + 1e-9
        if any(abs(form - allowed) <= tolerance for allowed in numbers):
            return True
    # A year on its own ("in 2026") is grounded by any cited date in that year.
    return mention.tolerance == 0.5 and not mention.percent and value in {float(day.year) for day in dates}


def _sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_BREAK.split(text) if part.strip()]


def _named_in(sentence: str, names: Sequence[str]) -> list[tuple[int, int, str]]:
    """(start, end, name) of every cited name in the sentence. A longer name hides the shorter ones inside it."""
    remaining = sentence
    found = []
    for name in names:  # longest first
        for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", remaining, flags=re.IGNORECASE):
            found.append((match.start(), match.end(), name))
        remaining = _blank_names(remaining, [name])
    return sorted(found)


def _binding_problems(sentence: str, scope: Scope) -> list[str]:
    """Figures and superlatives attached to the wrong name: each must rest on a fact about that name."""
    named = _named_in(sentence, scope.names)
    if not named:
        # A superlative about nothing named ("the best result of any product") must still be one the
        # evidence itself uses; otherwise it ranks something no fact ranks.
        return [
            f"uses '{word}' without a fact that establishes it"
            for _, _, word, _ in _superlatives(sentence)
            if word not in scope.superlatives_said
        ]
    problems = []
    present = {name for _, _, name in named}
    # Only that item's own facts (and the insight's own title): a figure about the dataset as a whole, written next
    # to a product's name, reads as that product's ("Bread … representing 66.5% of revenue", the top three's share).
    own: set[float] = set(scope.title_numbers)
    for names, figures, _said in scope.bound:
        if names & present:
            own |= figures
    _, _, rest = extract_dates(_blank_names(sentence, scope.names))
    for number in extract_numbers(rest):
        # A figure that is in no cited fact at all has already been reported.
        if _number_is_grounded(number, scope.numbers, scope.dates) and not _number_is_grounded(number, own, scope.dates):
            problems.append(f"number belongs to a different item than the one named: {number.text.strip()}")

    for start, end, word, kind in _superlatives(sentence):
        # The name the superlative most plausibly describes: the nearest one.
        _, _, name = min(named, key=lambda span: max(span[0] - end, start - span[1], 0))
        established = kind is not None and (name, kind) in scope.extremes
        # Or a fact about that name says the same thing in the same word ("bought more recently than most").
        quoted = any(name in names and (word, kind) in said for names, _, said in scope.bound)
        if not established and not quoted:
            problems.append(f"calls '{name}' the {word} without a fact that establishes it")
    return problems


def _clauses(text: str) -> list[tuple[int, int]]:
    """(start, end) of each clause of ``text``."""
    spans, begin = [], 0
    for match in _CLAUSE_BREAK.finditer(text):
        spans.append((begin, match.start()))
        begin = match.end()
    spans.append((begin, len(text)))
    return spans


def _superlatives(text: str) -> list[tuple[int, int, str, str | None]]:
    """(start, end, word, kind) of each superlative in ``text``.

    The kind is what the word ranks, read from its own clause: the biggest *decline*,
    the biggest *gain*, or simply first place. Last-place words on their own ("the
    worst seller") have no kind: no fact establishes a last place.
    """
    clauses = _clauses(text)
    found = []
    for match in _SUPERLATIVE.finditer(text):
        word = match.group(0).casefold()
        first, last = next((clause for clause in clauses if clause[0] <= match.start() < clause[1]), (0, len(text)))
        context = text[first:last]
        if _FALLING.search(context):
            kind: str | None = EXTREME_DECLINE
        elif _GROWING.search(context):
            kind = EXTREME_GAIN
        else:
            kind = None if word in _LAST_PLACE else EXTREME_TOP
        found.append((match.start(), match.end(), word, kind))
    return found


def _missing_data_problems(sentence: str, scope: Scope) -> list[str]:
    """A sentence about something this dataset cannot show, unless it says exactly that."""
    if _ABSENCE.search(sentence):
        return []
    problems = []
    for topic in sorted((scope.unavailable_topics | scope.dataset_unavailable_topics) & TOPIC_WORDS.keys()):
        # Customers are mentioned legitimately in passing ("customers buy A with B"), so without customer data only
        # customer-level claims are refused (below) — unless the text is itself about the missing analysis.
        if topic == "customers" and topic not in scope.unavailable_topics:
            continue
        if TOPIC_WORDS[topic].search(sentence):
            problems.append(f"describes {topic}, which are unavailable for this dataset")
    if "customers" not in scope.available_topics and (match := _CUSTOMER_LEVEL.search(sentence)):
        problems.append(f"makes a customer-level claim without customer evidence: '{match.group(0)}'")
    return problems


def _unsupported_names(text: str, scope: Scope) -> list[str]:
    """Capitalised words that are neither in the evidence nor ordinary vocabulary — possible invented names."""
    known = scope.vocabulary | APP_VOCABULARY
    unsupported = []
    for match in _WORD.finditer(text):
        token = match.group(0)
        before = text[: match.start()].rstrip(" \t\"'(“‘-–—•*")
        at_sentence_start = not before or before[-1] in _SENTENCE_END
        # Each part of a compound is judged by its own capital: "Customer-level", "K-Means".
        for position, part in enumerate(token.split("-")):
            acronym = len(part) >= 2 and part.isupper()
            if not part[0].isupper():
                continue
            allowed = known | SENTENCE_OPENERS if at_sentence_start and position == 0 and not acronym else known
            if part.casefold().removesuffix("'s") not in allowed:
                unsupported.append(token)
                break
    return unsupported


def violations(text: str, scope: Scope, *, max_chars: int = 900) -> list[str]:
    """Why ``text`` may not be shown, as a list of reasons; empty when it passes every check."""
    problems: list[str] = []
    if not text.strip():
        return ["empty text"]
    if len(text) > max_chars:
        problems.append(f"longer than {max_chars} characters")
    if _MARKUP.search(text):
        problems.append("contains a link, an address or markup")
    text = _normalise(text)

    dates, weekdays, rest = extract_dates(_blank_names(text, scope.names))
    for mention in dates:
        if not any(mention.matches(day) for day in scope.dates):
            problems.append(f"date not in the evidence: {mention.text.strip()}")
    for weekday in weekdays:
        if weekday.lower().removesuffix("s") not in scope.weekdays and weekday.casefold() not in scope.vocabulary:
            problems.append(f"weekday not in the evidence: {weekday}")
    for number in extract_numbers(rest):
        if not _number_is_grounded(number, scope.numbers, scope.dates):
            problems.append(f"number not in the evidence: {number.text.strip()}")

    for name in _unsupported_names(rest, scope):
        problems.append(f"name not in the evidence: {name}")
    lowered = text.casefold()
    for entity in sorted(scope.foreign_entities):
        if re.search(rf"(?<!\w){re.escape(entity)}(?!\w)", lowered):
            problems.append(f"mentions '{entity}', which is not in the cited evidence")

    if match := _CERTAINTY.search(text):
        problems.append(f"states a certainty: '{match.group(0)}'")
    for sentence in _sentences(text):
        if (match := _CAUSAL.search(sentence)) and not _NEGATION.search(sentence):
            problems.append(f"makes a causal claim: '{match.group(0)}'")
        problems += _binding_problems(sentence, scope)
        problems += _missing_data_problems(sentence, scope)
        problems += _overstatement_problems(sentence, scope)
    return list(dict.fromkeys(problems))


def _overstatement_problems(sentence: str, scope: Scope) -> list[str]:
    """Real figures read as more than they are: a level as a change, a difference as significant, a blip as a trend."""
    problems = []
    _, _, undated = extract_dates(_blank_names(sentence, scope.names))
    for match in _CHANGE_BY.finditer(undated):
        amount = float(match.group(1).replace(",", ""))
        if amount not in scope.stated_changes:
            problems.append(f"states a change of {match.group(1)}, which the evidence does not give as a change")
    if scope.conditional_numbers and not _CONDITION.search(sentence):
        for number in extract_numbers(undated):
            if _number_is_grounded(number, scope.conditional_numbers, ()) and not _number_is_grounded(
                number, scope.plain_numbers, scope.dates
            ):
                problems.append(f"states {number.text.strip()} without the condition it holds under")
    negated = bool(_NEGATION.search(sentence))
    if _SIGNIFICANT.search(sentence) and not negated and not scope.significance_found:
        problems.append("calls something significant that no statistical test in its evidence found significant")
    if _TREND.search(sentence) and not negated and not scope.trend_supported:
        problems.append("describes a trend that its evidence does not report")
    for start, end in _clauses(sentence):
        clause = sentence[start:end]
        if _NEGATION.search(clause):
            continue
        for match in _SWEEPING.finditer(clause):
            word = match.group(0).casefold()
            if word not in scope.vocabulary:
                problems.append(f"makes a sweeping claim ('{word}') that its evidence does not cover")
    return problems
