from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.schemas.analytics import DatasetRefOut
from app.services.ai_chat_service import MAX_QUESTION_CHARS

InsightType = Literal[
    "SALES_GROWTH", "SALES_DECLINE", "ANOMALY", "FORECAST", "PRODUCT_PERFORMANCE", "PRODUCT_ASSOCIATION",
    "CUSTOMER_SEGMENT", "RECOMMENDATION",
]  # fmt: skip


class InsightsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Defaults to the data source the user worked with last.
    data_source_id: int | None = Field(default=None, ge=1)
    # Write the insights again even though stored ones exist (the ML results are reused).
    force: bool = False


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=MAX_QUESTION_CHARS)]
    data_source_id: int | None = Field(default=None, ge=1)


class EvidenceOut(BaseModel):
    id: str
    statement: str
    # The analysis the fact came from (only on answers; an insight names its sources once).
    source: str | None = None


class TraceItemOut(BaseModel):
    text: str
    # The evidence fact that supports this figure or name (None: not matched to a single fact).
    fact_id: str | None


class TraceSentenceOut(BaseModel):
    sentence: str
    figures: list[TraceItemOut]
    names: list[TraceItemOut]
    # verified: every figure/name matched a cited fact · general: nothing to check · unmatched: something wasn't matched
    status: Literal["verified", "general", "unmatched"]


class InsightExplanationOut(BaseModel):
    """Explainable AI: why the insight exists and what supports each sentence of it."""

    rule: str
    kind: str | None
    sources: list[str]
    trace: list[TraceSentenceOut]
    wording: str
    model_wording_rejected: list[str]


class InsightOut(BaseModel):
    id: str
    type: InsightType
    # observation (what happened) | prediction (what a model forecasts) | recommendation (what to consider)
    kind: Literal["observation", "prediction", "recommendation"]
    title: str
    summary: str
    evidence: list[EvidenceOut]
    # Source analytics, e.g. "Market basket analysis (Apriori)".
    source: str
    # Confidence / caveat, where one applies.
    qualification: str | None
    # model: worded by the language model and verified against the evidence. rules: the built-in summariser.
    written_by: Literal["model", "rules"]
    # Absent on insights stored before explanations were added.
    explanation: InsightExplanationOut | None = None
    generated_at: datetime | None


class UnavailableInsightOut(BaseModel):
    type: InsightType
    title: str
    reason: str


class LanguageModelOut(BaseModel):
    # False: AI_PROVIDER is "none"; the rule-based summariser writes everything.
    configured: bool
    provider: str | None
    model: str | None


class AIInsightsOut(BaseModel):
    dataset: DatasetRefOut
    # NOT_RUN | PENDING | RUNNING | COMPLETED | UNAVAILABLE | FAILED
    status: str
    available: bool
    message: str | None
    # What this server is configured with now.
    language_model: LanguageModelOut
    # The model that worded the stored insights; null when the rule-based summariser wrote them all.
    generated_with: str | None
    insights: list[InsightOut]
    # What cannot be assessed for this dataset, with the reason — instead of an invented insight.
    unavailable: list[UnavailableInsightOut]
    notes: list[str]
    written_by: dict[str, int]
    requested_at: datetime | None
    started_at: datetime | None
    generated_at: datetime | None
    duration_ms: int | None


class AskOut(BaseModel):
    dataset: DatasetRefOut
    question: str
    answer: str
    evidence: list[EvidenceOut]
    answered_by: Literal["model", "rules"]
    # True when the computed analytics cannot answer the question.
    insufficient: bool
    notes: list[str]
    language_model: LanguageModelOut
    generated_at: datetime
