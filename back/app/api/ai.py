"""AI insights and Ask Bizlytics (``/api/ai/*``).

* ``GET  /insights``  the stored insights (or ``NOT_RUN``) — never calls a model
* ``POST /insights``  prepare them in the background; poll the GET
* ``POST /ask``       answer one question from the stored evidence and from calculations on the caller's sales records

Every endpoint resolves the dataset through the caller's business, so the evidence a
model is given — and everything it could repeat — belongs to that business alone.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query, Response, status

from app.api.deps import (
    AIProviderDep,
    AIRateLimit,
    CurrentBusiness,
    DbSession,
    JobRunnerDep,
    SessionFactoryDep,
    SettingsDep,
)
from app.core.config import Settings
from app.core.database import utcnow
from app.core.errors import AppError
from app.models import AIInsightSet, MLStatus
from app.schemas.ai import AIInsightsOut, AskOut, AskRequest, InsightsRequest, LanguageModelOut
from app.services import ai_chat_service, ai_insight_service
from app.services.ai_query_service import SalesQueries
from app.services.analytics_views import dataset_ref
from app.services.dataset_service import ResolvedDataset, resolve_dataset

DataSourceParam = Annotated[int | None, Query(ge=1, description="Defaults to the data source you worked with last.")]

router = APIRouter(prefix="/api/ai", tags=["ai insights"])


class InsightsNotReadyError(AppError):
    status_code = status.HTTP_409_CONFLICT
    code = "INSIGHTS_NOT_READY"
    message = "The insights for this dataset are not ready yet. Open AI Insights and wait for them to finish first."


def _language_model(settings: Settings) -> LanguageModelOut:
    return LanguageModelOut(
        configured=settings.ai_enabled,
        provider=settings.ai_provider if settings.ai_enabled else None,
        model=settings.ai_model if settings.ai_enabled else None,
    )


def _envelope(dataset: ResolvedDataset, row: AIInsightSet | None, settings: Settings) -> AIInsightsOut:
    """One response shape for every state: not prepared yet, in progress, unavailable, failed, ready."""
    base: dict[str, Any] = {
        "dataset": dataset_ref(dataset),
        "language_model": _language_model(settings),
        "generated_with": None,
        "insights": [],
        "unavailable": [],
        "notes": [],
        "written_by": {"model": 0, "rules": 0},
        "requested_at": None,
        "started_at": None,
        "generated_at": None,
        "duration_ms": None,
    }
    if not dataset.completed:
        return AIInsightsOut(
            **base, status=MLStatus.UNAVAILABLE, available=False, message=ai_insight_service.NEEDS_MAPPING_MESSAGE
        )
    if row is None:
        return AIInsightsOut(**base, status="NOT_RUN", available=True, message=None)
    result = row.result or {}
    base.update(
        generated_with=row.model if result.get("written_by", {}).get("model") else None,
        insights=[{**insight, "generated_at": row.completed_at} for insight in result.get("insights", [])],
        unavailable=result.get("unavailable", []),
        notes=result.get("notes", []),
        written_by=result.get("written_by", base["written_by"]),
        requested_at=row.created_at,
        started_at=row.started_at,
        generated_at=row.completed_at if row.status == MLStatus.COMPLETED else None,
        duration_ms=row.duration_ms,
    )
    return AIInsightsOut(**base, status=row.status, available=row.status != MLStatus.UNAVAILABLE, message=row.message)


@router.get("/insights", response_model=AIInsightsOut)
def get_insights(
    business: CurrentBusiness, db: DbSession, settings: SettingsDep, data_source_id: DataSourceParam = None
) -> AIInsightsOut:
    """The stored insights for this dataset. Never prepares anything."""
    dataset = resolve_dataset(db, business, data_source_id)
    row = ai_insight_service.settle_interrupted(
        db, ai_insight_service.find_set(db, dataset), settings.ml_job_timeout_seconds
    )
    return _envelope(dataset, row, settings)


@router.post("/insights", response_model=AIInsightsOut, dependencies=[AIRateLimit])
def prepare_insights(
    data: InsightsRequest,
    response: Response,
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
    runner: JobRunnerDep,
    session_factory: SessionFactoryDep,
    provider: AIProviderDep,
) -> AIInsightsOut:
    """Build the evidence and write the insights in the background (202), or return the stored ones (200)."""
    dataset = resolve_dataset(db, business, data.data_source_id)
    if not dataset.completed:
        return _envelope(dataset, None, settings)
    row, started = ai_insight_service.request_insights(
        db, dataset, runner=runner, session_factory=session_factory, settings=settings, provider=provider, force=data.force
    )
    if started:
        response.status_code = status.HTTP_202_ACCEPTED
    return _envelope(dataset, row, settings)


@router.post("/ask", response_model=AskOut, dependencies=[AIRateLimit])
def ask(
    data: AskRequest, business: CurrentBusiness, db: DbSession, settings: SettingsDep, provider: AIProviderDep
) -> AskOut:
    """Answer one question from this dataset's stored evidence and from calculations on its sales records."""
    dataset = resolve_dataset(db, business, data.data_source_id, require_completed=True)
    row = ai_insight_service.find_set(db, dataset)
    if row is None or row.status != MLStatus.COMPLETED or not row.evidence:
        raise InsightsNotReadyError()
    reply = ai_chat_service.answer(row.evidence, data.question, provider, SalesQueries(db, dataset))
    return AskOut(
        dataset=dataset_ref(dataset),
        question=data.question,
        language_model=_language_model(settings),
        generated_at=utcnow(),
        **reply,
    )
