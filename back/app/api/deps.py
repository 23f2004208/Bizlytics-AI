"""Shared FastAPI dependencies: settings, DB session, current user, roles, background work."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.database import get_db, get_session_factory
from app.core.errors import BusinessRequiredError, ForbiddenError, NotAuthenticatedError
from app.core.rate_limit import RateLimiter
from app.core.security import InvalidAccessToken, decode_access_token
from app.models import Business, User, UserRole
from app.services import ai_insight_service
from app.services.ai_provider import AIProvider, build_provider
from app.services.ml_service import JobRunner, ThreadJobRunner, get_job_runner

SettingsDep = Annotated[Settings, Depends(get_settings)]
DbSession = Annotated[Session, Depends(get_db)]
# Background jobs outlive the request, so they open their own sessions from this factory.
SessionFactoryDep = Annotated[sessionmaker[Session], Depends(get_session_factory)]
JobRunnerDep = Annotated[JobRunner, Depends(get_job_runner)]


def get_optional_user(request: Request, db: DbSession, settings: SettingsDep) -> User | None:
    token = request.cookies.get(settings.auth_cookie_name)
    if not token:
        return None
    try:
        payload = decode_access_token(token, settings)
    except InvalidAccessToken:
        return None
    user = db.get(User, payload.user_id)
    if user is None or not user.is_active:
        return None
    return user


def get_current_user(user: Annotated[User | None, Depends(get_optional_user)]) -> User:
    if user is None:
        raise NotAuthenticatedError()
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def require_admin(user: CurrentUser) -> User:
    if user.role != UserRole.ADMIN:
        raise ForbiddenError()
    return user


AdminUser = Annotated[User, Depends(require_admin)]


def get_current_business(user: CurrentUser) -> Business:
    if user.business is None:
        raise BusinessRequiredError()
    return user.business


CurrentBusiness = Annotated[Business, Depends(get_current_business)]


# --- Background synchronisation and AI ------------------------------------------------------------


@lru_cache
def get_sync_runner() -> JobRunner:
    """Syncs wait on the network, so they get their own small pool and never queue behind model training."""
    return ThreadJobRunner(get_settings().sync_max_workers, name="bizlytics-sync")


SyncRunnerDep = Annotated[JobRunner, Depends(get_sync_runner)]


def get_ai_provider(settings: SettingsDep) -> AIProvider | None:
    """The configured language model, or None when AI_PROVIDER is "none"."""
    return build_provider(settings)


AIProviderDep = Annotated[AIProvider | None, Depends(get_ai_provider)]

AnalyticsRefresher = Callable[[int], None]


def analytics_refresher_for(
    settings: Settings, session_factory: sessionmaker[Session], runner: JobRunner, provider: AIProvider | None
) -> AnalyticsRefresher:
    """What a sync calls after it rewrote a dataset: queue the ML results and insights that are now missing."""

    def refresh(data_source_id: int) -> None:
        runner.submit(lambda: ai_insight_service.refresh(session_factory, data_source_id, settings, provider))

    return refresh


def get_analytics_refresher(
    settings: SettingsDep, session_factory: SessionFactoryDep, runner: JobRunnerDep, provider: AIProviderDep
) -> AnalyticsRefresher:
    return analytics_refresher_for(settings, session_factory, runner, provider)


AnalyticsRefresherDep = Annotated[AnalyticsRefresher, Depends(get_analytics_refresher)]


# --- Rate limiting ---------------------------------------------------------------------------------


def _limiter(request: Request) -> RateLimiter:
    return request.app.state.rate_limiter


def limit_auth_attempts(request: Request, settings: SettingsDep) -> None:
    """Sign-in / sign-up attempts per client address (password guessing, account spam)."""
    if settings.rate_limit_enabled:
        client = request.client.host if request.client else "unknown"
        _limiter(request).enforce(f"auth:{client}", settings.rate_limit_auth_per_minute)


def limit_ai_requests(request: Request, user: CurrentUser, settings: SettingsDep) -> None:
    """Requests that may call a language model, per user."""
    if settings.rate_limit_enabled:
        _limiter(request).enforce(f"ai:{user.id}", settings.rate_limit_ai_per_minute)


def limit_sync_requests(request: Request, user: CurrentUser, settings: SettingsDep) -> None:
    """Requests that read a sheet or file and import it, per user."""
    if settings.rate_limit_enabled:
        _limiter(request).enforce(f"sync:{user.id}", settings.rate_limit_sync_per_minute)


AuthRateLimit = Depends(limit_auth_attempts)
AIRateLimit = Depends(limit_ai_requests)
SyncRateLimit = Depends(limit_sync_requests)
