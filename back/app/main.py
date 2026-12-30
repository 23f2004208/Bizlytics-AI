"""Bizlytics AI API — application factory.

Run locally:  uvicorn app.main:app --reload --port 8000   (from the backend/ folder)
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import admin, ai, analytics, auth, data, health, ml, sync
from app.api.deps import analytics_refresher_for, get_sync_runner
from app.core.config import Settings, get_settings
from app.core.database import get_session_factory
from app.core.errors import register_exception_handlers
from app.core.frontend import mount_frontend
from app.core.middleware import OriginCheckMiddleware, SecurityHeadersMiddleware
from app.core.rate_limit import RateLimiter
from app.services import sync_service
from app.services.ai_provider import build_provider
from app.services.ml_service import get_job_runner
from app.services.sync_scheduler import SyncScheduler


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    # The HTTP client logs every request URL at INFO; keep only problems.
    logging.getLogger("httpx2").setLevel(logging.WARNING)


def build_scheduler(settings: Settings) -> SyncScheduler:
    """The background sync scheduler, wired to the same workers and analytics refresh as a manual sync."""
    session_factory = get_session_factory()
    return SyncScheduler(
        session_factory=session_factory,
        settings=settings,
        runner=get_sync_runner(),
        on_changed=analytics_refresher_for(settings, session_factory, get_job_runner(), build_provider(settings)),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger = logging.getLogger("bizlytics")
        logger.info("Starting %s (%s)", settings.app_name, settings.environment)
        if settings.ai_enabled:
            logger.info("AI insights use the language model %s via %s", settings.ai_model, settings.ai_provider)
        else:
            logger.info("AI_PROVIDER is 'none': insights are written by the rule-based summariser")
        # Tests drive the scheduler directly; a real process runs it for as long as it lives.
        scheduler: SyncScheduler | None = None
        if settings.environment != "test" and sync_service.scheduler_active(settings):
            scheduler = build_scheduler(settings)
            scheduler.start()
        else:
            logger.info("Background sync is off for this process")
        app.state.sync_scheduler = scheduler
        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.stop()

    app = FastAPI(
        title=f"{settings.app_name} API",
        version="1.0.0",
        lifespan=lifespan,
        # Interactive docs only outside production.
        docs_url=None if settings.environment == "production" else "/api/docs",
        redoc_url=None,
        openapi_url=None if settings.environment == "production" else "/api/openapi.json",
    )
    # Per application, so every test (and every process) starts with empty counters.
    app.state.rate_limiter = RateLimiter()
    app.state.sync_scheduler = None

    register_exception_handlers(app)

    # Middleware added last runs first: CORS -> origin check -> security headers -> app.
    app.add_middleware(SecurityHeadersMiddleware, https_only=settings.cookie_secure)
    app.add_middleware(OriginCheckMiddleware, allowed_origins=settings.cors_origin_list)
    app.add_middleware(
        CORSMiddleware,
        # Explicit origins only: with credentials, a wildcard would let any site in.
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "Accept"],
    )

    for router in (
        health.router,
        auth.router,
        data.router,
        sync.router,
        analytics.data_router,
        analytics.dashboard_router,
        analytics.ml_router,
        ml.router,
        ai.router,
        admin.router,
    ):
        app.include_router(router)

    # Last, because it answers every path that is not an API route.
    if settings.frontend_dist_dir:
        mount_frontend(app, settings.frontend_dist_dir)

    return app


app = create_app()
