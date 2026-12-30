"""Synchronisation of a data source (``/api/data-sources/{id}/...``).

* ``POST /sync``        Sync Now: starts a sync in the background (202); poll the GET
* ``GET  /sync``        current state, the latest run and recent history
* ``POST /disconnect``  stop synchronising this sheet; imported data and analytics stay
* ``POST /reconnect``   check the sheet can still be read and resume synchronising

The state returned is what happened, read from the database: a sync is "syncing"
only while a worker holds its claim, and its counts are those of the comparison that
was actually made.
"""

from __future__ import annotations

from fastapi import APIRouter, status
from sqlalchemy.orm import Session

from app.api.deps import (
    AnalyticsRefresherDep,
    CurrentBusiness,
    DbSession,
    SessionFactoryDep,
    SettingsDep,
    SyncRateLimit,
    SyncRunnerDep,
)
from app.core.config import Settings
from app.models import DataSource, DataSourceProvider, SyncTrigger
from app.schemas.data import DataSourceOut
from app.schemas.sync import AutoSyncOut, SyncRunOut, SyncStateOut
from app.services import data_source_service, sync_service
from app.services.source_gateway import source_gateway

router = APIRouter(prefix="/api/data-sources", tags=["synchronisation"])


def _state(db: Session, source: DataSource, settings: Settings) -> SyncStateOut:
    sync_service.settle_interrupted(db, source, settings)
    runs = [SyncRunOut.model_validate(run) for run in sync_service.recent_runs(db, source)]
    return SyncStateOut(
        data_source_id=source.id,
        status=source.sync_status,
        connection_status=source.connection_status,
        last_sync_at=source.last_sync_at,
        last_attempt_at=source.last_sync_attempt_at,
        consecutive_failures=source.sync_failures,
        auto_sync=AutoSyncOut(
            enabled=sync_service.scheduler_active(settings), interval_minutes=settings.sync_interval_minutes
        ),
        latest=runs[0] if runs else None,
        history=runs,
    )


@router.get("/{data_source_id}/sync", response_model=SyncStateOut)
def sync_state(data_source_id: int, business: CurrentBusiness, db: DbSession, settings: SettingsDep) -> SyncStateOut:
    return _state(db, data_source_service.get_data_source(db, business, data_source_id), settings)


@router.post(
    "/{data_source_id}/sync",
    response_model=SyncStateOut,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[SyncRateLimit],
)
def sync_now(
    data_source_id: int,
    business: CurrentBusiness,
    db: DbSession,
    settings: SettingsDep,
    runner: SyncRunnerDep,
    session_factory: SessionFactoryDep,
    refresh_analytics: AnalyticsRefresherDep,
) -> SyncStateOut:
    """Read the sheet now and update the data if it changed. Answers at once; the work runs in the background."""
    source = data_source_service.get_data_source(db, business, data_source_id)
    sync_service.request_sync(
        db,
        source,
        SyncTrigger.MANUAL,
        settings=settings,
        runner=runner,
        session_factory=session_factory,
        on_changed=refresh_analytics,
    )
    return _state(db, source, settings)


@router.post("/{data_source_id}/disconnect", response_model=DataSourceOut)
def disconnect_data_source(data_source_id: int, business: CurrentBusiness, db: DbSession) -> DataSourceOut:
    """Stop synchronising this sheet. Nothing is deleted: the imported data and its analytics stay."""
    source = data_source_service.get_data_source(db, business, data_source_id)
    return data_source_service.to_out(db, data_source_service.disconnect(db, source))


@router.post("/{data_source_id}/reconnect", response_model=DataSourceOut)
def reconnect_data_source(data_source_id: int, business: CurrentBusiness, db: DbSession) -> DataSourceOut:
    """Check that the shared sheet can still be read, and resume synchronising it."""
    source = data_source_service.get_data_source(db, business, data_source_id)
    if source.provider == DataSourceProvider.FILE_UPLOAD:
        # Nothing remote to check: the stored file is still there.
        return data_source_service.to_out(db, data_source_service.mark_connected(db, source))
    with source_gateway(source) as gateway:
        source = data_source_service.reconnect(db, source, gateway)
    return data_source_service.to_out(db, source)
