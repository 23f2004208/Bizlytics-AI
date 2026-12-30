"""Administration: accounts and sync health across every business.

Deliberately small, and deliberately blind to business data: nothing here reads a
sales record, a sheet's contents, an ML result or an insight. An administrator sees
who has an account, which sheets are connected (by name) and whether they are
syncing — enough to support users without looking at their sales.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from sqlalchemy import case, func, or_, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.database import utcnow
from app.core.errors import AppError, ForbiddenError, NotFoundError
from app.models import Business, ConnectionStatus, DataSource, SyncRun, SyncStatus, User, UserRole
from app.services import sync_service

logger = logging.getLogger("bizlytics.admin")

DEFAULT_PAGE_SIZE = 25
MAX_PAGE_SIZE = 100


class AdminProtectedError(ForbiddenError):
    code = "ADMIN_PROTECTED"
    message = "Administrator accounts can only be changed from the server command line."


class CannotModifySelfError(AppError):
    status_code = 409
    code = "CANNOT_MODIFY_SELF"
    message = "You can't disable or delete your own account."


def _count(db: Session, model: Any, *where: Any) -> int:
    return db.scalar(select(func.count()).select_from(model).where(*where)) or 0


def overview(db: Session, settings: Settings) -> dict[str, Any]:
    total, active = _count(db, User), _count(db, User, User.is_active.is_(True))
    return {
        "total_users": total,
        "active_users": active,
        "disabled_users": total - active,
        "data_sources": _count(db, DataSource),
        "connected_sheets": _count(db, DataSource, DataSource.connection_status == ConnectionStatus.CONNECTED),
        "sync_failures": _count(db, DataSource, DataSource.sync_status == SyncStatus.FAILED),
        "failed_syncs_24h": _count(
            db, SyncRun, SyncRun.status == SyncStatus.FAILED, SyncRun.started_at >= utcnow() - timedelta(hours=24)
        ),
        "syncing_now": _count(db, DataSource, DataSource.sync_status == SyncStatus.SYNCING),
        "auto_sync": {
            "enabled": sync_service.scheduler_active(settings),
            "interval_minutes": settings.sync_interval_minutes,
        },
    }


def _source_totals() -> Any:
    """Per user: how many data sources, and the latest successful sync of any of them."""
    return (
        select(
            Business.user_id.label("user_id"),
            func.count(DataSource.id).label("sources"),
            func.max(DataSource.last_sync_at).label("last_sync_at"),
        )
        .join(DataSource, DataSource.business_id == Business.id)
        .group_by(Business.user_id)
        .subquery()
    )


def _user_row(user: User, business_name: str | None, sources: int | None, last_sync_at: Any) -> dict[str, Any]:
    return {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "role": user.role,
        "is_active": user.is_active,
        "created_at": user.created_at,
        "business_name": business_name,
        "data_sources": sources or 0,
        "last_sync_at": last_sync_at,
    }


def list_users(
    db: Session, *, search: str | None = None, page: int = 1, page_size: int = DEFAULT_PAGE_SIZE
) -> tuple[list[dict[str, Any]], int]:
    totals = _source_totals()
    where = []
    if search and search.strip():
        term = search.strip().lower()
        # autoescape: "%" and "_" typed by the admin are searched for, not treated as wildcards.
        where.append(
            or_(
                func.lower(User.full_name).contains(term, autoescape=True),
                User.email.contains(term, autoescape=True),
                func.lower(Business.business_name).contains(term, autoescape=True),
            )
        )
    base = select(User.id).outerjoin(Business, Business.user_id == User.id).where(*where)
    total = db.scalar(select(func.count()).select_from(base.subquery())) or 0
    rows = db.execute(
        select(User, Business.business_name, totals.c.sources, totals.c.last_sync_at)
        .outerjoin(Business, Business.user_id == User.id)
        .outerjoin(totals, totals.c.user_id == User.id)
        .where(*where)
        .order_by(User.created_at.desc(), User.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return [_user_row(user, business_name, sources, last_sync) for user, business_name, sources, last_sync in rows], total


def get_user(db: Session, user_id: int) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise NotFoundError("User not found.")
    return user


def user_detail(db: Session, user_id: int) -> dict[str, Any]:
    user = get_user(db, user_id)
    business = user.business
    sources = (
        list(db.scalars(select(DataSource).where(DataSource.business_id == business.id).order_by(DataSource.id)))
        if business
        else []
    )
    synced = [source.last_sync_at for source in sources if source.last_sync_at is not None]
    return {
        **_user_row(user, business.business_name if business else None, len(sources), max(synced) if synced else None),
        "business_type": business.business_type if business else None,
        "sources": [
            {
                "id": source.id,
                "spreadsheet_name": source.spreadsheet_name,
                "sheet_name": source.sheet_name,
                "connection_status": source.connection_status,
                "sync_status": source.sync_status,
                "last_sync_at": source.last_sync_at,
                "error": source.last_error,
            }
            for source in sources
        ],
    }


def _modifiable(db: Session, admin: User, user_id: int) -> User:
    user = get_user(db, user_id)
    if user.id == admin.id:
        raise CannotModifySelfError()
    if user.role == UserRole.ADMIN:
        raise AdminProtectedError()
    return user


def set_active(db: Session, admin: User, user_id: int, is_active: bool) -> User:
    """Disable or re-enable an account. A disabled user is signed out at once and is no longer synchronised."""
    user = _modifiable(db, admin, user_id)
    user.is_active = is_active
    db.commit()
    logger.info("Admin id=%s set user id=%s active=%s", admin.id, user.id, is_active)
    return user


def delete_user(db: Session, admin: User, user_id: int) -> None:
    """Delete an account with its business, data sources, sales data and results."""
    user = _modifiable(db, admin, user_id)
    deleted_id = user.id
    db.delete(user)
    db.commit()
    logger.info("Admin id=%s deleted user id=%s", admin.id, deleted_id)


def sync_health(
    db: Session, *, status: SyncStatus | None = None, page: int = 1, page_size: int = DEFAULT_PAGE_SIZE
) -> tuple[list[dict[str, Any]], int]:
    """Every data source with its owner and sync state, problems first."""
    where = [DataSource.sync_status == status] if status is not None else []
    total = _count(db, DataSource, *where)
    # Failed first, then syncing, then the rest; the most consecutive failures first within those.
    severity = case((DataSource.sync_status == SyncStatus.FAILED, 0), (DataSource.sync_status == SyncStatus.SYNCING, 1), else_=2)
    rows = db.execute(
        select(DataSource, Business.business_name, User.id, User.full_name, User.email)
        .join(Business, Business.id == DataSource.business_id)
        .join(User, User.id == Business.user_id)
        .where(*where)
        .order_by(severity, DataSource.sync_failures.desc(), DataSource.id)
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return [
        {
            "data_source_id": source.id,
            "user_id": user_id,
            "user_name": user_name,
            "user_email": user_email,
            "business_name": business_name,
            "spreadsheet_name": source.spreadsheet_name,
            "sheet_name": source.sheet_name,
            "connection_status": source.connection_status,
            "status": source.sync_status,
            "last_sync_at": source.last_sync_at,
            "last_attempt_at": source.last_sync_attempt_at,
            "consecutive_failures": source.sync_failures,
            "error": source.last_error if source.sync_status == SyncStatus.FAILED else None,
        }
        for source, business_name, user_id, user_name, user_email in rows
    ], total
