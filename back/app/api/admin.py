"""Administration (``/api/admin/*``): overview, user management and sync health.

Every route depends on ``AdminUser``, so each one requires a signed-in account with
the ADMIN role; anyone else gets 401 or 403 before any query runs. None of them
returns sales data — see ``admin_service``.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, status

from app.api.deps import AdminUser, DbSession, SettingsDep
from app.models import SyncStatus
from app.schemas.admin import (
    AdminOverviewOut,
    AdminUserDetailOut,
    AdminUserPageOut,
    AdminUserUpdate,
    SyncHealthPageOut,
)
from app.services import admin_service

router = APIRouter(prefix="/api/admin", tags=["admin"])

Page = Annotated[int, Query(ge=1, le=100_000)]
PageSize = Annotated[int, Query(ge=1, le=admin_service.MAX_PAGE_SIZE)]


@router.get("/overview", response_model=AdminOverviewOut)
def overview(_admin: AdminUser, db: DbSession, settings: SettingsDep) -> AdminOverviewOut:
    return AdminOverviewOut(**admin_service.overview(db, settings))


@router.get("/users", response_model=AdminUserPageOut)
def list_users(
    _admin: AdminUser,
    db: DbSession,
    search: Annotated[str | None, Query(max_length=100)] = None,
    page: Page = 1,
    page_size: PageSize = admin_service.DEFAULT_PAGE_SIZE,
) -> AdminUserPageOut:
    items, total = admin_service.list_users(db, search=search, page=page, page_size=page_size)
    return AdminUserPageOut(items=items, total=total, page=page, page_size=page_size)


@router.get("/users/{user_id}", response_model=AdminUserDetailOut)
def view_user(user_id: int, _admin: AdminUser, db: DbSession) -> AdminUserDetailOut:
    return AdminUserDetailOut(**admin_service.user_detail(db, user_id))


@router.patch("/users/{user_id}", response_model=AdminUserDetailOut)
def update_user(user_id: int, data: AdminUserUpdate, admin: AdminUser, db: DbSession) -> AdminUserDetailOut:
    """Disable or re-enable an account."""
    admin_service.set_active(db, admin, user_id, data.is_active)
    return AdminUserDetailOut(**admin_service.user_detail(db, user_id))


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(user_id: int, admin: AdminUser, db: DbSession) -> None:
    """Delete an account and everything it owns. This cannot be undone."""
    admin_service.delete_user(db, admin, user_id)


@router.get("/sync-health", response_model=SyncHealthPageOut)
def sync_health(
    _admin: AdminUser,
    db: DbSession,
    status_filter: Annotated[SyncStatus | None, Query(alias="status")] = None,
    page: Page = 1,
    page_size: PageSize = admin_service.DEFAULT_PAGE_SIZE,
) -> SyncHealthPageOut:
    items, total = admin_service.sync_health(db, status=status_filter, page=page, page_size=page_size)
    return SyncHealthPageOut(items=items, total=total, page=page, page_size=page_size)
