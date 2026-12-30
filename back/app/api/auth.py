from __future__ import annotations

from fastapi import APIRouter, Response, status

from app.api.deps import AuthRateLimit, CurrentUser, DbSession, SettingsDep
from app.core.config import Settings
from app.core.security import create_access_token
from app.models import User
from app.schemas.auth import (
    BusinessOut,
    LoginRequest,
    ProfileUpdateRequest,
    RegisterRequest,
    SessionOut,
    UserOut,
)
from app.services import auth_service

router = APIRouter(prefix="/api", tags=["auth"])


def _set_session_cookie(response: Response, user: User, settings: Settings) -> None:
    response.set_cookie(
        key=settings.auth_cookie_name,
        value=create_access_token(user.id, settings),
        max_age=settings.access_token_expire_minutes * 60,
        path="/",
        domain=settings.cookie_domain,
        secure=settings.cookie_secure,
        # Not readable from JavaScript, so an XSS bug cannot steal the session.
        httponly=True,
        # Lax: not sent on cross-site POSTs (CSRF), but sent on top-level
        # navigations into the app (e.g. a link from an email).
        samesite="lax",
    )


def _session_out(db: DbSession, user: User) -> SessionOut:
    return SessionOut(
        user=UserOut.model_validate(user),
        business=BusinessOut.model_validate(user.business) if user.business else None,
        onboarding=auth_service.onboarding_status(db, user),
    )


@router.post(
    "/auth/register", response_model=SessionOut, status_code=status.HTTP_201_CREATED, dependencies=[AuthRateLimit]
)
def register(data: RegisterRequest, response: Response, db: DbSession, settings: SettingsDep) -> SessionOut:
    user = auth_service.register_user(db, data)
    _set_session_cookie(response, user, settings)
    return _session_out(db, user)


# Rate-limited per client address: ten password guesses a minute, not ten thousand.
@router.post("/auth/login", response_model=SessionOut, dependencies=[AuthRateLimit])
def login(data: LoginRequest, response: Response, db: DbSession, settings: SettingsDep) -> SessionOut:
    user = auth_service.authenticate_user(db, data.email, data.password)
    _set_session_cookie(response, user, settings)
    return _session_out(db, user)


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(response: Response, settings: SettingsDep) -> None:
    response.delete_cookie(
        key=settings.auth_cookie_name,
        path="/",
        domain=settings.cookie_domain,
        secure=settings.cookie_secure,
        httponly=True,
        samesite="lax",
    )


@router.get("/auth/me", response_model=SessionOut)
def me(user: CurrentUser, db: DbSession) -> SessionOut:
    return _session_out(db, user)


@router.patch("/profile", response_model=SessionOut)
def update_profile(data: ProfileUpdateRequest, user: CurrentUser, db: DbSession) -> SessionOut:
    auth_service.update_profile(db, user, data)
    return _session_out(db, user)
