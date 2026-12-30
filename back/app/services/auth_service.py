"""User registration, authentication and admin provisioning."""

from __future__ import annotations

import logging

from pwdlib.exceptions import UnknownHashError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.errors import AccountDisabledError, EmailAlreadyRegisteredError, InvalidCredentialsError
from app.core.security import hash_password, verify_password, verify_password_against_dummy
from app.models import (
    Business,
    DataImport,
    DataSource,
    ImportStatus,
    User,
    UserRole,
)
from app.schemas.auth import OnboardingStatus, ProfileUpdateRequest, RegisterRequest

logger = logging.getLogger("bizlytics.auth")


def get_user_by_email(db: Session, email: str) -> User | None:
    return db.scalar(select(User).where(User.email == email.strip().lower()))


def register_user(db: Session, data: RegisterRequest) -> User:
    """Create a USER account together with its business. Never creates admins."""
    if get_user_by_email(db, data.email) is not None:
        raise EmailAlreadyRegisteredError()

    user = User(
        full_name=data.full_name,
        email=data.email,
        password_hash=hash_password(data.password),
        role=UserRole.USER,
        is_active=True,
    )
    user.business = Business(business_name=data.business_name, business_type=data.business_type)
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        # Two simultaneous sign-ups with the same email: the unique index wins.
        db.rollback()
        raise EmailAlreadyRegisteredError() from exc
    logger.info("Registered user id=%s", user.id)
    return user


def authenticate_user(db: Session, email: str, password: str) -> User:
    user = get_user_by_email(db, email)
    if user is None:
        verify_password_against_dummy(password)
        raise InvalidCredentialsError()
    try:
        valid = verify_password(password, user.password_hash)
    except UnknownHashError:
        logger.error("User id=%s has an unrecognised password hash format", user.id)
        valid = False
    if not valid:
        raise InvalidCredentialsError()
    if not user.is_active:
        raise AccountDisabledError()
    return user


def update_profile(db: Session, user: User, data: ProfileUpdateRequest) -> User:
    if data.full_name is not None:
        user.full_name = data.full_name
    if user.business is not None:
        if data.business_name is not None:
            user.business.business_name = data.business_name
        if "business_type" in data.model_fields_set:
            user.business.business_type = data.business_type or None
    db.commit()
    return user


def onboarding_status(db: Session, user: User) -> OnboardingStatus:
    latest_source_id: int | None = None
    has_success = False
    if user.business is not None:
        latest_source_id = db.scalar(
            select(DataSource.id)
            .where(DataSource.business_id == user.business.id)
            .order_by(DataSource.updated_at.desc(), DataSource.id.desc())
            .limit(1)
        )
        has_success = (
            db.scalar(
                select(DataImport.id)
                .join(DataImport.data_source)
                .where(
                    DataSource.business_id == user.business.id,
                    DataImport.status == ImportStatus.SUCCEEDED,
                )
                .limit(1)
            )
            is not None
        )
    return OnboardingStatus(
        has_data_source=latest_source_id is not None,
        has_successful_import=has_success,
        latest_data_source_id=latest_source_id,
    )


def create_admin(
    db: Session, *, full_name: str, email: str, password: str, promote_existing: bool = False
) -> User:
    """Provision an ADMIN account. Only reachable from the CLI, never from the public API."""
    existing = get_user_by_email(db, email)
    if existing is not None:
        if not promote_existing:
            raise EmailAlreadyRegisteredError()
        existing.role = UserRole.ADMIN
        db.commit()
        return existing

    admin = User(
        full_name=full_name.strip(),
        email=email.strip().lower(),
        password_hash=hash_password(password),
        role=UserRole.ADMIN,
        is_active=True,
    )
    db.add(admin)
    db.commit()
    return admin
