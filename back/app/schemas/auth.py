from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, EmailStr, Field, StringConstraints, field_validator

from app.models import UserRole

# Names are trimmed; passwords are deliberately NOT trimmed.
FullName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
BusinessName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
BusinessType = Annotated[str, StringConstraints(strip_whitespace=True, max_length=80)]

PASSWORD_MIN_LENGTH = 8
PASSWORD_MAX_LENGTH = 128


def _normalize_email(value: str) -> str:
    # EmailStr only lower-cases the domain; uniqueness must be case-insensitive.
    return value.strip().lower()


class RegisterRequest(BaseModel):
    # "forbid" means a client cannot smuggle in fields such as ``role``.
    model_config = ConfigDict(extra="forbid")

    full_name: FullName
    business_name: BusinessName
    email: EmailStr
    password: str = Field(min_length=PASSWORD_MIN_LENGTH, max_length=PASSWORD_MAX_LENGTH)
    business_type: BusinessType | None = None

    @field_validator("email")
    @classmethod
    def _lower_email(cls, value: str) -> str:
        return _normalize_email(value)

    @field_validator("password")
    @classmethod
    def _password_strength(cls, value: str) -> str:
        if not re.search(r"[A-Za-z]", value) or not re.search(r"\d", value):
            raise ValueError("Password must contain at least one letter and one number.")
        return value

    @field_validator("business_type")
    @classmethod
    def _blank_business_type_is_none(cls, value: str | None) -> str | None:
        return value or None


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(min_length=1, max_length=PASSWORD_MAX_LENGTH)

    @field_validator("email")
    @classmethod
    def _lower_email(cls, value: str) -> str:
        return _normalize_email(value)


class ProfileUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_name: FullName | None = None
    business_name: BusinessName | None = None
    business_type: BusinessType | None = None


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    full_name: str
    email: str
    role: UserRole
    is_active: bool
    created_at: datetime


class BusinessOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    business_name: str
    business_type: str | None
    created_at: datetime


class OnboardingStatus(BaseModel):
    has_data_source: bool
    has_successful_import: bool
    latest_data_source_id: int | None


class SessionOut(BaseModel):
    user: UserOut
    business: BusinessOut | None
    onboarding: OnboardingStatus
