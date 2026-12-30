"""Password hashing, JWT access tokens and encryption of secrets at rest."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache

import jwt
from cryptography.fernet import Fernet, InvalidToken
from pwdlib import PasswordHash

from app.core.config import Settings

# Argon2id with pwdlib's recommended parameters (same approach as the FastAPI docs).
_password_hash = PasswordHash.recommended()

# Verified against when the email is unknown, so a failed login takes the same
# time whether or not the account exists (prevents user enumeration by timing).
_DUMMY_HASH = _password_hash.hash("bizlytics-dummy-password-for-timing")

ACCESS_TOKEN_TYPE = "access"


def hash_password(password: str) -> str:
    return _password_hash.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return _password_hash.verify(password, password_hash)


def verify_password_against_dummy(password: str) -> None:
    _password_hash.verify(password, _DUMMY_HASH)


@dataclass(frozen=True)
class TokenPayload:
    user_id: int
    expires_at: datetime


class InvalidAccessToken(Exception):
    """Raised when a JWT is missing, malformed, expired or signed with another key."""


def create_access_token(user_id: int, settings: Settings, *, now: datetime | None = None) -> str:
    issued_at = now or datetime.now(UTC)
    payload = {
        # PyJWT >= 2.10 requires "sub" to be a string.
        "sub": str(user_id),
        "type": ACCESS_TOKEN_TYPE,
        "iat": issued_at,
        "exp": issued_at + timedelta(minutes=settings.access_token_expire_minutes),
    }
    return jwt.encode(
        payload, settings.jwt_secret_key.get_secret_value(), algorithm=settings.jwt_algorithm
    )


def decode_access_token(token: str, settings: Settings) -> TokenPayload:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "iat", "sub"]},
        )
    except jwt.InvalidTokenError as exc:  # includes ExpiredSignatureError
        raise InvalidAccessToken(str(exc)) from exc

    if payload.get("type") != ACCESS_TOKEN_TYPE:
        raise InvalidAccessToken("Unexpected token type")
    try:
        user_id = int(payload["sub"])
    except (TypeError, ValueError) as exc:
        raise InvalidAccessToken("Malformed subject") from exc
    return TokenPayload(user_id=user_id, expires_at=datetime.fromtimestamp(payload["exp"], UTC))


# --- Encryption of third-party tokens at rest ------------------------------


class TokenDecryptionError(Exception):
    """Raised when stored ciphertext cannot be decrypted (e.g. the key was rotated)."""


@lru_cache(maxsize=4)
def _fernet(key: str) -> Fernet:
    return Fernet(key.encode())


def encrypt_secret(plaintext: str, settings: Settings) -> str:
    return _fernet(settings.token_encryption_key.get_secret_value()).encrypt(plaintext.encode()).decode()


def decrypt_secret(ciphertext: str, settings: Settings) -> str:
    try:
        return _fernet(settings.token_encryption_key.get_secret_value()).decrypt(ciphertext.encode()).decode()
    except InvalidToken as exc:
        raise TokenDecryptionError("Stored token could not be decrypted") from exc


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()
