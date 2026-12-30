"""Password hashing, JWTs, token encryption and settings validation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
import pytest
from cryptography.fernet import Fernet
from pydantic import ValidationError

from app.core.config import BACKEND_DIR, Settings
from app.core.security import (
    InvalidAccessToken,
    TokenDecryptionError,
    create_access_token,
    decode_access_token,
    decrypt_secret,
    encrypt_secret,
    hash_password,
    verify_password,
)


class TestPasswordHashing:
    def test_hash_is_argon2id_and_never_the_plaintext(self):
        hashed = hash_password("Sales2026!")
        assert hashed.startswith("$argon2id$")
        assert "Sales2026!" not in hashed

    def test_same_password_gets_a_unique_salt(self):
        assert hash_password("Sales2026!") != hash_password("Sales2026!")

    def test_verify_accepts_correct_and_rejects_wrong_password(self):
        hashed = hash_password("Sales2026!")
        assert verify_password("Sales2026!", hashed)
        assert not verify_password("sales2026!", hashed)  # case matters
        assert not verify_password("Sales2026! ", hashed)  # whitespace is not trimmed


class TestAccessTokens:
    def test_roundtrip_returns_user_id_and_expiry(self, settings):
        now = datetime.now(UTC)
        token = create_access_token(42, settings, now=now)
        payload = decode_access_token(token, settings)
        assert payload.user_id == 42
        expected = now + timedelta(minutes=settings.access_token_expire_minutes)
        assert abs((payload.expires_at - expected).total_seconds()) < 1

    def test_subject_is_encoded_as_string(self, settings):
        token = create_access_token(7, settings)
        raw = jwt.decode(token, settings.jwt_secret_key.get_secret_value(), algorithms=["HS256"])
        assert raw["sub"] == "7"
        assert raw["type"] == "access"

    def test_expired_token_is_rejected(self, settings):
        token = create_access_token(1, settings, now=datetime.now(UTC) - timedelta(days=30))
        with pytest.raises(InvalidAccessToken):
            decode_access_token(token, settings)

    def test_token_signed_with_another_key_is_rejected(self, settings):
        other = settings.model_copy(update={"jwt_secret_key": settings.jwt_secret_key.__class__("y" * 48)})
        token = create_access_token(1, other)
        with pytest.raises(InvalidAccessToken):
            decode_access_token(token, settings)

    def test_tampered_payload_is_rejected(self, settings):
        token = create_access_token(1, settings)
        header, payload, signature = token.split(".")
        forged_payload = jwt.utils.base64url_encode(b'{"sub":"2","type":"access","iat":1,"exp":9999999999}').decode()
        with pytest.raises(InvalidAccessToken):
            decode_access_token(f"{header}.{forged_payload}.{signature}", settings)

    def test_token_missing_required_claims_is_rejected(self, settings):
        token = jwt.encode({"sub": "1"}, settings.jwt_secret_key.get_secret_value(), algorithm="HS256")
        with pytest.raises(InvalidAccessToken):
            decode_access_token(token, settings)

    def test_none_algorithm_is_rejected(self, settings):
        token = jwt.encode(
            {"sub": "1", "type": "access", "iat": 1, "exp": 9999999999}, key=None, algorithm="none"
        )
        with pytest.raises(InvalidAccessToken):
            decode_access_token(token, settings)


class TestTokenEncryption:
    def test_roundtrip_and_ciphertext_hides_plaintext(self, settings):
        ciphertext = encrypt_secret("1//refresh-token", settings)
        assert "refresh-token" not in ciphertext
        assert decrypt_secret(ciphertext, settings) == "1//refresh-token"

    def test_decrypting_with_a_different_key_fails_safely(self, settings):
        ciphertext = encrypt_secret("secret", settings)
        rotated = settings.model_copy(
            update={"token_encryption_key": settings.token_encryption_key.__class__(Fernet.generate_key().decode())}
        )
        with pytest.raises(TokenDecryptionError):
            decrypt_secret(ciphertext, rotated)


class TestSettings:
    base = {
        "_env_file": None,
        "jwt_secret_key": "x" * 48,
        "token_encryption_key": Fernet.generate_key().decode(),
    }

    def test_short_jwt_secret_is_refused(self):
        with pytest.raises(ValidationError, match="at least 32 characters"):
            Settings(**{**self.base, "jwt_secret_key": "too-short"})

    def test_invalid_encryption_key_is_refused(self):
        with pytest.raises(ValidationError, match="Fernet key"):
            Settings(**{**self.base, "token_encryption_key": "not-a-key"})

    def test_secrets_are_required(self, monkeypatch):
        for name in ("JWT_SECRET", "JWT_SECRET_KEY", "TOKEN_ENCRYPTION_KEY"):
            monkeypatch.delenv(name, raising=False)
        with pytest.raises(ValidationError):
            Settings(_env_file=None)

    def test_jwt_secret_is_read_from_either_variable_name(self, monkeypatch):
        """JWT_SECRET is the documented name; JWT_SECRET_KEY (Phases 1-3) still works, and JWT_SECRET wins."""
        monkeypatch.setenv("TOKEN_ENCRYPTION_KEY", self.base["token_encryption_key"])
        monkeypatch.delenv("JWT_SECRET", raising=False)
        monkeypatch.setenv("JWT_SECRET_KEY", "old-name-" + "o" * 40)
        assert Settings(_env_file=None).jwt_secret_key.get_secret_value().startswith("old-name-")
        monkeypatch.setenv("JWT_SECRET", "new-name-" + "n" * 40)
        assert Settings(_env_file=None).jwt_secret_key.get_secret_value().startswith("new-name-")

    def test_ai_provider_must_be_fully_configured(self):
        assert Settings(**self.base).ai_enabled is False  # the default needs nothing
        with pytest.raises(ValidationError, match="AI_MODEL is required"):
            Settings(**self.base, ai_provider="ollama")
        with pytest.raises(ValidationError, match="AI_API_KEY is required"):
            Settings(**self.base, ai_provider="openai", ai_model="some-model")
        with pytest.raises(ValidationError, match="AI_API_KEY is required"):
            Settings(**self.base, ai_provider="huggingface", ai_model="org/model")
        # A local OpenAI-compatible server (its own base URL) may not need a key; Ollama never does.
        assert Settings(**self.base, ai_provider="openai", ai_model="m", ai_base_url="http://localhost:1234/v1").ai_enabled
        assert Settings(**self.base, ai_provider="ollama", ai_model="mistral").ai_enabled
        with pytest.raises(ValidationError):
            Settings(**self.base, ai_provider="skynet", ai_model="m")

    def test_blank_optional_values_mean_unset(self):
        settings = Settings(**self.base, ai_api_key="  ", ai_model="", ai_base_url="", frontend_dist_dir=" ")
        assert (settings.ai_api_key, settings.ai_model, settings.ai_base_url, settings.frontend_dist_dir) == (None,) * 4

    def test_the_ai_key_is_never_shown_in_a_repr(self):
        settings = Settings(**self.base, ai_provider="openai", ai_model="m", ai_api_key="sk-very-secret-value")
        assert "sk-very-secret-value" not in repr(settings) and "sk-very-secret-value" not in str(settings.model_dump())

    def test_production_requires_secure_cookies_and_postgres(self):
        with pytest.raises(ValidationError, match="COOKIE_SECURE"):
            Settings(**self.base, environment="production", database_url="postgresql+psycopg://u:p@db/x")
        with pytest.raises(ValidationError, match="PostgreSQL"):
            Settings(**self.base, environment="production", cookie_secure=True)
        ok = Settings(
            **self.base, environment="production", cookie_secure=True, database_url="postgresql+psycopg://u:p@db/x"
        )
        assert ok.database_url.startswith("postgresql+psycopg://")

    def test_relative_sqlite_path_is_anchored_to_backend_dir(self):
        settings = Settings(**self.base, database_url="sqlite:///./bizlytics.db")
        assert settings.database_url == f"sqlite:///{(BACKEND_DIR / 'bizlytics.db').resolve().as_posix()}"

    def test_cors_origins_are_parsed_from_comma_separated_list(self):
        settings = Settings(**self.base, cors_origins="http://localhost:5173, https://app.example.com/")
        assert settings.cors_origin_list == ["http://localhost:5173", "https://app.example.com"]

    def test_leftover_google_oauth_settings_are_ignored(self, monkeypatch):
        """Google OAuth was removed; an existing .env that still sets its variables keeps working."""
        monkeypatch.setenv("GOOGLE_CLIENT_ID", "id.apps.googleusercontent.com")
        monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "leftover-google-client-secret")
        monkeypatch.setenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/api/google/callback")
        settings = Settings(**self.base)
        assert not any(name.startswith(("google_", "oauth_")) for name in Settings.model_fields)
        assert "leftover-google-client-secret" not in str(settings.model_dump())
