"""Application configuration.

All secrets and environment-specific values come from environment variables
(optionally loaded from a ``.env`` file at the project root or in ``backend/``).
Nothing secret is hardcoded here: required secrets have no default, so the app
refuses to start without them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from cryptography.fernet import Fernet
from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent

AIProviderName = Literal["none", "ollama", "openai", "huggingface"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Later files override earlier ones; real environment variables override both.
        env_file=(PROJECT_ROOT / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        # Lets code and tests pass ``jwt_secret_key=...`` although the variable is JWT_SECRET.
        populate_by_name=True,
    )

    app_name: str = "Bizlytics AI"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # --- Database -----------------------------------------------------------
    # SQLite for local development; any SQLAlchemy URL works, e.g.
    # postgresql+psycopg://user:password@localhost:5432/bizlytics
    database_url: str = "sqlite:///./bizlytics.db"

    # --- Authentication -----------------------------------------------------
    # JWT_SECRET; the Phase 1-3 name JWT_SECRET_KEY is still read so existing .env files keep working.
    jwt_secret_key: SecretStr = Field(validation_alias=AliasChoices("jwt_secret", "jwt_secret_key"))
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    access_token_expire_minutes: int = Field(default=480, ge=5, le=60 * 24 * 7)
    auth_cookie_name: str = "bizlytics_session"
    cookie_secure: bool = False
    cookie_domain: str | None = None

    # --- Frontend / CORS ----------------------------------------------------
    frontend_url: str = "http://localhost:5173"
    # Comma-separated list of allowed browser origins.
    cors_origins: str = "http://localhost:5173"

    # --- Encryption at rest -------------------------------------------------
    # Fernet key used by app.core.security.encrypt_secret / decrypt_secret.
    token_encryption_key: SecretStr

    # --- Ingestion ----------------------------------------------------------
    import_max_rows: int = Field(default=50_000, ge=1)
    import_max_columns: int = Field(default=200, ge=1)
    preview_row_limit: int = Field(default=20, ge=1, le=200)

    # --- ML analytics ---------------------------------------------------------
    # Background threads that train models; requests never wait for training.
    ml_max_workers: int = Field(default=2, ge=1, le=8)
    # A job still "running" after this long was interrupted (e.g. a restart) and may be re-run.
    ml_job_timeout_seconds: int = Field(default=900, ge=30)

    # --- AI insights ----------------------------------------------------------
    # none: insights are written by the built-in rule-based summariser (no language model).
    # ollama: a local Ollama server. openai: any OpenAI-compatible chat-completions API.
    # huggingface: Hugging Face Inference Providers.
    ai_provider: AIProviderName = "none"
    ai_api_key: SecretStr | None = None
    ai_model: str | None = None
    # Overrides the provider's default endpoint (a remote Ollama, or another OpenAI-compatible server).
    ai_base_url: str | None = None
    ai_timeout_seconds: int = Field(default=120, ge=5, le=900)
    # Ollama only: prompt + answer must fit in this many tokens (Ollama truncates silently otherwise).
    ai_context_tokens: int = Field(default=8192, ge=2048, le=131072)

    # --- Background synchronisation ---------------------------------------------
    # How often each connected sheet is re-read. 0 turns scheduled sync off (manual sync still works).
    sync_interval_minutes: int = Field(default=60, ge=0, le=7 * 24 * 60)
    # Set false on all but one process when running several API workers (or run the scheduler separately).
    sync_scheduler_enabled: bool = True
    sync_max_workers: int = Field(default=2, ge=1, le=8)
    # A sync still "syncing" after this long was interrupted (e.g. a restart) and may be started again.
    sync_stale_after_seconds: int = Field(default=900, ge=60)

    # --- Rate limiting (per process, in memory) -----------------------------------
    rate_limit_enabled: bool = True
    # Sign-in and sign-up attempts per client address per minute.
    rate_limit_auth_per_minute: int = Field(default=10, ge=1)
    # Ask Bizlytics questions / insight refreshes per user per minute.
    rate_limit_ai_per_minute: int = Field(default=20, ge=1)
    # Manual syncs and imports per user per minute.
    rate_limit_sync_per_minute: int = Field(default=10, ge=1)

    # --- Serving the built frontend (single-origin deployments) --------------------
    # Path to frontend/dist. When set, the API also serves the web app, so no CORS is involved.
    frontend_dist_dir: str | None = None

    @field_validator("jwt_secret_key")
    @classmethod
    def _jwt_secret_strength(cls, value: SecretStr) -> SecretStr:
        # PyJWT warns (InsecureKeyLengthWarning) for HMAC keys shorter than 32 bytes.
        if len(value.get_secret_value()) < 32:
            raise ValueError("JWT_SECRET must be at least 32 characters long.")
        return value

    @field_validator("ai_api_key", "ai_model", "ai_base_url", "frontend_dist_dir", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        # `AI_MODEL=` in a .env file means "not set", not an empty model name.
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("token_encryption_key")
    @classmethod
    def _valid_fernet_key(cls, value: SecretStr) -> SecretStr:
        try:
            Fernet(value.get_secret_value().encode())
        except (ValueError, TypeError) as exc:
            raise ValueError(
                "TOKEN_ENCRYPTION_KEY must be a Fernet key (32 url-safe base64-encoded bytes). "
                "Generate one with: python -m app.cli generate-secrets"
            ) from exc
        return value

    @field_validator("database_url")
    @classmethod
    def _anchor_relative_sqlite_path(cls, value: str) -> str:
        # A relative SQLite path would otherwise depend on the current working
        # directory, silently creating separate databases for the API and Alembic.
        url = make_url(value)
        if url.get_backend_name() == "sqlite" and url.database and url.database != ":memory:":
            path = Path(url.database)
            if not path.is_absolute():
                # Built by hand: URL.render_as_string() would percent-encode
                # Windows paths ("C:\..." -> "C%3A%5C...").
                driver = url.drivername
                query = value.partition("?")[2]
                anchored = f"{driver}:///{(BACKEND_DIR / path).resolve().as_posix()}"
                return f"{anchored}?{query}" if query else anchored
        return value

    @model_validator(mode="after")
    def _production_safety(self) -> Settings:
        if self.environment == "production":
            if not self.cookie_secure:
                raise ValueError("COOKIE_SECURE must be true in production.")
            if make_url(self.database_url).get_backend_name() == "sqlite":
                raise ValueError("Use PostgreSQL (DATABASE_URL) in production, not SQLite.")
        return self

    @model_validator(mode="after")
    def _ai_provider_is_complete(self) -> Settings:
        # Fail at start-up, not on the first insight: a half-configured provider is an operator mistake.
        if self.ai_provider == "none":
            return self
        if not self.ai_model:
            raise ValueError(f"AI_MODEL is required when AI_PROVIDER={self.ai_provider}.")
        needs_key = self.ai_provider == "huggingface" or (self.ai_provider == "openai" and not self.ai_base_url)
        if needs_key and self.ai_api_key is None:
            raise ValueError(f"AI_API_KEY is required when AI_PROVIDER={self.ai_provider}.")
        return self

    @property
    def ai_enabled(self) -> bool:
        return self.ai_provider != "none"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip().rstrip("/") for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # required values come from the environment
