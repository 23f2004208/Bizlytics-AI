"""Alembic environment for Bizlytics AI.

The database URL comes from the application settings (DATABASE_URL), not from
alembic.ini, so migrations always target the same database as the API. Tests may
override it with ``config.attributes["database_url"]``.
"""

from logging.config import fileConfig
from typing import Any

from sqlalchemy import create_engine, pool

from alembic import context

import app.models  # noqa: F401  (registers every model on Base.metadata)
from app.core.database import Base, UTCDateTime

config = context.config

if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _database_url() -> str:
    override = config.attributes.get("database_url")
    if override:
        return override
    from app.core.config import get_settings

    return get_settings().database_url


def _render_item(type_: str, obj: Any, autogen_context: Any) -> str | bool:
    # Migrations should not import application types; UTCDateTime is a plain
    # timezone-aware DateTime at the database level.
    if type_ == "type" and isinstance(obj, UTCDateTime):
        return "sa.DateTime(timezone=True)"
    return False


def _configure_kwargs(url: str) -> dict[str, Any]:
    return {
        "target_metadata": target_metadata,
        "render_item": _render_item,
        "compare_type": True,
        # SQLite can't ALTER most things in place; batch mode recreates tables.
        "render_as_batch": url.startswith("sqlite"),
    }


def run_migrations_offline() -> None:
    url = _database_url()
    context.configure(
        url=url,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        **_configure_kwargs(url),
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    url = _database_url()
    # A plain engine (no app event listeners): SQLite foreign-key enforcement stays
    # off during migrations, which batch-mode table rebuilds require.
    connectable = create_engine(url, poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, **_configure_kwargs(url))
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
