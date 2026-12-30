"""The Alembic migration produces exactly the schema the models describe."""

from __future__ import annotations

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect

import app.models  # noqa: F401
from app.core.config import BACKEND_DIR
from app.core.database import Base
from tests.conftest import TEST_DATABASE_URL


def alembic_config(database_url: str) -> Config:
    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    config.attributes["database_url"] = database_url
    config.attributes["configure_logger"] = False
    return config


def test_phase1_database_upgrades_in_place(tmp_path):
    """A database created by Phase 1 (revision 0001) upgrades to the current schema with its data intact."""
    url = f"sqlite:///{(tmp_path / 'phase1.db').as_posix()}"
    config = alembic_config(url)
    command.upgrade(config, "0001")
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO users (id, full_name, email, password_hash, role, is_active, created_at, updated_at) "
                "VALUES (1, 'Olivia', 'o@example.com', 'x', 'USER', 1, '2026-01-01', '2026-01-01')"
            )
        command.upgrade(config, "head")
        with engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT email FROM users").scalar() == "o@example.com"
            context = MigrationContext.configure(connection, opts={"compare_type": True})
            assert compare_metadata(context, Base.metadata) == []
    finally:
        engine.dispose()


@pytest.mark.skipif(TEST_DATABASE_URL is None, reason="set TEST_DATABASE_URL to check the migrations on PostgreSQL")
def test_migrations_on_the_configured_server_database():
    """The same migrations on the production database engine: schema equals the models, downgrade is clean."""
    config = alembic_config(TEST_DATABASE_URL)
    engine = create_engine(TEST_DATABASE_URL)
    try:
        command.upgrade(config, "head")
        with engine.connect() as connection:
            context = MigrationContext.configure(connection, opts={"compare_type": True})
            assert compare_metadata(context, Base.metadata) == []
        command.downgrade(config, "base")
        assert set(inspect(engine).get_table_names()) == {"alembic_version"}
    finally:
        Base.metadata.drop_all(engine)
        with engine.begin() as connection:
            connection.exec_driver_sql("DROP TABLE IF EXISTS alembic_version")
        engine.dispose()


def test_phase3_database_upgrades_in_place(tmp_path):
    """A Phase 3 database gains sync state without losing its data sources."""
    url = f"sqlite:///{(tmp_path / 'phase3.db').as_posix()}"
    config = alembic_config(url)
    command.upgrade(config, "0003")
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO users (id, full_name, email, password_hash, role, is_active, created_at, updated_at) "
                "VALUES (1, 'Olivia', 'o@example.com', 'x', 'USER', 1, '2026-01-01', '2026-01-01')"
            )
            connection.exec_driver_sql(
                "INSERT INTO businesses (id, user_id, business_name, created_at, updated_at) "
                "VALUES (1, 1, 'Bakery', '2026-01-01', '2026-01-01')"
            )
            connection.exec_driver_sql(
                "INSERT INTO data_sources (id, business_id, provider, spreadsheet_id, spreadsheet_name, sheet_id, "
                "sheet_name, connection_status, created_at, updated_at) VALUES (1, 1, 'GOOGLE_SHEETS', "
                "'1BakerySheet0001', 'Sales', 0, 'Sheet1', 'CONNECTED', '2026-01-01', '2026-01-01')"
            )
        command.upgrade(config, "head")
        with engine.connect() as connection:
            row = connection.exec_driver_sql(
                "SELECT spreadsheet_name, sync_status, sync_failures, last_sync_attempt_at, provider FROM data_sources"
            ).one()
            # Read through a Google account then; Google OAuth was removed in 0006, so it is kept as an upload.
            assert tuple(row) == ("Sales", "CONNECTED", 0, None, "FILE_UPLOAD")
            context = MigrationContext.configure(connection, opts={"compare_type": True})
            assert compare_metadata(context, Base.metadata) == []
    finally:
        engine.dispose()


def test_removing_google_oauth_keeps_the_data_and_drops_the_tokens(tmp_path):
    """0006: Google connections and OAuth states go; a Google-account source and its import stay, as an upload."""
    url = f"sqlite:///{(tmp_path / 'phase5.db').as_posix()}"
    config = alembic_config(url)
    command.upgrade(config, "0005")
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            for sql in (
                "INSERT INTO users (id, full_name, email, password_hash, role, is_active, created_at, updated_at) "
                "VALUES (1, 'Olivia', 'o@example.com', 'x', 'USER', 1, '2026-01-01', '2026-01-01')",
                "INSERT INTO businesses (id, user_id, business_name, created_at, updated_at) "
                "VALUES (1, 1, 'Bakery', '2026-01-01', '2026-01-01')",
                "INSERT INTO google_connections (id, user_id, encrypted_refresh_token, granted_scopes, status, "
                "created_at, updated_at) VALUES (1, 1, 'token', 'scopes', 'ACTIVE', '2026-01-01', '2026-01-01')",
                "INSERT INTO oauth_states (id, state_hash, user_id, code_verifier, expires_at, created_at) "
                "VALUES (1, 'hash', 1, 'verifier', '2026-01-01', '2026-01-01')",
                "INSERT INTO data_sources (id, business_id, provider, spreadsheet_id, spreadsheet_name, sheet_id, "
                "sheet_name, connection_status, sync_status, sync_failures, created_at, updated_at) VALUES "
                "(1, 1, 'GOOGLE_SHEETS', '1BakerySheet0001', 'Sales', 0, 'Sheet1', 'CONNECTED', 'SUCCESS', 0, "
                "'2026-01-01', '2026-01-01')",
                "INSERT INTO data_sources (id, business_id, provider, spreadsheet_id, spreadsheet_name, sheet_id, "
                "sheet_name, connection_status, sync_status, sync_failures, source_url, created_at, updated_at) VALUES "
                "(2, 1, 'SHEET_LINK', '1SharedSheet000000000001', 'Shared', 0, 'Sheet', 'CONNECTED', 'SUCCESS', 0, "
                "'https://docs.google.com/spreadsheets/d/1SharedSheet000000000001/edit', '2026-01-01', '2026-01-01')",
                "INSERT INTO data_imports (id, data_source_id, status, row_count, started_at) "
                "VALUES (1, 1, 'SUCCEEDED', 6, '2026-01-01')",
            ):
                connection.exec_driver_sql(sql)
        command.upgrade(config, "head")
        assert {"google_connections", "oauth_states"}.isdisjoint(inspect(engine).get_table_names())
        with engine.connect() as connection:
            providers = connection.exec_driver_sql("SELECT id, provider FROM data_sources ORDER BY id").all()
            assert [tuple(row) for row in providers] == [(1, "FILE_UPLOAD"), (2, "SHEET_LINK")]
            assert connection.exec_driver_sql("SELECT data_source_id, row_count FROM data_imports").one() == (1, 6)
            context = MigrationContext.configure(connection, opts={"compare_type": True})
            assert compare_metadata(context, Base.metadata) == []
        with pytest.raises(Exception, match="CHECK constraint failed"), engine.begin() as connection:
            connection.exec_driver_sql("UPDATE data_sources SET provider = 'GOOGLE_SHEETS' WHERE id = 2")

        command.downgrade(config, "0005")
        assert {"google_connections", "oauth_states"} <= set(inspect(engine).get_table_names())
    finally:
        engine.dispose()


def test_upgrade_matches_models_and_downgrade_cleans_up(tmp_path):
    url = f"sqlite:///{(tmp_path / 'migrated.db').as_posix()}"
    config = alembic_config(url)

    command.upgrade(config, "head")
    engine = create_engine(url)
    try:
        with engine.connect() as connection:
            context = MigrationContext.configure(connection, opts={"compare_type": True})
            assert compare_metadata(context, Base.metadata) == []
        assert set(inspect(engine).get_table_names()) == {
            "alembic_version",
            "users",
            "businesses",
            "data_sources",
            "data_imports",
            "raw_data_rows",
            # Phase 2
            "products",
            "customers",
            "sales_transactions",
            "quarantined_rows",
            "dataset_profiles",
            "data_quality_reports",
            # Phase 3
            "ml_results",
            # Phase 4
            "sync_runs",
            "ai_insight_sets",
        }

        command.downgrade(config, "base")
        assert set(inspect(engine).get_table_names()) == {"alembic_version"}
    finally:
        engine.dispose()
