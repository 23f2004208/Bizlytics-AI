"""Phase 4 background synchronisation: what is due, the scheduler pass, a real scheduler thread, recovery."""

from __future__ import annotations

import time
from datetime import timedelta

import pytest
from sqlalchemy import func, select, update

from app import cli
from app.core.database import utcnow
from app.models import (
    Business,
    ConnectionStatus,
    DataImport,
    DataSource,
    DataSourceProvider,
    SalesTransaction,
    SyncRun,
    SyncStatus,
    SyncTrigger,
    User,
)
from app.services import data_source_service, sync_service
from app.services.ml_service import InlineJobRunner, ThreadJobRunner
from app.services.sync_scheduler import SyncScheduler
from tests.conftest import connect_sheet, register
from tests.datasets import bakery_sheet, stationery_sheet, totals

BAKERY = bakery_sheet(days=30)
STATIONERY = stationery_sheet(days=30)
NEW_ROW = ["31/01/2026", "T9001", "Baguette", "Bread", 2, 8.0]
BAKERY_SHEET = "1BakerySheet0001-shared"
STATIONERY_SHEET = "1StationerySheet-shared"


@pytest.fixture
def owner(client):
    return register(client)


def csv_url(key: str) -> str:
    """The address the app reads a shared sheet from."""
    return f"https://docs.google.com/spreadsheets/d/{key}/export?format=csv&gid=0"


def load(client, shared_sheets, key, rows, date_order="auto") -> int:
    """Share ``rows`` by link and add them as a data source (imported at once)."""
    return connect_sheet(client, shared_sheets, key, rows, date_order=date_order)["data_source"]["id"]


@pytest.fixture
def bakery(client, owner, shared_sheets) -> int:
    return load(client, shared_sheets, BAKERY_SHEET, BAKERY, "day_first")


def age(db, source_id: int, *, minutes: float, attempt: bool = False) -> None:
    """Pretend the source was last checked ``minutes`` ago (without counting as the user touching it)."""
    when = utcnow() - timedelta(minutes=minutes)
    db.execute(
        update(DataSource)
        .where(DataSource.id == source_id)
        .values(last_sync_at=when, last_sync_attempt_at=when if attempt else None, updated_at=DataSource.updated_at)
    )
    db.commit()
    db.expire_all()


def due_ids(db, settings) -> list[int]:
    db.expire_all()
    return [source.id for source in sync_service.due_sources(db, settings)]


@pytest.fixture
def scheduler(session_factory, settings):
    refreshed: list[int] = []
    instance = SyncScheduler(
        session_factory=session_factory,
        settings=settings,
        runner=InlineJobRunner(),
        on_changed=refreshed.append,
    )
    instance.refreshed = refreshed  # type: ignore[attr-defined]
    return instance


class TestWhatIsDue:
    def test_a_source_is_due_once_the_interval_has_passed(self, bakery, db, settings):
        settings.sync_interval_minutes = 60
        assert due_ids(db, settings) == []  # imported a moment ago
        age(db, bakery, minutes=59)
        assert due_ids(db, settings) == []
        age(db, bakery, minutes=61)
        assert due_ids(db, settings) == [bakery]

    def test_the_last_attempt_counts_not_only_the_last_success(self, bakery, db, settings):
        age(db, bakery, minutes=600)
        source = db.get(DataSource, bakery)
        source.last_sync_attempt_at = utcnow() - timedelta(minutes=5)  # tried (and perhaps failed) 5 minutes ago
        db.commit()
        assert due_ids(db, settings) == []

    def test_interval_zero_switches_scheduled_sync_off(self, bakery, db, settings):
        age(db, bakery, minutes=10_000)
        settings.sync_interval_minutes = 0
        assert due_ids(db, settings) == []
        assert sync_service.scheduler_active(settings) is False

    def test_sources_that_cannot_be_read_are_left_alone(self, client, owner, bakery, db, settings, shared_sheets):
        # A shared link saved as a data source whose first import never ran (the server stopped in between).
        url = shared_sheets.add("1PendingSheet001-shared", BAKERY)
        pending = data_source_service.create_simple_source(
            db, db.get(Business, owner["business"]["id"]), DataSourceProvider.SHEET_LINK, key="1PendingSheet001-shared",
            name="Pending", sheet_name="Sheet", locale=None, url=url,
        ).id  # fmt: skip
        age(db, bakery, minutes=600)
        assert due_ids(db, settings) == [bakery]  # the never-imported one is not synchronised for the user
        assert pending not in due_ids(db, settings)

        source = db.get(DataSource, bakery)
        source.connection_status = ConnectionStatus.DISCONNECTED
        db.commit()
        assert due_ids(db, settings) == []
        source.connection_status = ConnectionStatus.ERROR  # a failed sync is retried
        db.commit()
        assert due_ids(db, settings) == [bakery]

    def test_disabled_accounts_are_skipped(self, bakery, db, settings):
        age(db, bakery, minutes=600)
        user = db.scalar(select(User))

        user.is_active = False
        db.commit()
        assert due_ids(db, settings) == []
        user.is_active = True
        db.commit()
        assert due_ids(db, settings) == [bakery]

    def test_a_failing_source_is_retried_less_and_less_often(self, bakery, db, settings):
        settings.sync_interval_minutes = 60
        assert [sync_service.backoff_factor(n) for n in (0, 1, 2, 3, 5, 9)] == [1, 2, 4, 8, 24, 24]
        source = db.get(DataSource, bakery)
        source.sync_failures = 3  # wait 8 intervals = 8 hours
        db.commit()
        age(db, bakery, minutes=7 * 60, attempt=True)
        assert due_ids(db, settings) == []
        age(db, bakery, minutes=8 * 60 + 1, attempt=True)
        assert due_ids(db, settings) == [bakery]

    def test_a_sync_in_progress_is_not_started_again_unless_it_was_abandoned(self, bakery, db, settings):
        age(db, bakery, minutes=600)
        source = db.get(DataSource, bakery)
        source.sync_status = SyncStatus.SYNCING
        source.last_sync_attempt_at = utcnow() - timedelta(minutes=61)
        settings.sync_stale_after_seconds = 2 * 60 * 60
        db.commit()
        assert due_ids(db, settings) == []  # another worker is on it
        settings.sync_stale_after_seconds = 60
        assert due_ids(db, settings) == [bakery]  # that worker is long gone

    def test_the_longest_waiting_come_first(self, client, bakery, owner, shared_sheets, db, settings):
        second = load(client, shared_sheets, STATIONERY_SHEET, STATIONERY)
        age(db, bakery, minutes=120)
        age(db, second, minutes=300)
        assert due_ids(db, settings) == [second, bakery]


class TestSchedulerPass:
    def test_due_sources_are_synchronised_and_the_rest_left_alone(self, client, bakery, owner, shared_sheets, db, scheduler):
        other = load(client, shared_sheets, STATIONERY_SHEET, STATIONERY)
        age(db, bakery, minutes=600)
        shared_sheets.values[(BAKERY_SHEET, 0)] = [*BAKERY, NEW_ROW]
        shared_sheets.requests.clear()

        assert scheduler.run_once() == 1
        db.expire_all()
        run = db.scalar(select(SyncRun))
        assert (run.data_source_id, run.trigger, run.status) == (bakery, SyncTrigger.SCHEDULED, SyncStatus.SUCCESS)
        assert (run.changed, run.new_rows) == (True, 1)
        assert shared_sheets.requests == [csv_url(BAKERY_SHEET)]  # only the due sheet was read
        assert scheduler.refreshed == [bakery]  # the analytics refresh was queued for the changed dataset
        assert db.get(DataSource, other).sync_status == SyncStatus.CONNECTED

        expected = totals([*BAKERY, NEW_ROW], amount=5)
        summary = client.get("/api/dashboard/summary", params={"data_source_id": bakery}).json()
        assert summary["metrics"]["total_revenue"]["value"] == expected["revenue"]

        assert scheduler.run_once() == 0  # just synchronised: not due again
        assert db.scalar(select(func.count(SyncRun.id))) == 1

    def test_an_unchanged_sheet_costs_one_read_and_no_writes(self, bakery, db, scheduler, shared_sheets):
        age(db, bakery, minutes=600)
        shared_sheets.requests.clear()
        assert scheduler.run_once() == 1
        db.expire_all()
        run = db.scalar(select(SyncRun))
        assert (run.status, run.changed, run.data_import_id) == (SyncStatus.SUCCESS, False, None)
        assert shared_sheets.requests == [csv_url(BAKERY_SHEET)]
        assert db.scalar(select(func.count(DataImport.id))) == 1
        assert scheduler.refreshed == []

    def test_a_scheduled_sync_does_not_change_which_sheet_the_dashboard_shows(
        self, client, bakery, owner, shared_sheets, db, scheduler
    ):
        """The user was last working with the stationery sheet; a background sync of the bakery must not take over."""
        stationery = load(client, shared_sheets, STATIONERY_SHEET, STATIONERY)
        assert client.get("/api/dashboard/summary").json()["dataset"]["data_source_id"] == stationery

        age(db, bakery, minutes=600)
        touched = db.get(DataSource, bakery).updated_at
        shared_sheets.values[(BAKERY_SHEET, 0)] = [*BAKERY, NEW_ROW]
        assert scheduler.run_once() == 1
        db.expire_all()
        assert db.get(DataSource, bakery).updated_at == touched
        assert client.get("/api/dashboard/summary").json()["dataset"]["data_source_id"] == stationery
        assert client.get("/api/auth/me").json()["onboarding"]["latest_data_source_id"] == stationery

        # A manual sync is the user working with that sheet, so it does become the default.
        assert client.post(f"/api/data-sources/{bakery}/sync").status_code == 202
        assert client.get("/api/dashboard/summary").json()["dataset"]["data_source_id"] == bakery

    def test_a_failure_is_recorded_backed_off_and_recovered_from(self, bakery, db, scheduler, shared_sheets, settings):
        settings.sync_interval_minutes = 60
        age(db, bakery, minutes=61)
        shared_sheets.status[BAKERY_SHEET] = 403  # the owner stopped sharing the sheet
        assert scheduler.run_once() == 1
        db.expire_all()
        source = db.get(DataSource, bakery)
        assert (source.sync_status, source.sync_failures, source.connection_status) == (
            SyncStatus.FAILED, 1, ConnectionStatus.ERROR
        )  # fmt: skip
        assert source.last_error.startswith("The sheet is no longer shared with 'Anyone with the link'.")
        assert db.scalar(select(func.count(SalesTransaction.id))) == len(BAKERY) - 1  # the data is still there

        # One failure: the next attempt waits two intervals, not one.
        source.last_sync_attempt_at = utcnow() - timedelta(minutes=61)
        db.commit()
        assert scheduler.run_once() == 0
        source.last_sync_attempt_at = utcnow() - timedelta(minutes=121)
        db.commit()

        del shared_sheets.status[BAKERY_SHEET]  # shared again
        assert scheduler.run_once() == 1
        db.expire_all()
        source = db.get(DataSource, bakery)
        assert (source.sync_status, source.sync_failures, source.connection_status, source.last_error) == (
            SyncStatus.SUCCESS, 0, ConnectionStatus.CONNECTED, None
        )  # fmt: skip
        assert [run.status for run in db.scalars(select(SyncRun).order_by(SyncRun.id))] == [
            SyncStatus.FAILED, SyncStatus.SUCCESS
        ]  # fmt: skip

    def test_each_tenants_sync_reads_its_own_sheet(self, client, make_client, bakery, shared_sheets, db, scheduler):
        bob = make_client()
        bob_session = register(bob, email="bob@example.com", business_name="Bob's Stationery")
        bob_source = load(bob, shared_sheets, STATIONERY_SHEET, STATIONERY)
        age(db, bakery, minutes=600)
        age(db, bob_source, minutes=600)
        shared_sheets.requests.clear()

        assert scheduler.run_once() == 2
        assert sorted(shared_sheets.requests) == sorted([csv_url(BAKERY_SHEET), csv_url(STATIONERY_SHEET)])
        runs = {run.data_source_id: run.business_id for run in db.scalars(select(SyncRun))}
        assert runs == {bakery: db.get(DataSource, bakery).business_id, bob_source: bob_session["business"]["id"]}
        assert db.get(DataSource, bakery).business_id != bob_session["business"]["id"]


class TestRealBackgroundThread:
    def test_the_scheduler_thread_synchronises_due_sources_until_stopped(self, bakery, db, session_factory, settings, shared_sheets):
        age(db, bakery, minutes=600)
        shared_sheets.values[(BAKERY_SHEET, 0)] = [*BAKERY, NEW_ROW]
        scheduler = SyncScheduler(
            session_factory=session_factory,
            settings=settings,
            runner=ThreadJobRunner(1, name="test-sync"),  # a real worker pool, as in production
            tick_seconds=0.05,
        )
        scheduler.start()
        try:
            assert scheduler.running
            deadline = time.monotonic() + 20
            status = None
            while time.monotonic() < deadline and status != SyncStatus.SUCCESS:
                time.sleep(0.05)
                with session_factory() as session:
                    status = session.scalar(select(SyncRun.status))
            assert status == SyncStatus.SUCCESS
        finally:
            scheduler.stop()
        assert not scheduler.running
        with session_factory() as session:
            assert session.scalar(select(func.count(SyncRun.id))) == 1  # later ticks found nothing due
            assert session.scalar(select(func.count(SalesTransaction.id))) == len(BAKERY)

    def test_the_test_application_does_not_start_a_scheduler(self, client, app):
        assert client.get("/api/health").status_code == 200
        assert app.state.sync_scheduler is None


class TestCommandLine:
    def test_sync_due_runs_one_pass_and_reports_it(self, bakery, db, session_factory, settings, shared_sheets, monkeypatch, capsys):
        import app.core.config as config
        import app.core.database as database

        monkeypatch.setattr(config, "get_settings", lambda: settings)
        monkeypatch.setattr(database, "get_session_factory", lambda: session_factory)
        age(db, bakery, minutes=600)
        shared_sheets.requests.clear()

        assert cli.main(["sync-due"]) == 0
        assert "Synchronised 1 data source(s)" in capsys.readouterr().out
        assert shared_sheets.requests == [csv_url(BAKERY_SHEET)]
        db.expire_all()
        assert db.scalar(select(SyncRun)).trigger == SyncTrigger.SCHEDULED

        settings.sync_interval_minutes = 0
        assert cli.main(["sync-due"]) == 0
        assert "switched off" in capsys.readouterr().out
