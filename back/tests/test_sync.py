"""Phase 4 synchronisation: change detection, manual sync, failures and recovery, what is recalculated."""

from __future__ import annotations

import threading
from datetime import timedelta

import pytest
from sqlalchemy import func, select

from app.core.database import utcnow
from app.models import (
    AIInsightSet,
    Business,
    ConnectionStatus,
    DataImport,
    DataSource,
    DataSourceProvider,
    MLResult,
    Product,
    SalesTransaction,
    SyncRun,
    SyncStatus,
    SyncTrigger,
)
from app.services import data_source_service, forecasting_service, ingestion_service, simple_sources, sync_service
from app.services.sync_service import RowChanges, SyncInProgressError, diff_rows, row_key
from tests.conftest import connect_sheet, register
from tests.datasets import BAKERY_HEADERS, bakery_sheet, totals

SHEET = "1BakerySheet0001-shared"
BAKERY = bakery_sheet()  # 45 days; the last sale date is 14/02/2026
NEW_ROWS = [
    ["15/02/2026", "T9001", "Baguette", "Bread", 2, 8.0],
    ["15/02/2026", "T9001", "Latte", "Beverages", 1, 4.25],
    ["16/02/2026", "T9002", "Croissant", "Pastry", 4, 13.0],
]
# What a sync says when the sheet can no longer be opened by link.
NOT_SHARED = (
    "The sheet is no longer shared with 'Anyone with the link'. In Google Sheets, click Share and set "
    "General access to 'Anyone with the link' (Viewer)."
)


@pytest.fixture
def owner(client):
    return register(client)


def csv_url(key: str = SHEET) -> str:
    """The address the app reads a shared sheet from."""
    return f"https://docs.google.com/spreadsheets/d/{key}/export?format=csv&gid=0"


def load(client, shared_sheets, key, rows, date_order="day_first") -> int:
    """Share ``rows`` by link and add them as a data source (imported at once)."""
    return connect_sheet(client, shared_sheets, key, rows, name="Bakery Sales", date_order=date_order)["data_source"]["id"]


@pytest.fixture
def bakery(client, owner, shared_sheets) -> int:
    return load(client, shared_sheets, SHEET, BAKERY)


def set_sheet(shared_sheets, rows, key=SHEET) -> None:
    shared_sheets.values[(key, 0)] = rows


def sync(client, source_id: int) -> dict:
    response = client.post(f"/api/data-sources/{source_id}/sync")
    assert response.status_code == 202, response.text
    return response.json()


class TestRowDiff:
    OLD = [(2, ["a", 1]), (3, ["b", 2]), (4, ["c", 3]), (5, ["d", 4])]

    def test_identical_snapshots_have_no_changes(self):
        assert diff_rows(self.OLD, list(self.OLD)) == RowChanges() and not RowChanges().any

    def test_appended_rows_are_new(self):
        assert diff_rows(self.OLD, [*self.OLD, (6, ["e", 5]), (7, ["f", 6])]) == RowChanges(new=2)

    def test_a_cell_edited_in_place_is_an_update(self):
        new = [(2, ["a", 1]), (3, ["b", 20]), (4, ["c", 3]), (5, ["d", 4])]
        assert diff_rows(self.OLD, new) == RowChanges(updated=1)

    def test_a_deleted_row_is_removed_and_the_rows_that_moved_up_are_unchanged(self):
        new = [(2, ["a", 1]), (3, ["c", 3]), (4, ["d", 4])]
        assert diff_rows(self.OLD, new) == RowChanges(removed=1)

    def test_a_row_inserted_at_the_top_is_one_new_row_not_a_whole_new_sheet(self):
        new = [(2, ["z", 0]), (3, ["a", 1]), (4, ["b", 2]), (5, ["c", 3]), (6, ["d", 4])]
        assert diff_rows(self.OLD, new) == RowChanges(new=1)

    def test_sorting_the_sheet_changes_nothing(self):
        assert diff_rows(self.OLD, [(2, ["d", 4]), (3, ["c", 3]), (4, ["b", 2]), (5, ["a", 1])]) == RowChanges()

    def test_duplicate_rows_are_counted_one_by_one(self):
        old = [(2, ["a", 1]), (3, ["a", 1]), (4, ["b", 2])]
        assert diff_rows(old, [(2, ["a", 1]), (3, ["b", 2])]) == RowChanges(removed=1)
        assert diff_rows(old, [*old, (5, ["a", 1])]) == RowChanges(new=1)

    def test_everything_at_once(self):
        new = [(2, ["a", 1]), (3, ["b", 99]), (4, ["d", 4]), (5, ["e", 5]), (6, ["f", 6])]
        # "b" was edited in place, "c" was deleted (so "d" only moved up), and "e" and "f" were added.
        assert diff_rows(self.OLD, new) == RowChanges(new=2, updated=1, removed=1)

    def test_cells_compare_by_value_not_by_how_they_were_stored(self):
        assert row_key([78, "x", None, None]) == row_key([78.0, "x"])  # int vs float, trailing blanks
        assert row_key([78]) != row_key(["78"])  # a number is not the same cell as text
        assert row_key([True]) != row_key([1])
        assert row_key([None, "x"]) != row_key(["x"])  # a leading blank is a different column


class TestSyncState:
    def test_a_freshly_imported_source_is_connected_and_has_no_runs(self, client, bakery, settings):
        body = client.get(f"/api/data-sources/{bakery}/sync").json()
        assert (body["status"], body["latest"], body["history"]) == ("CONNECTED", None, [])
        assert body["connection_status"] == "CONNECTED" and body["consecutive_failures"] == 0
        assert body["auto_sync"] == {"enabled": True, "interval_minutes": settings.sync_interval_minutes}
        assert client.get(f"/api/data-sources/{bakery}").json()["sync_status"] == "CONNECTED"

    def test_auto_sync_is_reported_off_when_it_is_off(self, client, bakery, settings):
        settings.sync_interval_minutes = 0
        assert client.get(f"/api/data-sources/{bakery}/sync").json()["auto_sync"]["enabled"] is False

    def test_history_lists_the_most_recent_runs_first(self, client, bakery, shared_sheets):
        sync(client, bakery)
        set_sheet(shared_sheets, [*BAKERY, NEW_ROWS[0]])
        body = sync(client, bakery)
        assert [run["changed"] for run in body["history"]] == [True, False]
        assert body["latest"] == body["history"][0] and body["latest"]["trigger"] == "MANUAL"


class TestManualSync:
    def test_an_unchanged_sheet_rewrites_nothing(self, client, bakery, shared_sheets, db):
        before = client.get(f"/api/data-sources/{bakery}").json()
        max_id = db.scalar(select(func.max(SalesTransaction.id)))
        shared_sheets.requests.clear()

        body = sync(client, bakery)
        run = body["latest"]
        assert (body["status"], run["status"], run["changed"]) == ("SUCCESS", "SUCCESS", False)
        assert (run["rows_total"], run["new_rows"], run["updated_rows"], run["removed_rows"]) == (len(BAKERY) - 1, 0, 0, 0)
        assert (run["duplicate_rows"], run["failed_rows"], run["error_message"]) == (0, 0, None)
        assert run["duration_ms"] >= 0 and run["completed_at"] >= run["started_at"]

        # One read of the sheet, and nothing written: no new import, the same sales rows.
        assert shared_sheets.requests == [csv_url()]
        assert db.scalar(select(func.count(DataImport.id))) == 1
        assert db.scalar(select(func.max(SalesTransaction.id))) == max_id
        after = client.get(f"/api/data-sources/{bakery}").json()
        assert after["latest_import"]["id"] == before["latest_import"]["id"]
        assert after["last_sync_at"] > before["last_sync_at"]  # "last sync" is when the sheet was last checked
        assert after["sync_status"] == "SUCCESS"

    def test_new_rows_are_found_stored_and_counted(self, client, bakery, shared_sheets, db):
        duplicate = list(BAKERY[5])  # an exact copy of an existing row
        invalid = ["not a date", "T9003", "Baguette", "Bread", 1, 4.0]
        set_sheet(shared_sheets, [*BAKERY, *NEW_ROWS, duplicate, invalid])

        run = sync(client, bakery)["latest"]
        assert (run["status"], run["changed"]) == ("SUCCESS", True)
        assert (run["new_rows"], run["updated_rows"], run["removed_rows"]) == (5, 0, 0)
        assert (run["duplicate_rows"], run["failed_rows"]) == (1, 1)
        assert run["rows_total"] == len(BAKERY) - 1 + 5

        expected = totals([*BAKERY, *NEW_ROWS], amount=5, transaction=1)
        summary = client.get("/api/dashboard/summary").json()
        assert summary["metrics"]["total_revenue"]["value"] == expected["revenue"]
        assert summary["metrics"]["total_transactions"]["value"] == expected["transactions"]
        assert summary["date_range"]["end"] == "2026-02-16"
        assert db.scalar(select(func.count(SalesTransaction.id))) == expected["records"]
        assert db.scalar(select(func.count(DataImport.id))) == 2

    def test_edited_and_deleted_rows_are_told_apart(self, client, bakery, shared_sheets):
        rows = [list(row) for row in BAKERY]
        rows[10][5] = round(rows[10][5] + 100.0, 2)  # a corrected amount
        del rows[20]
        set_sheet(shared_sheets, rows)
        run = sync(client, bakery)["latest"]
        assert (run["new_rows"], run["updated_rows"], run["removed_rows"], run["changed"]) == (0, 1, 1, True)
        expected = totals(rows, amount=5)
        assert client.get("/api/dashboard/summary").json()["metrics"]["total_revenue"]["value"] == expected["revenue"]

    def test_a_renamed_header_is_a_change_even_when_no_row_differs(self, client, bakery, shared_sheets):
        set_sheet(shared_sheets, [[*BAKERY_HEADERS[:5], "Total"], *BAKERY[1:]])
        run = sync(client, bakery)["latest"]
        assert (run["changed"], run["new_rows"], run["updated_rows"]) == (True, 0, 0)

    def test_a_source_that_was_never_imported_is_imported_by_its_first_sync(self, client, owner, shared_sheets, db):
        # A shared link saved as a data source whose first import never ran (the server stopped in between).
        url = shared_sheets.add(SHEET, BAKERY)
        source = data_source_service.create_simple_source(
            db, db.get(Business, owner["business"]["id"]), DataSourceProvider.SHEET_LINK, key=SHEET,
            name="Bakery Sales", sheet_name="Sheet", locale=simple_sources.DATE_ORDER_LOCALES["day_first"], url=url,
        )  # fmt: skip
        assert client.get(f"/api/data-sources/{source.id}").json()["connection_status"] == "PENDING"
        run = sync(client, source.id)["latest"]
        assert (run["changed"], run["new_rows"]) == (True, len(BAKERY) - 1)
        assert client.get(f"/api/data-sources/{source.id}").json()["connection_status"] == "CONNECTED"
        assert client.get("/api/dashboard/summary").status_code == 200

    def test_only_the_last_fifty_runs_are_kept(self, client, bakery, db, session_factory, settings):
        source = db.get(DataSource, bakery)
        for _ in range(sync_service.HISTORY_KEPT + 3):
            run = sync_service.start_sync(db, source, SyncTrigger.MANUAL, settings)
            sync_service.execute_sync(session_factory, run.id, settings)
        assert db.scalar(select(func.count(SyncRun.id))) == sync_service.HISTORY_KEPT
        assert len(client.get(f"/api/data-sources/{bakery}/sync").json()["history"]) == sync_service.HISTORY_SHOWN


class TestConcurrency:
    def test_a_running_sync_blocks_a_second_one(self, client, bakery, db):
        source = db.get(DataSource, bakery)
        source.sync_status, source.last_sync_attempt_at = SyncStatus.SYNCING, utcnow()
        db.commit()
        response = client.post(f"/api/data-sources/{bakery}/sync")
        assert response.status_code == 409 and response.json()["error"]["code"] == "SYNC_IN_PROGRESS"
        assert client.get(f"/api/data-sources/{bakery}/sync").json()["status"] == "SYNCING"

    def test_a_sync_abandoned_by_a_restart_is_reported_and_can_be_started_again(self, client, bakery, db, settings):
        source = db.get(DataSource, bakery)
        run = sync_service.start_sync(db, source, SyncTrigger.SCHEDULED, settings)  # claimed, never executed
        source.last_sync_attempt_at = utcnow() - timedelta(seconds=settings.sync_stale_after_seconds + 5)
        db.commit()

        state = client.get(f"/api/data-sources/{bakery}/sync").json()
        assert state["status"] == "FAILED"
        assert state["latest"]["error_message"] == "The sync was interrupted before it finished."
        db.expire_all()
        assert db.get(SyncRun, run.id).status == SyncStatus.FAILED
        assert sync(client, bakery)["status"] == "SUCCESS"

    def test_only_one_of_several_simultaneous_claims_wins(self, bakery, session_factory, settings):
        outcomes: list[str] = []
        barrier = threading.Barrier(4)

        def claim() -> None:
            with session_factory() as session:
                barrier.wait(timeout=10)
                try:
                    sync_service.start_sync(session, session.get(DataSource, bakery), SyncTrigger.SCHEDULED, settings)
                    outcomes.append("claimed")
                except SyncInProgressError:
                    outcomes.append("refused")

        threads = [threading.Thread(target=claim) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert sorted(outcomes) == ["claimed", "refused", "refused", "refused"]
        with session_factory() as session:
            assert session.scalar(select(func.count(SyncRun.id))) == 1


class TestFailures:
    def failed(self, client, source_id: int) -> dict:
        response = client.post(f"/api/data-sources/{source_id}/sync")
        assert response.status_code == 202
        body = response.json()
        assert (body["status"], body["latest"]["status"]) == ("FAILED", "FAILED")
        return body

    @pytest.mark.parametrize("answer", ["forbidden", "sign_in_page"])
    def test_revoked_permission_is_explained_and_the_data_is_kept(self, client, bakery, shared_sheets, answer):
        before = client.get("/api/dashboard/summary").json()["metrics"]
        # Google answers an unshared sheet either with 403 or with its sign-in page.
        if answer == "forbidden":
            shared_sheets.status[SHEET] = 403
        else:
            shared_sheets.not_shared.add(SHEET)
        body = self.failed(client, bakery)
        assert body["latest"]["error_code"] == "SHEET_NOT_SHARED"
        assert body["latest"]["error_message"] == NOT_SHARED
        assert (body["connection_status"], body["consecutive_failures"]) == ("ERROR", 1)
        assert body["latest"]["changed"] is None and body["latest"]["new_rows"] is None  # nothing was compared
        # The sales data imported earlier is untouched and still served.
        assert client.get("/api/dashboard/summary").json()["metrics"] == before
        assert client.get(f"/api/data-sources/{bakery}").json()["last_error"] == body["latest"]["error_message"]

    def test_a_deleted_spreadsheet(self, client, bakery, shared_sheets, db):
        shared_sheets.status[SHEET] = 404
        body = self.failed(client, bakery)
        assert body["latest"]["error_code"] == "SHEET_NOT_SHARED"
        # A sync reports every SHEET_NOT_SHARED failure with the same reason (``sync_service.FAILURE_REASONS``).
        assert body["latest"]["error_message"] == NOT_SHARED
        assert body["connection_status"] == "ERROR"  # out of reach, not a passing problem
        assert db.scalar(select(func.count(SalesTransaction.id))) == len(BAKERY) - 1

    @pytest.mark.parametrize("status", [429, 500])
    def test_a_sheet_that_does_not_answer_is_a_passing_problem(self, client, bakery, shared_sheets, status):
        """Google Sheets is busy (429) or failing (500): retried later, the source is not marked broken."""
        shared_sheets.status[SHEET] = status
        body = self.failed(client, bakery)
        assert body["latest"]["error_code"] == "SHEET_LINK_UNAVAILABLE"
        assert body["latest"]["error_message"] == "Google Sheets didn't answer just now. Please try again in a minute."
        assert (body["connection_status"], body["consecutive_failures"]) == ("CONNECTED", 1)

    def test_an_emptied_sheet_fails_instead_of_wiping_the_data(self, client, bakery, shared_sheets, db):
        set_sheet(shared_sheets, [])
        body = self.failed(client, bakery)
        assert body["latest"]["error_code"] == "EMPTY_SHEET" and "empty" in body["latest"]["error_message"]
        assert body["connection_status"] == "CONNECTED"  # the sheet is reachable; its content is the problem
        assert db.scalar(select(func.count(SalesTransaction.id))) == len(BAKERY) - 1

    def test_a_crash_never_reaches_the_user(self, client, bakery, monkeypatch, caplog):
        def crash(*args, **kwargs):
            raise RuntimeError("psycopg.OperationalError at 0xdeadbeef: internal detail")

        monkeypatch.setattr(ingestion_service, "fetch_sheet", crash)
        response = client.post(f"/api/data-sources/{bakery}/sync")
        body = response.json()
        assert body["latest"]["error_message"] == "Something went wrong on our side. The next sync will try again."
        assert body["latest"]["error_code"] == "SYNC_FAILED"
        assert "0xdeadbeef" not in response.text and "Traceback" not in response.text
        assert "0xdeadbeef" in caplog.text  # the technical detail is in the server log

    def test_a_failed_sync_recovers_on_the_next_one(self, client, bakery, shared_sheets):
        shared_sheets.status[SHEET] = 403
        self.failed(client, bakery)
        assert self.failed(client, bakery)["consecutive_failures"] == 2

        del shared_sheets.status[SHEET]  # shared again
        set_sheet(shared_sheets, [*BAKERY, *NEW_ROWS])
        body = sync(client, bakery)
        assert (body["status"], body["connection_status"], body["consecutive_failures"]) == ("SUCCESS", "CONNECTED", 0)
        assert body["latest"]["new_rows"] == 3
        source = client.get(f"/api/data-sources/{bakery}").json()
        assert (source["last_error"], source["sync_status"]) == (None, "SUCCESS")
        assert [run["status"] for run in body["history"]] == ["SUCCESS", "FAILED", "FAILED"]


class TestDisconnectAndReconnect:
    def test_disconnect_keeps_the_data_and_stops_syncing(self, client, bakery, db):
        response = client.post(f"/api/data-sources/{bakery}/disconnect")
        assert response.status_code == 200 and response.json()["connection_status"] == "DISCONNECTED"
        assert client.get("/api/dashboard/summary").status_code == 200  # analytics are still there
        assert db.scalar(select(func.count(SalesTransaction.id))) == len(BAKERY) - 1
        refused = client.post(f"/api/data-sources/{bakery}/sync")
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "SOURCE_DISCONNECTED"

    def test_reconnect_checks_access_and_resumes(self, client, bakery, shared_sheets):
        client.post(f"/api/data-sources/{bakery}/disconnect")
        shared_sheets.requests.clear()
        response = client.post(f"/api/data-sources/{bakery}/reconnect")
        assert response.status_code == 200 and response.json()["connection_status"] == "CONNECTED"
        assert shared_sheets.requests == [csv_url()]  # one read proves the link still opens
        assert sync(client, bakery)["status"] == "SUCCESS"

    def test_reconnect_fails_clearly_when_the_sheet_is_out_of_reach(self, client, bakery, shared_sheets):
        client.post(f"/api/data-sources/{bakery}/disconnect")
        shared_sheets.status[SHEET] = 403
        response = client.post(f"/api/data-sources/{bakery}/reconnect")
        assert response.status_code == 403 and response.json()["error"]["code"] == "SHEET_NOT_SHARED"
        assert "Anyone with the link" in response.json()["error"]["message"]
        assert client.get(f"/api/data-sources/{bakery}").json()["connection_status"] == "DISCONNECTED"

    def test_reconnect_clears_an_old_failure(self, client, bakery, shared_sheets):
        shared_sheets.status[SHEET] = 403
        client.post(f"/api/data-sources/{bakery}/sync")
        del shared_sheets.status[SHEET]
        body = client.post(f"/api/data-sources/{bakery}/reconnect").json()
        assert (body["connection_status"], body["sync_status"], body["last_error"]) == ("CONNECTED", "CONNECTED", None)
        assert client.get(f"/api/data-sources/{bakery}/sync").json()["consecutive_failures"] == 0


class TestRecalculation:
    """Which stored analytics a sync keeps, and which it recalculates."""

    def prepare(self, client) -> dict[str, dict]:
        """Run every analysis the bakery supports, and the insights that cite them."""
        client.post("/api/ml/forecast", json={})
        client.get("/api/ml/anomalies")
        client.get("/api/ml/products")
        client.post("/api/ml/market-basket", json={})
        assert client.post("/api/ai/insights", json={}).json()["status"] == "COMPLETED"
        return self.stored(client)

    @staticmethod
    def stored(client) -> dict[str, dict]:
        paths = {"forecast": "forecast", "anomalies": "anomalies", "products": "products", "market_basket": "market-basket"}
        results = {name: client.get(f"/api/ml/{path}").json() for name, path in paths.items()}
        results["insights"] = client.get("/api/ai/insights").json()
        return results

    @staticmethod
    def stamp(body: dict) -> str | None:
        return body.get("completed_at") or body.get("generated_at")

    def test_an_unchanged_sync_recomputes_nothing(self, client, bakery, monkeypatch):
        before = self.prepare(client)
        monkeypatch.setattr(forecasting_service, "run", lambda *a, **k: pytest.fail("a model was retrained"))
        run = sync(client, bakery)["latest"]
        assert (run["changed"], run["analytics"]) == (False, None)
        assert self.stored(client) == before

    def test_an_edit_outside_the_mapped_columns_keeps_every_result(self, client, owner, shared_sheets, monkeypatch, db):
        notes_sheet = "1NotesSheet00001-shared"
        with_notes = [[*BAKERY_HEADERS, "Notes"], *([*row, ""] for row in BAKERY[1:])]
        source_id = load(client, shared_sheets, notes_sheet, with_notes)
        before = self.prepare(client)
        ids = {row.id for row in db.scalars(select(MLResult))}

        with_notes[7][6] = "paid by card"
        set_sheet(shared_sheets, with_notes, notes_sheet)
        monkeypatch.setattr(forecasting_service, "run", lambda *a, **k: pytest.fail("a model was retrained"))
        run = sync(client, source_id)["latest"]
        assert (run["changed"], run["updated_rows"]) == (True, 1)
        assert run["analytics"] == {
            "kept": ["forecast", "anomalies", "products", "market_basket", "insights"],
            "recalculated": [],
        }
        after = self.stored(client)
        assert {name: self.stamp(body) for name, body in after.items()} == {
            name: self.stamp(body) for name, body in before.items()
        }
        assert after["forecast"]["result"] == before["forecast"]["result"]
        assert after["insights"]["insights"] == before["insights"]["insights"]
        # The same rows, now attached to the new import.
        assert {row.id for row in db.scalars(select(MLResult))} == ids
        assert after["forecast"]["dataset"]["import_id"] > before["forecast"]["dataset"]["import_id"]

    def test_only_the_analyses_that_read_a_changed_field_are_recalculated(self, client, bakery, shared_sheets):
        before = self.prepare(client)
        recategorised = [[*row[:3], "Loaves", *row[4:]] if row[2] == "Baguette" else row for row in BAKERY]
        set_sheet(shared_sheets, recategorised)

        run = sync(client, bakery)["latest"]
        assert run["analytics"] == {
            "kept": ["forecast", "anomalies", "market_basket"],  # none of them reads the category
            "recalculated": ["products", "insights"],
        }
        after = self.stored(client)
        for kept in ("forecast", "anomalies", "market_basket"):
            assert self.stamp(after[kept]) == self.stamp(before[kept]), kept
        for redone in ("products", "insights"):
            assert after[redone]["status"] == "COMPLETED" and self.stamp(after[redone]) > self.stamp(before[redone])
        baguette = next(p for p in after["products"]["result"]["products"] if p["name"] == "Baguette")
        assert baguette["category"] == "Loaves"

    def test_a_kept_result_equals_a_fresh_computation(self, client, bakery, shared_sheets):
        """The point of keeping a result: recomputing it on the new data would give the same answer."""
        self.prepare(client)
        recategorised = [[*row[:3], "Loaves", *row[4:]] if row[2] == "Baguette" else row for row in BAKERY]
        set_sheet(shared_sheets, recategorised)
        sync(client, bakery)
        kept = self.stored(client)
        fresh_forecast = client.post("/api/ml/forecast", json={"force": True}).json()
        fresh_basket = client.post("/api/ml/market-basket", json={"force": True}).json()
        for name, fresh in (("forecast", fresh_forecast), ("market_basket", fresh_basket)):
            assert fresh["completed_at"] > kept[name]["completed_at"]  # it really was recomputed
            assert (fresh["result"], fresh["metrics"], fresh["model"]) == (
                kept[name]["result"], kept[name]["metrics"], kept[name]["model"]
            )  # fmt: skip

    def test_new_sales_refresh_every_result_and_the_insights_in_the_background(self, client, bakery, shared_sheets, db):
        before = self.prepare(client)
        set_sheet(shared_sheets, [*BAKERY, *NEW_ROWS])
        run = sync(client, bakery)["latest"]
        assert run["analytics"] == {
            "kept": [],
            "recalculated": ["forecast", "anomalies", "products", "market_basket", "insights"],
        }
        after = self.stored(client)
        assert all(body["status"] == "COMPLETED" for body in after.values())
        assert all(self.stamp(after[name]) > self.stamp(before[name]) for name in after)
        assert after["forecast"]["result"]["data_used"]["end"] == "2026-02-16"
        # The insights cite the new total, to the cent.
        expected = totals([*BAKERY, *NEW_ROWS], amount=5)
        evidence = db.scalar(select(AIInsightSet)).evidence
        total = next(fact for fact in evidence["facts"] if fact["id"] == "sales.total")
        assert total["values"]["revenue"] == expected["revenue"]

    def test_nothing_is_precomputed_for_a_user_who_never_looked(self, client, bakery, shared_sheets, db):
        """The refresh after a sync fills in the analytics; it is the sync, not a page load, that starts it."""
        assert db.scalar(select(func.count(MLResult.id))) == 0
        set_sheet(shared_sheets, [*BAKERY, *NEW_ROWS])
        sync(client, bakery)
        assert db.scalar(select(func.count(MLResult.id))) == 4  # forecast, anomalies, products, market basket
        assert client.get("/api/ai/insights").json()["status"] == "COMPLETED"

    def test_products_keep_their_ids_across_a_sync(self, client, bakery, shared_sheets, db):
        before = dict(db.execute(select(Product.name, Product.id)).all())
        set_sheet(shared_sheets, [*BAKERY, *NEW_ROWS, ["16/02/2026", "T9005", "Almond Tart", "Pastry", 1, 6.0]])
        sync(client, bakery)
        db.expire_all()
        after = dict(db.execute(select(Product.name, Product.id)).all())
        assert {name: after[name] for name in before} == before
        assert set(after) - set(before) == {"Almond Tart"}

        set_sheet(shared_sheets, [row for row in BAKERY if row[2] != "Latte"])
        sync(client, bakery)
        db.expire_all()
        assert "Latte" not in dict(db.execute(select(Product.name, Product.id)).all())  # no longer sold: removed

    def test_a_running_analysis_is_never_carried_over(self, client, bakery, shared_sheets, db):
        """A result still being computed was reading records that the sync replaced."""
        client.post("/api/ml/forecast", json={})
        row = db.scalar(select(MLResult))
        row.status = "RUNNING"
        db.commit()
        with_notes = [[*BAKERY_HEADERS, "Notes"], *([*r, "x"] for r in BAKERY[1:])]
        set_sheet(shared_sheets, with_notes)
        run = sync(client, bakery)["latest"]
        assert "forecast" not in run["analytics"]["kept"]


class TestIsolationAndLimits:
    def test_another_tenants_source_cannot_be_synced_or_inspected(self, client, bakery, make_client, shared_sheets, db):
        bob = make_client()
        register(bob, email="bob@example.com", business_name="Bob's Bikes")
        shared_sheets.requests.clear()
        for method, path in [
            ("GET", f"/api/data-sources/{bakery}/sync"),
            ("POST", f"/api/data-sources/{bakery}/sync"),
            ("POST", f"/api/data-sources/{bakery}/disconnect"),
            ("POST", f"/api/data-sources/{bakery}/reconnect"),
        ]:
            response = bob.request(method, path)
            assert response.status_code == 404, (method, path)
            assert "Bakery" not in response.text
        assert shared_sheets.requests == []  # bob's requests never read the owner's sheet
        assert db.scalar(select(func.count(SyncRun.id))) == 0
        assert db.get(DataSource, bakery).connection_status == ConnectionStatus.CONNECTED

    def test_sync_requires_a_session(self, client, bakery, make_client):
        anonymous = make_client()
        for method, path in [("GET", "sync"), ("POST", "sync"), ("POST", "disconnect"), ("POST", "reconnect")]:
            assert anonymous.request(method, f"/api/data-sources/{bakery}/{path}").status_code == 401

    def test_manual_syncs_are_rate_limited_per_user(self, client, bakery, settings):
        settings.rate_limit_sync_per_minute = 3  # adding the sheet in the fixture was the first
        assert [client.post(f"/api/data-sources/{bakery}/sync").status_code for _ in range(3)] == [202, 202, 429]
        limited = client.post(f"/api/data-sources/{bakery}/sync")
        assert limited.json()["error"]["code"] == "RATE_LIMITED" and int(limited.headers["retry-after"]) >= 1
        assert client.get(f"/api/data-sources/{bakery}/sync").status_code == 200  # reading state is not limited
