"""Synchronise a data source with its Google Sheet.

    Google Sheet -> read -> detect changes -> validate & clean -> update database
        -> keep the analytics whose inputs did not change, recalculate the rest

Google Sheets has no "rows changed since" feed, so the sheet is read and compared
with the stored copy, row by row. What happens next depends on what was found:

* **Nothing changed** — nothing is written except the time of the check. No import
  is created, no record is touched, every stored analysis stays as it is.
* **Something changed** — the new snapshot is stored and cleaned as a whole (see
  ``processing_service`` for why cleaning is not done row by row), and the stored
  ML results and AI insights are kept wherever the records they read are the same.

A sync is claimed with one conditional UPDATE on the data source, so two workers —
threads or separate processes — can never synchronise the same sheet at once. Each
attempt is recorded as a ``SyncRun``; failures store a reason that is safe to show,
and the technical details go to the server log.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.database import utcnow
from app.core.errors import AppError
from app.models import (
    Business,
    ConnectionStatus,
    DataQualityReport,
    DataSource,
    DataSourceProvider,
    ProcessingStatus,
    RawDataRow,
    SyncRun,
    SyncStatus,
    SyncTrigger,
    User,
)
from app.services import ingestion_service, processing_service
from app.services.dataset_service import ANALYSED
from app.services.ingestion_service import FetchedSheet
from app.services.simple_sources import UploadedValuesGateway, UploadRequiredError
from app.services.source_gateway import source_gateway

logger = logging.getLogger("bizlytics.sync")

# Runs kept per data source (an hourly sync produces 24 a day).
HISTORY_KEPT = 50
HISTORY_SHOWN = 10
# After each consecutive failure the scheduler waits twice as long, up to this many intervals.
MAX_BACKOFF_FACTOR = 24
DUE_BATCH = 20

INTERRUPTED_MESSAGE = "The sync was interrupted before it finished."
UNEXPECTED_MESSAGE = "Something went wrong on our side. The next sync will try again."

# What a failed sync tells the user, by error code. Anything else uses the error's own
# message, which is always written for users (see ``app.core.errors``).
FAILURE_REASONS = {
    "INVALID_WORKSHEET": "The worksheet no longer exists in this spreadsheet.",
    "IMPORT_IN_PROGRESS": "An import of this sheet was already running.",
    "PROCESSING_FAILED": "The sheet was read, but its data could not be analysed.",
    "SHEET_NOT_SHARED": "The sheet is no longer shared with 'Anyone with the link'. In Google Sheets, click Share and set General access to 'Anyone with the link' (Viewer).",
}  # fmt: skip
# Failures that mean the sheet can no longer be reached (as opposed to a passing problem).
ACCESS_FAILURES = frozenset({"INVALID_WORKSHEET", "SHEET_NOT_SHARED"})


class SyncInProgressError(AppError):
    status_code = 409
    code = "SYNC_IN_PROGRESS"
    message = "This data source is already being synchronised."


class SourceDisconnectedError(AppError):
    status_code = 409
    code = "SOURCE_DISCONNECTED"
    message = "This data source is disconnected. Reconnect it to synchronise again."


def failure_reason(error: AppError) -> str:
    return FAILURE_REASONS.get(error.code, error.message)


# --- Change detection -----------------------------------------------------------------------


@dataclass(frozen=True)
class RowChanges:
    new: int = 0
    updated: int = 0
    removed: int = 0

    @property
    def any(self) -> bool:
        return bool(self.new or self.updated or self.removed)


def _cell(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return ("b", value)
    if isinstance(value, (int, float)):
        return ("n", float(value))  # 78 and 78.0 are the same cell
    return str(value)


def row_key(values: Sequence[Any]) -> tuple[Any, ...]:
    """What a row contains, ignoring trailing blanks (Google omits them; storage pads them)."""
    cells = [_cell(value) for value in values]
    while cells and cells[-1] is None:
        cells.pop()
    return tuple(cells)


def diff_rows(old: Sequence[tuple[int, Sequence[Any]]], new: Sequence[tuple[int, Sequence[Any]]]) -> RowChanges:
    """Compare two snapshots of (sheet row number, cell values).

    1. A row with the same content at the same position is unchanged.
    2. A row whose content exists elsewhere in the old snapshot only moved (something
       was inserted, deleted or sorted above it): unchanged too.
    3. Of what is left, a position present in both snapshots was **updated**; a
       position only in the new one is **new**; one only in the old one was **removed**.
    """
    old_keys = {number: row_key(values) for number, values in old}
    new_keys = {number: row_key(values) for number, values in new}
    old_rest = {number: key for number, key in old_keys.items() if new_keys.get(number) != key}
    new_rest = {number: key for number, key in new_keys.items() if old_keys.get(number) != key}

    available = Counter(old_rest.values())
    new_left: set[int] = set()
    for number in sorted(new_rest):
        key = new_rest[number]
        if available[key] > 0:
            available[key] -= 1
        else:
            new_left.add(number)
    # ``available`` now counts, per content, the old rows that no new row accounted for.
    old_left: set[int] = set()
    for number in sorted(old_rest, reverse=True):
        key = old_rest[number]
        if available[key] > 0:
            available[key] -= 1
            old_left.add(number)

    updated = len(new_left & old_left)
    return RowChanges(new=len(new_left) - updated, updated=updated, removed=len(old_left) - updated)


# --- Starting ---------------------------------------------------------------------------------


def _stale_before(now: datetime, settings: Settings) -> datetime:
    return now - timedelta(seconds=settings.sync_stale_after_seconds)


def start_sync(db: Session, data_source: DataSource, trigger: SyncTrigger, settings: Settings) -> SyncRun:
    """Claim the data source for one sync and record the run.

    The claim is a single conditional UPDATE: of any number of simultaneous callers,
    in this process or another, exactly one gets it. A claim left behind by a crash
    expires after ``SYNC_STALE_AFTER_SECONDS``.
    """
    if data_source.connection_status == ConnectionStatus.DISCONNECTED:
        raise SourceDisconnectedError()
    now = utcnow()
    claimed = db.execute(
        update(DataSource)
        .where(
            DataSource.id == data_source.id,
            or_(
                DataSource.sync_status != SyncStatus.SYNCING,
                DataSource.last_sync_attempt_at.is_(None),
                DataSource.last_sync_attempt_at < _stale_before(now, settings),
            ),
        )
        # Naming updated_at keeps it as it is: checking a sheet is not the user working with it.
        .values(sync_status=SyncStatus.SYNCING, last_sync_attempt_at=now, updated_at=DataSource.updated_at)
        .execution_options(synchronize_session=False)
    )
    if claimed.rowcount != 1:
        db.rollback()
        raise SyncInProgressError()
    # A run the previous claim never finished (the process died): close it out.
    db.execute(
        update(SyncRun)
        .where(SyncRun.data_source_id == data_source.id, SyncRun.status == SyncStatus.SYNCING)
        .values(status=SyncStatus.FAILED, error_code="SYNC_INTERRUPTED", error_message=INTERRUPTED_MESSAGE, completed_at=now)
    )
    run = SyncRun(
        business_id=data_source.business_id,
        data_source_id=data_source.id,
        trigger=trigger,
        status=SyncStatus.SYNCING,
        started_at=now,
    )
    db.add(run)
    db.commit()
    db.refresh(data_source)
    return run


# --- Running ------------------------------------------------------------------------------------


def _owner(db: Session, data_source: DataSource) -> User | None:
    business = db.get(Business, data_source.business_id)
    return business.owner if business else None


def _apply(db: Session, run: SyncRun, data_source: DataSource, fetched: FetchedSheet) -> bool:
    """Compare the sheet with the stored copy and update the database if it differs.

    Returns True when sales records were (re)written, i.e. analytics may need refreshing.
    """
    structure = fetched.structure
    previous = processing_service.latest_raw_import(db, data_source)
    if previous is None:
        changes, same_columns = RowChanges(new=structure.row_count), False
    else:
        stored = db.execute(
            select(RawDataRow.row_number, RawDataRow.values).where(RawDataRow.data_import_id == previous.id)
        ).all()
        changes = diff_rows([(row[0], row[1]) for row in stored], [(row.row_number, row.values) for row in structure.rows])
        stored_columns = [column["name"] for column in sorted(previous.columns or [], key=lambda c: c["index"])]
        same_columns = stored_columns == [column.name for column in structure.columns]
    run.rows_total = structure.row_count
    run.new_rows, run.updated_rows, run.removed_rows = changes.new, changes.updated, changes.removed

    analysed = previous is not None and previous.processing_status in ANALYSED
    # The spreadsheet's locale decides how ambiguous dates are read, so a change of locale is a change of data.
    same_locale = fetched.metadata.locale == data_source.spreadsheet_locale
    if previous is not None and analysed and same_columns and same_locale and not changes.any:
        report = db.scalar(select(DataQualityReport).where(DataQualityReport.data_import_id == previous.id))
        run.changed = False
        run.duplicate_rows = report.duplicate_rows if report else None
        run.failed_rows = report.invalid_records if report else None
        data_source.spreadsheet_name = fetched.metadata.title
        data_source.sheet_name = fetched.sheet.title
        return False

    data_import = ingestion_service.start_import(db, data_source)
    run.data_import_id = data_import.id
    ingestion_service.store_snapshot(db, data_source, data_import, fetched)
    outcome = processing_service.process_import(db, data_source, data_import)
    run.changed = True
    run.duplicate_rows = outcome.quality.duplicate_rows
    run.failed_rows = outcome.quality.invalid_records
    run.analytics = {"kept": outcome.analytics_kept, "recalculated": outcome.analytics_dropped}
    return outcome.status == ProcessingStatus.COMPLETED


def _prune_history(db: Session, data_source_id: int) -> None:
    old = db.scalars(
        select(SyncRun.id)
        .where(SyncRun.data_source_id == data_source_id)
        .order_by(SyncRun.id.desc())
        .offset(HISTORY_KEPT)
        .limit(500)
    ).all()
    if old:
        db.execute(delete(SyncRun).where(SyncRun.id.in_(old)))


def _close(db: Session, run: SyncRun, data_source: DataSource, started: float, *, error: tuple[str, str] | None) -> None:
    now = utcnow()
    run.completed_at = now
    run.duration_ms = int((time.perf_counter() - started) * 1000)
    if error is None:
        run.status = SyncStatus.SUCCESS
        data_source.sync_status = SyncStatus.SUCCESS
        data_source.sync_failures = 0
        data_source.connection_status = ConnectionStatus.CONNECTED
        data_source.last_sync_at = now
        data_source.last_error = None
    else:
        code, reason = error
        run.status = SyncStatus.FAILED
        run.error_code, run.error_message = code, reason[:500]
        data_source.sync_status = SyncStatus.FAILED
        data_source.sync_failures = (data_source.sync_failures or 0) + 1
        data_source.last_error = reason[:500]
        if code in ACCESS_FAILURES:
            data_source.connection_status = ConnectionStatus.ERROR
    _prune_history(db, data_source.id)
    db.commit()


def execute_sync(
    session_factory: sessionmaker[Session],
    run_id: int,
    settings: Settings,
    on_changed: Callable[[int], None] | None = None,
) -> None:
    """Run one claimed sync in its own session and record what happened. Never raises.

    ``on_changed`` is called with the data source id after a sync that rewrote the
    sales records, so the caller can refresh the analytics built on them.
    """
    refresh = False
    with session_factory() as db:
        run = db.get(SyncRun, run_id)
        if run is None or run.status != SyncStatus.SYNCING:
            return
        data_source = db.get(DataSource, run.data_source_id)
        if data_source is None:
            return
        source_id, scheduled, touched = data_source.id, run.trigger == SyncTrigger.SCHEDULED, data_source.updated_at
        started = time.perf_counter()
        try:
            owner = _owner(db, data_source)
            if owner is None or not owner.is_active:
                raise AppError("This account is disabled.", code="ACCOUNT_DISABLED")
            with source_gateway(data_source) as gateway:
                fetched = ingestion_service.fetch_sheet(data_source, gateway, settings)
            refresh = _apply(db, run, data_source, fetched)
            _close(db, run, data_source, started, error=None)
        except AppError as exc:
            db.rollback()
            logger.info("Sync %s of data source %s failed: %s", run_id, source_id, exc.code)
            _close(db, run, data_source, started, error=(exc.code, failure_reason(exc)))
            refresh = False
        except Exception:  # noqa: BLE001 - a failing sync must never take the worker down
            db.rollback()
            logger.exception("Sync %s of data source %s crashed", run_id, source_id)
            _close(db, run, data_source, started, error=("SYNC_FAILED", UNEXPECTED_MESSAGE))
            refresh = False
        if scheduled:
            # A background check is not the user working with this sheet: see ``resolve_dataset``.
            db.execute(update(DataSource).where(DataSource.id == source_id).values(updated_at=touched))
            db.commit()
    if refresh and on_changed is not None:
        try:
            on_changed(source_id)
        except Exception:  # noqa: BLE001 - the sync itself succeeded
            logger.exception("Could not queue the analytics refresh for data source %s", source_id)


def request_sync(
    db: Session,
    data_source: DataSource,
    trigger: SyncTrigger,
    *,
    settings: Settings,
    runner: Any,
    session_factory: sessionmaker[Session],
    on_changed: Callable[[int], None] | None = None,
) -> SyncRun:
    """Claim, then hand the work to ``runner`` (a background pool; inline in tests)."""
    if data_source.provider == DataSourceProvider.FILE_UPLOAD:
        # An uploaded file has nothing to re-read: a new version is uploaded instead (``apply_upload``).
        raise UploadRequiredError()
    run = start_sync(db, data_source, trigger, settings)
    run_id = run.id
    runner.submit(lambda: execute_sync(session_factory, run_id, settings, on_changed))
    db.refresh(run)
    db.refresh(data_source)
    return run


def apply_upload(db: Session, data_source: DataSource, values: list[list[object]], settings: Settings) -> tuple[SyncRun, bool]:
    """A new version of an uploaded file, handled exactly like a manual sync of it, in this request.

    Returns the finished run and whether the sales records were rewritten (analytics need a refresh).
    Raises the user-facing error when the file could not be used; the previous data stays as it was.
    """
    run = start_sync(db, data_source, SyncTrigger.MANUAL, settings)
    started = time.perf_counter()
    try:
        fetched = ingestion_service.fetch_sheet(data_source, UploadedValuesGateway(data_source, values), settings)
        changed = _apply(db, run, data_source, fetched)
        _close(db, run, data_source, started, error=None)
        return run, changed
    except AppError as exc:
        db.rollback()
        _close(db, run, data_source, started, error=(exc.code, failure_reason(exc)))
        raise


# --- Reading state ------------------------------------------------------------------------------


def settle_interrupted(db: Session, data_source: DataSource, settings: Settings) -> None:
    """A sync that never finished (a restart mid-run) is reported as failed, so the UI stops waiting."""
    if data_source.sync_status != SyncStatus.SYNCING:
        return
    attempt = data_source.last_sync_attempt_at
    now = utcnow()
    if attempt is not None and attempt >= _stale_before(now, settings):
        return
    db.execute(
        update(SyncRun)
        .where(SyncRun.data_source_id == data_source.id, SyncRun.status == SyncStatus.SYNCING)
        .values(status=SyncStatus.FAILED, error_code="SYNC_INTERRUPTED", error_message=INTERRUPTED_MESSAGE, completed_at=now)
    )
    db.execute(
        update(DataSource)
        .where(DataSource.id == data_source.id, DataSource.sync_status == SyncStatus.SYNCING)
        .values(sync_status=SyncStatus.FAILED, last_error=INTERRUPTED_MESSAGE, updated_at=DataSource.updated_at)
    )
    db.commit()
    db.refresh(data_source)


def recent_runs(db: Session, data_source: DataSource, limit: int = HISTORY_SHOWN) -> list[SyncRun]:
    return list(
        db.scalars(
            select(SyncRun)
            .where(SyncRun.data_source_id == data_source.id, SyncRun.business_id == data_source.business_id)
            .order_by(SyncRun.id.desc())
            .limit(limit)
        )
    )


def scheduler_active(settings: Settings) -> bool:
    return settings.sync_interval_minutes > 0 and settings.sync_scheduler_enabled


# --- Scheduling ---------------------------------------------------------------------------------


def backoff_factor(failures: int) -> int:
    return min(2 ** max(failures, 0), MAX_BACKOFF_FACTOR)


def due_sources(db: Session, settings: Settings, *, now: datetime | None = None, limit: int = DUE_BATCH) -> list[DataSource]:
    """Data sources whose next scheduled sync is due, the longest-waiting first.

    Only sheets that can actually be read are returned: shared by link, imported at
    least once, not disconnected and owned by an active account. Uploaded files are
    never re-read. A source that keeps failing is retried less and less often
    (``backoff_factor``).
    """
    if settings.sync_interval_minutes <= 0:
        return []
    now = now or utcnow()
    interval = timedelta(minutes=settings.sync_interval_minutes)
    last_checked = func.coalesce(DataSource.last_sync_attempt_at, DataSource.last_sync_at)
    candidates = db.scalars(
        select(DataSource)
        .join(Business, Business.id == DataSource.business_id)
        .join(User, User.id == Business.user_id)
        .where(
            User.is_active.is_(True),
            # A shared-link sheet can be read again; an uploaded file has nothing to re-read.
            DataSource.provider == DataSourceProvider.SHEET_LINK,
            DataSource.connection_status.in_((ConnectionStatus.CONNECTED, ConnectionStatus.ERROR)),
            DataSource.last_sync_at.is_not(None),
            last_checked <= now - interval,
        )
        .order_by(last_checked, DataSource.id)
        .limit(limit * 4)
    )
    due = []
    for source in candidates:
        checked = source.last_sync_attempt_at or source.last_sync_at
        if source.sync_status == SyncStatus.SYNCING and checked >= _stale_before(now, settings):
            continue
        if checked <= now - interval * backoff_factor(source.sync_failures):
            due.append(source)
        if len(due) == limit:
            break
    return due
