"""Scheduled background synchronisation.

One daemon thread wakes up every ``tick_seconds``, asks the database which data
sources are due (``sync_service.due_sources``) and hands each one to the sync worker
pool. It holds no state of its own: when a sync is due, and whether one is already
running, are columns on the data source, so a restart loses nothing and a second
scheduler — another API process, or ``python -m app.cli sync-due`` from cron —
cannot start a duplicate (``sync_service.start_sync`` claims atomically).

The API starts it at start-up when ``SYNC_INTERVAL_MINUTES`` > 0 and
``SYNC_SCHEDULER_ENABLED`` is true.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.errors import AppError
from app.models import SyncTrigger
from app.services import sync_service
from app.services.ml_service import JobRunner

logger = logging.getLogger("bizlytics.sync.scheduler")

TICK_SECONDS = 30.0


class SyncScheduler:
    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        settings: Settings,
        runner: JobRunner,
        on_changed: Callable[[int], None] | None = None,
        tick_seconds: float = TICK_SECONDS,
    ):
        self._session_factory = session_factory
        self._settings = settings
        self._runner = runner
        self._on_changed = on_changed
        self._tick_seconds = tick_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self, now: datetime | None = None) -> int:
        """Start a sync for every data source that is due. Returns how many were started."""
        started = 0
        with self._session_factory() as db:
            for source in sync_service.due_sources(db, self._settings, now=now):
                try:
                    sync_service.request_sync(
                        db,
                        source,
                        SyncTrigger.SCHEDULED,
                        settings=self._settings,
                        runner=self._runner,
                        session_factory=self._session_factory,
                        on_changed=self._on_changed,
                    )
                    started += 1
                except AppError as exc:
                    # Claimed by another worker a moment ago, or disconnected since the query.
                    db.rollback()
                    logger.debug("Scheduled sync of data source %s skipped: %s", source.id, exc.code)
        if started:
            logger.info("Started %s scheduled sync(s)", started)
        return started

    def _loop(self) -> None:
        while not self._stop.wait(self._tick_seconds):
            try:
                self.run_once()
            except Exception:  # noqa: BLE001 - one bad pass must not end background sync
                logger.exception("Scheduled sync pass failed")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="bizlytics-sync-scheduler", daemon=True)
        self._thread.start()
        logger.info(
            "Background sync is on: every %s minute(s), checked every %s s",
            self._settings.sync_interval_minutes,
            self._tick_seconds,
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
