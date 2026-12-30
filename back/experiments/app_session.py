"""Run the real web application in-process on a sales file, end to end.

The app is started with a throwaway SQLite database and the sales grid is uploaded
through the app's own file-upload endpoint (as a CSV), so it goes through ingestion,
processing, every ML module and the AI insight layer exactly as a user's file would.
Nothing touches the network unless you configure a language model (``AI_PROVIDER``
etc. in the environment) for the LLM part of the grounding experiment.
"""

from __future__ import annotations

import base64
import csv
import io
import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet

os.environ.setdefault("JWT_SECRET_KEY", secrets.token_urlsafe(48))
os.environ.setdefault("TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402

from app.api.deps import get_sync_runner  # noqa: E402
from app.core.config import Settings, get_settings  # noqa: E402
from app.core.database import Base, create_db_engine, get_db, get_session_factory  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import AIInsightSet  # noqa: E402
from app.services.ml_service import InlineJobRunner, get_job_runner  # noqa: E402
from app.services.value_parsing import default_date_order  # noqa: E402
from tests.conftest import register  # noqa: E402

# A spreadsheet locale only decides day/month order; the upload asks for that order directly.
_DATE_ORDER = {None: "auto", "dmy": "day_first", "mdy": "month_first"}


def _upload_body(values: list[list[Any]], locale: str | None) -> dict[str, Any]:
    buffer = io.StringIO()
    csv.writer(buffer).writerows([["" if cell is None else cell for cell in row] for row in values])
    return {
        "filename": "experiment.csv",
        "content_base64": base64.b64encode(buffer.getvalue().encode("utf-8")).decode("ascii"),
        "name": "Experiment",
        "date_order": _DATE_ORDER[default_date_order(locale)],
    }


@dataclass
class AppRun:
    client: TestClient
    session_factory: sessionmaker[Session]
    data_source_id: int

    def get(self, path: str, **params: Any) -> Any:
        response = self.client.get(path, params=params or None)
        response.raise_for_status()
        return response.json()

    def post(self, path: str, body: dict[str, Any] | None = None) -> Any:
        response = self.client.post(path, json=body or {})
        if response.status_code >= 400:
            return {"error": response.status_code, "detail": response.json()}
        return response.json()

    def evidence(self) -> dict[str, Any] | None:
        with self.session_factory() as db:
            row = db.scalar(select(AIInsightSet).order_by(AIInsightSet.id.desc()))
            return row.evidence if row else None


@contextmanager
def running_app(values: list[list[Any]], workdir: Path, *, locale: str | None = None) -> Iterator[AppRun]:
    workdir.mkdir(parents=True, exist_ok=True)
    database = workdir / "experiment.db"
    database.unlink(missing_ok=True)
    settings = Settings(
        _env_file=None,
        environment="test",
        log_level="WARNING",
        database_url=f"sqlite:///{database.as_posix()}",
        jwt_secret_key=secrets.token_urlsafe(48),
        token_encryption_key=Fernet.generate_key().decode(),
        rate_limit_enabled=False,
        sync_scheduler_enabled=False,
        import_max_rows=max(50_000, len(values) + 10),
        import_max_columns=200,
        # Language model: taken from the environment (AI_PROVIDER, AI_MODEL, AI_API_KEY, AI_BASE_URL).
        ai_provider=os.environ.get("AI_PROVIDER", "none"),
        ai_model=os.environ.get("AI_MODEL") or None,
        ai_api_key=os.environ.get("AI_API_KEY") or None,
        ai_base_url=os.environ.get("AI_BASE_URL") or None,
    )
    engine = create_db_engine(settings.database_url)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    application = create_app(settings)

    def override_db() -> Iterator[Session]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    application.dependency_overrides[get_db] = override_db
    application.dependency_overrides[get_session_factory] = lambda: session_factory
    application.dependency_overrides[get_job_runner] = InlineJobRunner
    application.dependency_overrides[get_sync_runner] = InlineJobRunner
    application.dependency_overrides[get_settings] = lambda: settings

    with TestClient(application, follow_redirects=False) as client:
        register(client, email="experiment@bizlytics.example.com", business_name="Experiment business")
        imported = client.post("/api/data-sources/upload", json=_upload_body(values, locale))
        imported.raise_for_status()
        yield AppRun(client, session_factory, imported.json()["data_source"]["id"])
    engine.dispose()
