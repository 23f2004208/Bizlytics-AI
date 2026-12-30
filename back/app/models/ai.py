"""Stored AI insights for one processed import.

One row per processed import holds the insights shown on the AI Insights page and
the evidence they were written from — the structured summary of computed analytics
that is the *only* thing a language model is ever given. Keeping the evidence makes
every insight auditable and lets Ask Bizlytics answer without recomputing anything.

Rows are replaced when their data source is re-processed with different sales
records (see ``processing_service``), so stored insights always describe the
current data.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, PortableJSON, UTCDateTime, utcnow
from app.models.ml import MLStatus, _enum


class AIInsightSet(Base):
    __tablename__ = "ai_insight_sets"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id", ondelete="CASCADE"), nullable=False)
    data_source_id: Mapped[int] = mapped_column(
        ForeignKey("data_sources.id", ondelete="CASCADE"), index=True, nullable=False
    )
    data_import_id: Mapped[int] = mapped_column(
        ForeignKey("data_imports.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    status: Mapped[MLStatus] = mapped_column(_enum(MLStatus, "ai_insight_status"), nullable=False)
    # The language model that was asked to write the summaries; both null for the rule-based summariser.
    provider: Mapped[str | None] = mapped_column(String(32), nullable=True)
    model: Mapped[str | None] = mapped_column(String(160), nullable=True)
    # {"insights": [...], "unavailable": [...], "notes": [...], "written_by": {"model": n, "rules": n}}
    result: Mapped[dict[str, Any] | None] = mapped_column(PortableJSON, nullable=True)
    # The structured AI input: dataset summary, capabilities and the facts every insight cites.
    evidence: Mapped[dict[str, Any] | None] = mapped_column(PortableJSON, nullable=True)
    # Why insights are unavailable, or a safe description of a failure.
    message: Mapped[str | None] = mapped_column(String(600), nullable=True)

    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
