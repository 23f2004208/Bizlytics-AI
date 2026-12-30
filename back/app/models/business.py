from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.data_source import DataSource
    from app.models.user import User


class Business(TimestampMixin, Base):
    __tablename__ = "businesses"

    id: Mapped[int] = mapped_column(primary_key=True)
    # One business per user in Phase 1; every business-owned row hangs off this.
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    business_name: Mapped[str] = mapped_column(String(160), nullable=False)
    # Informational only — it never changes which analytics are performed.
    business_type: Mapped[str | None] = mapped_column(String(80), nullable=True)

    owner: Mapped[User] = relationship(back_populates="business")
    data_sources: Mapped[list[DataSource]] = relationship(
        back_populates="business", cascade="all, delete-orphan", passive_deletes=True
    )
