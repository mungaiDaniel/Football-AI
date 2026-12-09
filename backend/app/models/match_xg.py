from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class MatchXG(Base):
    """Expected goals of one finished match (Understat), linked to our Match row."""

    __tablename__ = "match_xg"

    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), primary_key=True)
    home_xg: Mapped[float] = mapped_column(Float)
    away_xg: Mapped[float] = mapped_column(Float)
    understat_id: Mapped[str | None] = mapped_column(String(20))
    source: Mapped[str] = mapped_column(String(30), default="understat")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
