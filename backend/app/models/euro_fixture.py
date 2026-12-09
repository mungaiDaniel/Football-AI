from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class EuroFixture(Base):
    """A European club match (Champions League / Europa League) involving at least one PL club.

    Only used to work out rest days and midweek European fatigue, so the opponent may be a
    non-PL club (its team id is then null).
    """

    __tablename__ = "euro_fixtures"
    __table_args__ = (UniqueConstraint("competition", "external_id", name="uq_euro_competition_external"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    competition: Mapped[str] = mapped_column(String(4))  # "CL" | "EL"
    external_id: Mapped[int] = mapped_column(Integer)  # football-data.org match id
    season: Mapped[str] = mapped_column(String(9), index=True)  # "2025-2026"
    utc_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    home_name: Mapped[str] = mapped_column(String(100))
    away_name: Mapped[str] = mapped_column(String(100))
    home_team_id: Mapped[int | None] = mapped_column(ForeignKey("teams.id"), index=True)
    away_team_id: Mapped[int | None] = mapped_column(ForeignKey("teams.id"), index=True)
    status: Mapped[str] = mapped_column(String(20))  # football-data.org status, e.g. FINISHED
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
