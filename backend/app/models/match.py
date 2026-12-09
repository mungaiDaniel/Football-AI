from datetime import date, datetime

from sqlalchemy import CheckConstraint, Date, DateTime, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class Match(Base):
    __tablename__ = "matches"
    __table_args__ = (
        UniqueConstraint("season", "home_team_id", "away_team_id", name="uq_match_season_teams"),
        CheckConstraint("status IN ('scheduled', 'finished')", name="ck_match_status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    season: Mapped[str] = mapped_column(String(9), index=True)  # "2025-2026"
    date: Mapped[date] = mapped_column(Date, index=True)
    kickoff_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    home_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    away_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    status: Mapped[str] = mapped_column(String(10), default="scheduled")

    home_goals: Mapped[int | None]
    away_goals: Mapped[int | None]
    ht_home_goals: Mapped[int | None]
    ht_away_goals: Mapped[int | None]

    home_shots: Mapped[int | None]
    away_shots: Mapped[int | None]
    home_shots_on_target: Mapped[int | None]
    away_shots_on_target: Mapped[int | None]
    home_corners: Mapped[int | None]
    away_corners: Mapped[int | None]
    home_fouls: Mapped[int | None]
    away_fouls: Mapped[int | None]
    home_yellow: Mapped[int | None]
    away_yellow: Mapped[int | None]
    home_red: Mapped[int | None]
    away_red: Mapped[int | None]

    referee: Mapped[str | None] = mapped_column(String(100))
    external_id: Mapped[int | None] = mapped_column(unique=True)  # football-data.org id
    source: Mapped[str | None] = mapped_column(String(50))
