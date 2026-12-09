from sqlalchemy import ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class Player(Base):
    """A Premier League player as listed by the Fantasy Premier League API."""

    __tablename__ = "players"

    id: Mapped[int] = mapped_column(primary_key=True)
    fpl_id: Mapped[int] = mapped_column(Integer, unique=True)
    name: Mapped[str] = mapped_column(String(120))
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    position: Mapped[str] = mapped_column(String(3))  # GKP | DEF | MID | FWD
