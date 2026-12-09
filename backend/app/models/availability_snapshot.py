from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, SmallInteger, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class AvailabilitySnapshot(Base):
    """A player's availability as FPL reported it at `taken_at`. Append-only.

    A row is inserted only when status, chance or news differ from the player's latest row,
    so the table is a change history, not one row per player per run.
    """

    __tablename__ = "availability_snapshots"
    __table_args__ = (Index("ix_availability_player_taken", "player_id", "taken_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id", ondelete="CASCADE"))
    taken_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(1))  # a available, d doubtful, i injured, s suspended, u unavailable, n not in squad
    chance_this_round: Mapped[int | None] = mapped_column(SmallInteger)
    chance_next_round: Mapped[int | None] = mapped_column(SmallInteger)
    news: Mapped[str] = mapped_column(Text, default="", server_default="")
    news_added: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
