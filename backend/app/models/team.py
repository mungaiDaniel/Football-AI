from sqlalchemy import String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class Team(Base):
    __tablename__ = "teams"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    short_name: Mapped[str | None] = mapped_column(String(20))
    aliases: Mapped[list[str]] = mapped_column(JSONB, default=list, server_default="[]")
    # Image URL from football-data.org; null for teams the API does not know (we never
    # store or draw crests ourselves).
    crest_url: Mapped[str | None] = mapped_column(String(300))
