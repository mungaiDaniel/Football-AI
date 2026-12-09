from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class MatchWeather(Base):
    """Weather at a match's kick-off (Open-Meteo reanalysis) at the home club's stadium."""

    __tablename__ = "match_weather"

    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), primary_key=True)
    temperature_c: Mapped[float] = mapped_column(Float)
    rain_mm: Mapped[float] = mapped_column(Float)  # precipitation over the two hours from kick-off
    wind_kmh: Mapped[float] = mapped_column(Float)  # 10 m wind speed in the kick-off hour
    kickoff_assumed: Mapped[bool] = mapped_column(Boolean, default=False)  # True: 15:00 UK assumed
    source: Mapped[str] = mapped_column(String(30), default="open-meteo")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
