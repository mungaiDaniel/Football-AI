from decimal import Decimal

from sqlalchemy import Float, ForeignKey, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class MarketPrice(Base):
    __tablename__ = "market_prices"

    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"), index=True
    )
    market: Mapped[str] = mapped_column(String(50), index=True)
    selection: Mapped[str] = mapped_column(String(50))
    line: Mapped[Decimal | None] = mapped_column(Numeric(4, 2))
    probability: Mapped[float] = mapped_column(Float)
    fair_odds: Mapped[float | None] = mapped_column(Float)  # null when probability is 0
