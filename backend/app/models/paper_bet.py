from datetime import datetime
from decimal import Decimal

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Numeric, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class PaperBet(Base):
    """A hypothetical 1-unit bet. Nothing is ever placed anywhere: this is bookkeeping only."""

    __tablename__ = "paper_bets"
    __table_args__ = (
        UniqueConstraint("match_id", "model_name", "market", "selection", name="uq_paper_bet"),
        CheckConstraint("market IN ('1x2', 'ou25')", name="ck_paper_bet_market"),
        CheckConstraint("status IN ('open', 'settled')", name="ck_paper_bet_status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), index=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id", ondelete="CASCADE"))
    model_name: Mapped[str] = mapped_column(String(50), index=True)  # dc_live | dc_sot_live
    market: Mapped[str] = mapped_column(String(10))  # 1x2 | ou25
    selection: Mapped[str] = mapped_column(String(10))  # home | draw | away | over | under
    model_prob: Mapped[float] = mapped_column(Float)
    odds_taken: Mapped[Decimal] = mapped_column(Numeric(8, 3))  # best pre-match price at that time
    odds_bookmaker: Mapped[str] = mapped_column(String(10))
    placed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    status: Mapped[str] = mapped_column(String(10), default="open", server_default="open")
    won: Mapped[bool | None] = mapped_column()
    profit: Mapped[float | None] = mapped_column(Float)  # units: odds - 1 if won, else -1
    closing_odds: Mapped[Decimal | None] = mapped_column(Numeric(8, 3))  # best closing price (same basis as odds_taken)
    clv: Mapped[float | None] = mapped_column(Float)  # odds_taken / closing_odds - 1
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
