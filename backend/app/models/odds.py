from decimal import Decimal

from sqlalchemy import CheckConstraint, ForeignKey, Numeric, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class Odds(Base):
    __tablename__ = "odds"
    __table_args__ = (
        UniqueConstraint(
            "match_id", "bookmaker", "market", "timing", name="uq_odds_match_book_market_timing"
        ),
        CheckConstraint("bookmaker IN ('avg', 'max', 'b365', 'pinnacle')", name="ck_odds_bookmaker"),
        CheckConstraint("market IN ('1x2', 'ou25', 'ah')", name="ck_odds_market"),
        CheckConstraint("timing IN ('pre', 'closing')", name="ck_odds_timing"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), index=True)
    bookmaker: Mapped[str] = mapped_column(String(10))
    market: Mapped[str] = mapped_column(String(10))
    timing: Mapped[str] = mapped_column(String(10))
    line: Mapped[Decimal | None] = mapped_column(Numeric(4, 2))
    # 1x2: home/draw/away. ou25: over(1)/under(2). ah: home(1)/away(2); price_x unused.
    price_1: Mapped[Decimal | None] = mapped_column(Numeric(8, 3))
    price_x: Mapped[Decimal | None] = mapped_column(Numeric(8, 3))
    price_2: Mapped[Decimal | None] = mapped_column(Numeric(8, 3))
