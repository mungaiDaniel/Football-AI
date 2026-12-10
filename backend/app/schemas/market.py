from datetime import datetime

from pydantic import BaseModel


class ComparisonRow(BaseModel):
    market: str  # 1x2 | ou25
    selection: str  # home | draw | away | over | under
    model_prob: float
    market_prob: float  # margin-free (power method) from the latest pre-match average price
    difference: float  # model_prob - market_prob


class MarketComparisonOut(BaseModel):
    """Model vs market for one match. The market side is context, not an input to the model."""

    source: str  # which odds the market side comes from
    margin_1x2: float | None  # bookmaker margin removed from the 1X2 prices
    rows: list[ComparisonRow]


class PaperBetOut(BaseModel):
    id: int
    match_id: int
    date: str
    home_team: str
    away_team: str
    model: str
    market: str
    selection: str
    model_prob: float
    odds_taken: float
    odds_bookmaker: str
    placed_at: datetime
    status: str
    won: bool | None
    profit: float | None
    closing_odds: float | None
    clv: float | None


class PaperSummaryOut(BaseModel):
    model: str  # dc_live | dc_sot_live
    label: str
    bets: int
    settled: int
    open: int
    profit: float
    roi: float | None
    avg_clv: float | None
    clv_se: float | None
    clv_bets: int
    verdict: str
    profit_series: list[float]  # cumulative profit after each settled bet, in match order


class PaperBetsOut(BaseModel):
    """Hypothetical 1-unit bets only. Nothing is ever placed with a bookmaker."""

    rule: str
    summaries: list[PaperSummaryOut]
    bets: list[PaperBetOut]  # newest first
