from datetime import date, datetime
from typing import Any

from pydantic import BaseModel

from app.schemas.market import MarketComparisonOut
from app.schemas.fixture import FixtureOut


class PriceOut(BaseModel):
    probability: float
    fair_odds: float | None  # no-margin decimal odds; null when the probability is 0


class Result1x2Out(BaseModel):
    home: PriceOut
    draw: PriceOut
    away: PriceOut


class OverUnderOut(BaseModel):
    line: float
    over: PriceOut
    under: PriceOut


class BttsOut(BaseModel):
    yes: PriceOut
    no: PriceOut


class ScoreProbOut(BaseModel):
    score: str  # "2-1" (home-away)
    probability: float


class PredictionSummaryOut(BaseModel):
    prediction_id: int
    model_run_id: int
    predicted_at: datetime
    exp_home_goals: float
    exp_away_goals: float
    result_1x2: Result1x2Out
    over_under_25: OverUnderOut
    btts: BttsOut
    top_scores: list[ScoreProbOut]


class UpcomingPredictionOut(BaseModel):
    fixture: FixtureOut
    prediction: PredictionSummaryOut | None  # null until a refresh has covered this fixture
    market: MarketComparisonOut | None = None  # model vs margin-free market; null without pre-match odds


class MatchBriefOut(BaseModel):
    id: int
    season: str
    date: date
    kickoff_utc: datetime | None
    status: str
    home_team: str
    home_short_name: str | None
    home_crest_url: str | None
    away_team: str
    away_short_name: str | None
    away_crest_url: str | None
    home_goals: int | None
    away_goals: int | None


class MarketLineOut(BaseModel):
    selection: str
    line: float | None
    probability: float
    fair_odds: float | None


class BookOddsOut(BaseModel):
    """One stored bookmaker price row for the match (decimal odds, margin included)."""

    bookmaker: str  # "avg" | "max" | "b365" | "pinnacle"
    market: str  # "1x2" | "ou25" | "ah"
    timing: str  # "pre" | "closing"
    line: float | None  # Asian handicap line (home side); null otherwise
    price_1: float | None  # home / over / AH home
    price_x: float | None  # draw (1x2 only)
    price_2: float | None  # away / under / AH away


class PredictionDetailOut(BaseModel):
    match: MatchBriefOut
    prediction_id: int
    model_run_id: int
    predicted_at: datetime
    trained_up_to: date | None
    xi: float | None
    exp_home_goals: float
    exp_away_goals: float
    ht_exp_home_goals: float | None
    ht_exp_away_goals: float | None
    score_grid: list[list[float]]  # score_grid[h][a] = P(home h, away a), goals 0..10
    markets: dict[str, list[MarketLineOut]]  # grouped by market name
    odds: list[BookOddsOut]  # bookmaker prices we hold for this match (empty for most fixtures)
    comparison: MarketComparisonOut | None = None  # model vs margin-free pre-match market


class HistoryRowOut(BaseModel):
    match: MatchBriefOut
    prediction_id: int
    predicted_at: datetime
    exp_home_goals: float
    exp_away_goals: float
    result_1x2: Result1x2Out
    outcome: str  # "home" | "draw" | "away"
    rps_model: float
    rps_market: float | None  # margin-free closing odds, once the CSV has them


class RefreshReportOut(BaseModel):
    created: bool  # false: nothing changed since the last run, so no new run was made
    model_run_id: int
    fixtures_predicted: int
    market_rows: int
    n_matches: int
    trained_up_to: date | None
    xi: float
    message: str


class LiveSeriesPoint(BaseModel):
    date: date
    matches: int
    model_rps: float
    market_rps: float


class LiveRecordOut(BaseModel):
    started: date | None  # day the first live prediction was made
    first_match_scored: date | None
    predictions_made: int  # fixtures with a live prediction (finished or not)
    pending: int  # predicted fixtures not yet played
    matches_scored: int  # finished matches with a pre-kickoff prediction
    matches_with_market: int  # ...of which the margin-free closing odds are also available
    model_rps_all: float | None  # model over every scored match
    model_rps: float | None  # model, matches with closing odds only (like for like)
    market_rps: float | None
    rps_diff: float | None  # model - market, negative = model better
    rps_diff_se: float | None
    series: list[LiveSeriesPoint]  # running RPS on the like-for-like matches
    backtest_verdict: dict[str, Any] | None  # the stored hold-out verdict, for context
    note: str
    challenger: "LiveRecordOut | None" = None  # the challenger model's own record (from its own start date)
    versus: "VersusOut | None" = None  # challenger vs live model on matches both predicted


class VersusOut(BaseModel):
    matches: int  # played matches both models predicted before kickoff
    live_rps: float | None
    challenger_rps: float | None
    rps_diff: float | None  # challenger - live, negative = challenger better
    rps_diff_se: float | None
    note: str


LiveRecordOut.model_rebuild()
