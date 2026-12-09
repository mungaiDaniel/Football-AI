from datetime import date, datetime

from pydantic import BaseModel


class ClosingOdds1x2(BaseModel):
    bookmaker: str
    home: float
    draw: float
    away: float


class MatchOut(BaseModel):
    id: int
    season: str
    date: date
    kickoff_utc: datetime | None
    home_team_id: int
    home_team: str
    home_short_name: str | None
    home_crest_url: str | None
    away_team_id: int
    away_team: str
    away_short_name: str | None
    away_crest_url: str | None
    home_goals: int
    away_goals: int
    closing_odds: ClosingOdds1x2 | None
