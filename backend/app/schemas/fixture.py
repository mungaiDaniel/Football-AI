from datetime import date, datetime

from pydantic import BaseModel


class FixtureOut(BaseModel):
    id: int
    season: str
    date: date  # UK local date
    kickoff_utc: datetime | None
    home_team_id: int
    home_team: str
    home_short_name: str | None
    home_crest_url: str | None
    away_team_id: int
    away_team: str
    away_short_name: str | None
    away_crest_url: str | None


class SyncReportOut(BaseModel):
    season: str
    fetched: int
    inserted: int
    scores_filled: int
    rescheduled: int
    linked: int
    unchanged: int
    crests_updated: int
    skipped: list[str]
