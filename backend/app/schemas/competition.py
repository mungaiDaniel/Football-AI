from pydantic import BaseModel


class CompetitionOut(BaseModel):
    name: str
    code: str
    emblem_url: str | None  # image URL from football-data.org; null until a sync has run
    current_season: str  # e.g. "2026-2027"
