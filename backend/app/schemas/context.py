from datetime import datetime

from pydantic import BaseModel

from app.schemas.availability import PlayerAvailabilityOut


class HeadlineOut(BaseModel):
    title: str
    url: str
    published: datetime


class TeamContextOut(BaseModel):
    team_id: int
    team: str
    unavailable: list[PlayerAvailabilityOut]
    availability_as_of: datetime | None
    headlines: list[HeadlineOut]


class MatchContextOut(BaseModel):
    """Background shown next to a prediction. It is NOT an input to the model."""

    match_id: int
    home: TeamContextOut
    away: TeamContextOut
    headlines_available: bool  # False when no Guardian articles are cached at all
