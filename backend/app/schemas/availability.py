from datetime import datetime

from pydantic import BaseModel


class PlayerAvailabilityOut(BaseModel):
    player_id: int
    name: str
    position: str
    status: str  # i | d | s
    status_label: str
    chance_this_round: int | None
    chance_next_round: int | None
    news: str
    news_added: datetime | None
    taken_at: datetime


class TeamAvailabilityOut(BaseModel):
    team_id: int
    team: str
    as_of: datetime | None  # when the newest snapshot among these players was taken
    players: list[PlayerAvailabilityOut]
