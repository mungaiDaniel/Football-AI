from datetime import datetime

from pydantic import BaseModel


class InjuredPlayerOut(BaseModel):
    player_id: int
    name: str
    position: str
    status: str  # i | d | s
    status_label: str
    chance_this_round: int | None
    chance_next_round: int | None
    news: str
    news_added: datetime | None  # when the FPL feed says the news line was written
    last_change_at: datetime  # when we last saw the status, chance or news line change
    status_changed_at: datetime | None  # when it entered this status; None if it has had it since we began tracking
    recently_changed: bool  # entered this status within the last 48 hours


class ClubInjuriesOut(BaseModel):
    team_id: int
    team: str
    short_name: str | None
    crest_url: str | None
    players: list[InjuredPlayerOut]


class SnapshotStatusOut(BaseModel):
    ok: bool  # False when the latest FPL download failed
    last_success: datetime | None  # last time the feed was read successfully
    last_attempt: datetime | None
    error: str | None


class InjuriesNewsOut(BaseModel):
    """Injured, doubtful and suspended players of every current club, from the latest FPL snapshot."""

    as_of: datetime | None  # the newest snapshot among all clubs
    highlight_hours: int
    clubs: list[ClubInjuriesOut]
    snapshot: SnapshotStatusOut


class ArticleOut(BaseModel):
    team_id: int
    team: str
    short_name: str | None
    crest_url: str | None
    title: str
    url: str  # a link to the Guardian
    published: datetime


class HeadlinesNewsOut(BaseModel):
    """The latest Guardian articles per club (live blogs and match reports left out), newest first."""

    latest_fetch: datetime | None  # when the cache was last refreshed
    articles: list[ArticleOut]
