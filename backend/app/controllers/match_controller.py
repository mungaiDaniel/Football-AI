"""Results lists and the league table, both computed from finished matches."""

from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, aliased

from app.controllers.team_controller import require_season
from app.core.errors import NotFoundError
from app.models import Match, Odds, Team
from app.schemas.match import ClosingOdds1x2, MatchOut
from app.schemas.team import TableRow

# Which bookmaker's closing 1X2 price to show, in order of preference.
CLOSING_BOOKMAKER_PRIORITY = ("avg", "pinnacle", "b365", "max")


def _closing_1x2(db: Session, match_ids: list[int]) -> dict[int, ClosingOdds1x2]:
    """Best available closing 1X2 odds per match id (matches without any are absent)."""
    if not match_ids:
        return {}
    rows = db.execute(
        select(Odds.match_id, Odds.bookmaker, Odds.price_1, Odds.price_x, Odds.price_2).where(
            Odds.match_id.in_(match_ids),
            Odds.market == "1x2",
            Odds.timing == "closing",
            Odds.price_x.is_not(None),
        )
    )
    best: dict[int, tuple[int, ClosingOdds1x2]] = {}
    for match_id, bookmaker, p1, px, p2 in rows:
        if bookmaker not in CLOSING_BOOKMAKER_PRIORITY:
            continue
        rank = CLOSING_BOOKMAKER_PRIORITY.index(bookmaker)
        if match_id not in best or rank < best[match_id][0]:
            best[match_id] = (
                rank,
                ClosingOdds1x2(bookmaker=bookmaker, home=float(p1), draw=float(px), away=float(p2)),
            )
    return {match_id: odds for match_id, (_, odds) in best.items()}


def list_matches(
    db: Session, season: str | None, team_id: int | None, limit: int = 500
) -> list[MatchOut]:
    """Finished matches, newest first, optionally for one season and/or one team.

    Each result carries the closing 1X2 odds of the preferred bookmaker, or None.
    """
    if season is not None:
        require_season(db, season)
    if team_id is not None and db.get(Team, team_id) is None:
        raise NotFoundError(f"team {team_id} not found")

    home, away = aliased(Team), aliased(Team)
    stmt = (
        select(Match, home, away)
        .join(home, Match.home_team_id == home.id)
        .join(away, Match.away_team_id == away.id)
        .where(Match.status == "finished")
        .order_by(Match.date.desc(), Match.kickoff_utc.desc().nulls_last(), Match.id.desc())
        .limit(limit)
    )
    if season is not None:
        stmt = stmt.where(Match.season == season)
    if team_id is not None:
        stmt = stmt.where(or_(Match.home_team_id == team_id, Match.away_team_id == team_id))

    rows = db.execute(stmt).all()
    odds = _closing_1x2(db, [m.id for m, _, _ in rows])
    return [
        MatchOut(
            id=m.id,
            season=m.season,
            date=m.date,
            kickoff_utc=m.kickoff_utc,
            home_team_id=m.home_team_id,
            home_team=h.name,
            home_short_name=h.short_name,
            home_crest_url=h.crest_url,
            away_team_id=m.away_team_id,
            away_team=a.name,
            away_short_name=a.short_name,
            away_crest_url=a.crest_url,
            home_goals=m.home_goals,
            away_goals=m.away_goals,
            closing_odds=odds.get(m.id),
        )
        for m, h, a in rows
    ]


@dataclass
class _Tally:
    played: int = 0
    won: int = 0
    drawn: int = 0
    lost: int = 0
    goals_for: int = 0
    goals_against: int = 0

    def add(self, scored: int, conceded: int) -> None:
        self.played += 1
        self.goals_for += scored
        self.goals_against += conceded
        if scored > conceded:
            self.won += 1
        elif scored == conceded:
            self.drawn += 1
        else:
            self.lost += 1

    @property
    def points(self) -> int:
        return 3 * self.won + self.drawn


def build_table(
    results: Iterable[tuple[int, int, int, int]],
    names: dict[int, str],
    meta: dict[int, tuple[str | None, str | None]] | None = None,
) -> list[TableRow]:
    """Build a league table from (home_id, away_id, home_goals, away_goals) results.

    Ranked by points, then goal difference, then goals scored, then team name.
    `meta` optionally maps team id -> (short_name, crest_url).
    """
    meta = meta or {}
    tallies: dict[int, _Tally] = {}
    for home_id, away_id, home_goals, away_goals in results:
        tallies.setdefault(home_id, _Tally()).add(home_goals, away_goals)
        tallies.setdefault(away_id, _Tally()).add(away_goals, home_goals)

    ordered = sorted(
        tallies.items(),
        key=lambda kv: (
            -kv[1].points,
            -(kv[1].goals_for - kv[1].goals_against),
            -kv[1].goals_for,
            names.get(kv[0], ""),
        ),
    )
    return [
        TableRow(
            position=position,
            team_id=team_id,
            team=names.get(team_id, str(team_id)),
            short_name=meta.get(team_id, (None, None))[0],
            crest_url=meta.get(team_id, (None, None))[1],
            played=t.played,
            won=t.won,
            drawn=t.drawn,
            lost=t.lost,
            goals_for=t.goals_for,
            goals_against=t.goals_against,
            goal_difference=t.goals_for - t.goals_against,
            points=t.points,
        )
        for position, (team_id, t) in enumerate(ordered, start=1)
    ]


def league_table(db: Session, season: str) -> list[TableRow]:
    """League table for a season from its finished matches."""
    require_season(db, season)
    results = db.execute(
        select(Match.home_team_id, Match.away_team_id, Match.home_goals, Match.away_goals).where(
            Match.season == season, Match.status == "finished"
        )
    ).all()
    team_ids = {t for h, a, _, _ in results for t in (h, a)}
    teams = db.scalars(select(Team).where(Team.id.in_(team_ids))).all()
    names = {t.id: t.name for t in teams}
    meta = {t.id: (t.short_name, t.crest_url) for t in teams}
    return build_table(((h, a, hg, ag) for h, a, hg, ag in results), names, meta)
