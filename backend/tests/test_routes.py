from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.controllers.match_controller import build_table
from app.core.database import get_db
from app.main import app
from app.models import Match, Odds, Team

SEASON = "1999-2000"  # no real data uses this label; everything is rolled back anyway


@pytest.fixture
def client(db: Session):
    app.dependency_overrides[get_db] = lambda: db
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def data(db: Session) -> dict[str, Team]:
    """Four teams and five matches (one unplayed) with a hand-computed table.

    A 2-0 B, C 1-1 D, B 0-3 C, A 1-1 D, D v A (scheduled)
    A: P2 W1 D1 GF3 GA1 Pts4 | C: P2 W1 D1 GF4 GA1 Pts4 | D: P2 D2 Pts2 | B: P2 L2 Pts0
    """
    # Team D has no crest (e.g. relegated long ago): its crest_url stays null.
    teams = {
        n: Team(
            name=f"Test {n}",
            short_name=f"T{n}X",
            crest_url=None if n == "D" else f"https://crests.example.test/{n}.png",
        )
        for n in "ABCD"
    }
    db.add_all(teams.values())
    db.flush()

    def match(day: int, home: str, away: str, score: tuple[int, int] | None) -> Match:
        m = Match(
            season=SEASON,
            date=date(1999, 8, day),
            home_team_id=teams[home].id,
            away_team_id=teams[away].id,
            status="finished" if score else "scheduled",
            home_goals=score[0] if score else None,
            away_goals=score[1] if score else None,
        )
        db.add(m)
        return m

    m1 = match(1, "A", "B", (2, 0))
    m2 = match(8, "C", "D", (1, 1))
    m3 = match(15, "B", "C", (0, 3))
    match(22, "A", "D", (1, 1))
    match(29, "D", "A", None)
    db.flush()

    def odds(m: Match, book: str, timing: str, h: str, d: str, a: str) -> Odds:
        return Odds(
            match_id=m.id, bookmaker=book, market="1x2", timing=timing,
            price_1=Decimal(h), price_x=Decimal(d), price_2=Decimal(a),
        )

    db.add_all(
        [
            odds(m1, "pinnacle", "closing", "1.5", "4", "6"),  # only pinnacle closing
            odds(m2, "avg", "pre", "2", "3", "4"),  # pre-match only -> no closing odds
            odds(m3, "pinnacle", "closing", "9", "9", "9"),
            odds(m3, "avg", "closing", "5", "3.8", "1.7"),  # avg preferred over pinnacle
        ]
    )
    db.flush()
    return teams


# ------------------------------------------------------------------ seasons / teams


def test_seasons_lists_newest_first(client: TestClient, data) -> None:
    resp = client.get("/api/seasons")
    assert resp.status_code == 200
    seasons = resp.json()
    assert SEASON in seasons
    assert seasons == sorted(seasons, reverse=True)


def test_teams_in_season(client: TestClient, data) -> None:
    resp = client.get("/api/teams", params={"season": SEASON})
    assert resp.status_code == 200
    assert [t["name"] for t in resp.json()] == ["Test A", "Test B", "Test C", "Test D"]
    assert set(resp.json()[0]) == {"id", "name", "short_name", "crest_url"}
    crests = {t["name"]: t["crest_url"] for t in resp.json()}
    assert crests["Test A"] == "https://crests.example.test/A.png"
    assert crests["Test D"] is None  # no crest stays null


def test_teams_unknown_and_invalid_season(client: TestClient, data) -> None:
    assert client.get("/api/teams", params={"season": "1888-1889"}).status_code == 404
    assert client.get("/api/teams", params={"season": "nope"}).status_code == 422
    assert client.get("/api/teams").status_code == 422


# ------------------------------------------------------------------ matches


def test_matches_newest_first_and_finished_only(client: TestClient, data) -> None:
    resp = client.get("/api/matches", params={"season": SEASON})
    assert resp.status_code == 200
    rows = resp.json()
    assert [r["date"] for r in rows] == ["1999-08-22", "1999-08-15", "1999-08-08", "1999-08-01"]
    latest = rows[0]
    assert (latest["home_team"], latest["away_team"]) == ("Test A", "Test D")
    assert (latest["home_goals"], latest["away_goals"]) == (1, 1)
    # crest and short name fields for both teams; D has no crest
    assert latest["home_short_name"] == "TAX"
    assert latest["home_crest_url"] == "https://crests.example.test/A.png"
    assert latest["away_short_name"] == "TDX"
    assert latest["away_crest_url"] is None


def test_matches_closing_odds(client: TestClient, data) -> None:
    rows = {r["date"]: r for r in client.get("/api/matches", params={"season": SEASON}).json()}
    assert rows["1999-08-15"]["closing_odds"] == {
        "bookmaker": "avg", "home": 5.0, "draw": 3.8, "away": 1.7,
    }
    assert rows["1999-08-01"]["closing_odds"]["bookmaker"] == "pinnacle"
    assert rows["1999-08-08"]["closing_odds"] is None  # only pre-match odds exist
    assert rows["1999-08-22"]["closing_odds"] is None  # no odds at all


def test_matches_team_filter(client: TestClient, data) -> None:
    team_a = data["A"].id
    rows = client.get("/api/matches", params={"season": SEASON, "team": team_a}).json()
    assert [r["date"] for r in rows] == ["1999-08-22", "1999-08-01"]
    assert client.get("/api/matches", params={"team": 99999999}).status_code == 404


def test_matches_limit_and_unknown_season(client: TestClient, data) -> None:
    rows = client.get("/api/matches", params={"season": SEASON, "limit": 2}).json()
    assert len(rows) == 2
    assert client.get("/api/matches", params={"season": "1888-1889"}).status_code == 404
    assert client.get("/api/matches", params={"limit": 0}).status_code == 422


# ------------------------------------------------------------------ table


def test_table(client: TestClient, data) -> None:
    resp = client.get("/api/table", params={"season": SEASON})
    assert resp.status_code == 200
    rows = resp.json()
    # C and A tie on 4 points; C wins on goal difference (+3 v +2)
    assert [(r["position"], r["team"]) for r in rows] == [
        (1, "Test C"), (2, "Test A"), (3, "Test D"), (4, "Test B"),
    ]
    c, a, d, b = rows
    assert (c["short_name"], c["crest_url"]) == ("TCX", "https://crests.example.test/C.png")
    assert (d["short_name"], d["crest_url"]) == ("TDX", None)
    assert (c["played"], c["won"], c["drawn"], c["lost"]) == (2, 1, 1, 0)
    assert (c["goals_for"], c["goals_against"], c["goal_difference"], c["points"]) == (4, 1, 3, 4)
    assert (a["goals_for"], a["goals_against"], a["goal_difference"], a["points"]) == (3, 1, 2, 4)
    assert (d["drawn"], d["points"]) == (2, 2)
    assert (b["lost"], b["goal_difference"], b["points"]) == (2, -5, 0)


def test_table_unknown_season(client: TestClient, data) -> None:
    assert client.get("/api/table", params={"season": "1888-1889"}).status_code == 404


def test_build_table_tiebreaks() -> None:
    names = {1: "Zeta", 2: "Alpha", 3: "Mid"}
    # all three finish level on points, GD and GF -> ordered by name
    rows = build_table([(1, 2, 1, 1), (2, 3, 1, 1), (3, 1, 1, 1)], names)
    assert [r.team for r in rows] == ["Alpha", "Mid", "Zeta"]
    assert build_table([], names) == []
