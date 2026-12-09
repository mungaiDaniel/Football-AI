"""FPL availability snapshots, tested against a recorded bootstrap-static response.

tests/fixtures/fpl_bootstrap_sample.json is the real response (9 Dec 2026), trimmed to the
20 teams and 10 players covering every status seen. Never a live call.
"""

import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.controllers import availability_controller as ac
from app.core.database import get_db
from app.main import app
from app.models import AvailabilitySnapshot, Player, Team
from app.services import fpl_api
from app.services.team_names import canonical_name

SAMPLE = json.loads((Path(__file__).parent / "fixtures" / "fpl_bootstrap_sample.json").read_text(encoding="utf-8"))
T0 = datetime(2026, 12, 9, 7, 0, tzinfo=timezone.utc)


def feed() -> dict:
    return copy.deepcopy(SAMPLE)


def fpl_id(feed_: dict, web_name_part: str) -> int:
    return next(e["id"] for e in feed_["elements"] if web_name_part in e["second_name"])


def element(feed_: dict, second_name_part: str) -> dict:
    return next(e for e in feed_["elements"] if second_name_part in e["second_name"])


def team_named(db: Session, name: str) -> Team:
    return db.scalar(select(Team).where(Team.name == name))


@pytest.fixture
def clean(db: Session) -> Session:
    """A database with the 20 clubs and no players or snapshots (all rolled back after the test)."""
    db.execute(delete(AvailabilitySnapshot))
    db.execute(delete(Player))
    for t in SAMPLE["teams"]:
        name = canonical_name(t["name"])
        team = team_named(db, name)
        if team is None:
            db.add(Team(name=name))
        else:  # a real run already recorded FPL's spellings; start from before that
            team.aliases = [a for a in (team.aliases or []) if a != t["name"]]
    db.flush()
    return db


def snapshots(db: Session) -> list[AvailabilitySnapshot]:
    return list(db.scalars(select(AvailabilitySnapshot).order_by(AvailabilitySnapshot.id)))


# ------------------------------------------------------------------ the first snapshot


def test_first_run_stores_every_player_with_its_status_and_adds_fpl_aliases(clean: Session) -> None:
    r = ac.take_snapshot(clean, feed(), now=lambda: T0)
    assert (r.players, r.new_players, r.inserted, r.unchanged, r.unmapped_teams) == (10, 10, 10, 0, [])
    assert r.aliases_added  # at least the clubs FPL abbreviates
    saka = clean.scalar(select(Player).where(Player.name == "Bukayo Saka"))
    assert saka.position == "MID" and saka.team_id == team_named(clean, "Arsenal").id
    row = clean.scalar(select(AvailabilitySnapshot).where(AvailabilitySnapshot.player_id == saka.id))
    assert (row.status, row.chance_this_round, row.chance_next_round) == ("i", 0, 0)
    assert row.news == "Thigh injury - Expected back 20 Dec" and row.taken_at == T0
    assert row.news_added == datetime(2026, 10, 21, 20, 30, 9, 540957, tzinfo=timezone.utc)
    # a missing chance stays null, it is not turned into 100 or 0
    kepa = clean.scalar(select(Player).where(Player.name.like("Kepa%")))
    kepa_row = clean.scalar(select(AvailabilitySnapshot).where(AvailabilitySnapshot.player_id == kepa.id))
    assert kepa_row.chance_this_round is None and kepa_row.news_added is None
    # FPL's own spellings are recorded as aliases of our canonical names
    assert "Man City" in team_named(clean, "Manchester City").aliases
    assert "Spurs" in team_named(clean, "Tottenham Hotspur").aliases
    assert "Arsenal" not in (team_named(clean, "Arsenal").aliases or [])
    assert "Man Utd" in team_named(clean, "Manchester United").aliases


def test_a_second_run_with_nothing_new_adds_no_rows(clean: Session) -> None:
    ac.take_snapshot(clean, feed(), now=lambda: T0)
    r = ac.take_snapshot(clean, feed(), now=lambda: T0 + timedelta(days=1))
    assert (r.inserted, r.unchanged, r.new_players, r.aliases_added) == (0, 10, 0, [])
    assert len(snapshots(clean)) == 10


# ------------------------------------------------------------------ append-only change history


def test_a_change_appends_a_row_and_keeps_the_old_one(clean: Session) -> None:
    ac.take_snapshot(clean, feed(), now=lambda: T0)
    later = feed()
    saka = element(later, "Saka")
    saka.update(status="d", chance_of_playing_this_round=50, chance_of_playing_next_round=75,
                news="Thigh injury - 50% chance of playing", news_added="2026-12-10T10:00:00Z")
    r = ac.take_snapshot(clean, later, now=lambda: T0 + timedelta(days=1))
    assert (r.inserted, r.unchanged) == (1, 9)
    rows = [s for s in snapshots(clean) if s.player_id == clean.scalar(select(Player.id).where(Player.name == "Bukayo Saka"))]
    assert [(s.status, s.chance_this_round) for s in rows] == [("i", 0), ("d", 50)]  # history kept, in order
    assert rows[1].taken_at == T0 + timedelta(days=1)


@pytest.mark.parametrize("change", [
    {"status": "a"},
    {"chance_of_playing_this_round": 25},
    {"chance_of_playing_next_round": 50},
    {"news": "Thigh injury - Expected back 27 Dec"},
])
def test_each_tracked_field_triggers_a_new_row(clean: Session, change: dict) -> None:
    ac.take_snapshot(clean, feed(), now=lambda: T0)
    later = feed()
    element(later, "Saka").update(change)
    assert ac.take_snapshot(clean, later, now=lambda: T0 + timedelta(days=1)).inserted == 1


def test_a_new_news_timestamp_alone_is_not_a_change(clean: Session) -> None:
    ac.take_snapshot(clean, feed(), now=lambda: T0)
    later = feed()
    element(later, "Saka")["news_added"] = "2026-12-11T10:00:00Z"
    assert ac.take_snapshot(clean, later, now=lambda: T0 + timedelta(days=1)).inserted == 0


def test_a_player_who_changes_club_is_moved_not_duplicated(clean: Session) -> None:
    ac.take_snapshot(clean, feed(), now=lambda: T0)
    later = feed()
    element(later, "Tzimas")["team"] = next(t["id"] for t in later["teams"] if t["name"] == "Chelsea")
    r = ac.take_snapshot(clean, later, now=lambda: T0 + timedelta(days=1))
    assert (r.moved_players, r.new_players, r.inserted) == (1, 0, 0)
    tzimas = clean.scalar(select(Player).where(Player.name == "Stefanos Tzimas"))
    assert tzimas.team_id == team_named(clean, "Chelsea").id
    assert len(list(clean.scalars(select(Player).where(Player.fpl_id == tzimas.fpl_id)))) == 1


def test_players_of_a_club_we_cannot_map_are_skipped_and_reported(clean: Session) -> None:
    f = feed()
    next(t for t in f["teams"] if t["name"] == "Brighton")["name"] = "Atlantis Rovers"
    r = ac.take_snapshot(clean, f, now=lambda: T0)
    assert r.unmapped_teams == ["Atlantis Rovers"]
    assert r.players == 8 and r.inserted == 8  # Tzimas and Andres (Brighton) are skipped, not guessed
    assert clean.scalar(select(Player).where(Player.name == "Stefanos Tzimas")) is None


# ------------------------------------------------------------------ current availability per team


def test_team_list_has_injured_doubtful_suspended_only_newest_status_wins(clean: Session) -> None:
    ac.take_snapshot(clean, feed(), now=lambda: T0)
    arsenal = team_named(clean, "Arsenal")
    team, rows = ac.team_availability(clean, arsenal.id)
    assert [p.name for p, _ in rows] == ["Bukayo Saka", "Martín Zubimendi Ibáñez"]  # not Raya (a) or Martinelli (u)
    brighton = team_named(clean, "Brighton & Hove Albion")
    _, rows = ac.team_availability(clean, brighton.id)
    assert [(p.name, s.status) for p, s in rows] == [("Stefanos Tzimas", "d"), ("José María Andrés Baixauli", "s")]

    later = feed()
    element(later, "Saka").update(status="a", chance_of_playing_this_round=100, chance_of_playing_next_round=100, news="")
    ac.take_snapshot(clean, later, now=lambda: T0 + timedelta(days=1))
    _, rows = ac.team_availability(clean, arsenal.id)
    assert [p.name for p, _ in rows] == ["Martín Zubimendi Ibáñez"]  # Saka is back


def test_unknown_team_is_not_found(clean: Session) -> None:
    with pytest.raises(ac.NotFoundError):
        ac.team_availability(clean, 987654321)


@pytest.fixture
def client(db: Session):
    app.dependency_overrides[get_db] = lambda: db
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_availability_endpoint(client: TestClient, clean: Session) -> None:
    ac.take_snapshot(clean, feed(), now=lambda: T0)
    arsenal = team_named(clean, "Arsenal")
    body = client.get(f"/api/teams/{arsenal.id}/availability").json()
    assert body["team"] == "Arsenal" and body["as_of"] == "2026-12-09T07:00:00Z"
    saka = next(p for p in body["players"] if p["name"] == "Bukayo Saka")
    assert saka["status"] == "i" and saka["status_label"] == "Injured" and saka["position"] == "MID"
    assert saka["chance_this_round"] == 0 and saka["news"].startswith("Thigh injury")
    # a club with nobody listed gives an empty list, not an error
    liverpool = team_named(clean, "Liverpool")
    assert client.get(f"/api/teams/{liverpool.id}/availability").json()["players"] == []
    assert client.get("/api/teams/987654321/availability").status_code == 404


# ------------------------------------------------------------------ the FPL client


def mock_client(handler) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return httpx.Client(transport=httpx.MockTransport(wrapped)), seen


def test_one_request_with_a_clear_user_agent_then_the_cache_for_an_hour(tmp_path: Path) -> None:
    client, seen = mock_client(lambda r: httpx.Response(200, json=SAMPLE))
    now = [1000.0]
    kw = dict(client=client, directory=tmp_path, clock=lambda: now[0])
    first = fpl_api.fetch_bootstrap(**kw)
    now[0] += 3599
    again = fpl_api.fetch_bootstrap(**kw)
    assert first == again == SAMPLE and len(seen) == 1
    assert str(seen[0].url) == "https://fantasy.premierleague.com/api/bootstrap-static/"
    agent = seen[0].headers["user-agent"]
    assert agent.startswith("football-ai-research") and "python" not in agent.lower() and "httpx" not in agent.lower()
    now[0] += 2  # now over an hour old
    fpl_api.fetch_bootstrap(**kw)
    assert len(seen) == 2


@pytest.mark.parametrize("response", [
    httpx.Response(503, text="unavailable"),
    httpx.Response(429, text="slow down"),
    httpx.Response(200, text="<html>The game is being updated.</html>"),  # maintenance page, status 200
    httpx.Response(200, json={"detail": "something else"}),
])
def test_bad_responses_are_reported_and_never_cached(tmp_path: Path, response: httpx.Response) -> None:
    client, seen = mock_client(lambda r: response)
    with pytest.raises(fpl_api.FplApiError):
        fpl_api.fetch_bootstrap(client=client, directory=tmp_path)
    assert not (tmp_path / "fpl_bootstrap.json").exists()


def test_network_failure_is_reported(tmp_path: Path) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    client, _ = mock_client(boom)
    with pytest.raises(fpl_api.FplApiError, match="could not reach FPL"):
        fpl_api.fetch_bootstrap(client=client, directory=tmp_path)


# ------------------------------------------------------------------ match context (Step 13b)


def test_match_context_combines_injuries_and_latest_headlines(clean: Session, client: TestClient, tmp_path: Path) -> None:
    from app.controllers import context_controller as cc
    from app.models import Match
    from datetime import date

    ac.take_snapshot(clean, feed(), now=lambda: T0)
    arsenal, brighton = team_named(clean, "Arsenal"), team_named(clean, "Brighton & Hove Albion")
    m = Match(season="2099-2100", date=date(2100, 1, 1), status="scheduled", home_team_id=arsenal.id, away_team_id=brighton.id)
    clean.add(m)
    clean.flush()

    seen = []

    def latest(tag: str, n: int) -> list[dict]:
        seen.append((tag, n))
        return [{"title": f"{tag} headline {i}", "url": f"https://www.theguardian.com/{tag}/{i}",
                 "published": T0 - timedelta(days=i)} for i in range(n)]

    ctx = cc.match_context(clean, m.id, latest)
    assert seen == [("football/arsenal", 3), ("football/brighton-and-hove-albion", 3)]
    assert [p["name"] for p in ctx["home"]["unavailable"]] == ["Bukayo Saka", "Martín Zubimendi Ibáñez"]
    assert [p["status"] for p in ctx["away"]["unavailable"]] == ["d", "s"]
    assert len(ctx["home"]["headlines"]) == 3 and ctx["headlines_available"] is True

    quiet = cc.match_context(clean, m.id, lambda tag, n: [])  # no Guardian cache yet
    assert quiet["headlines_available"] is False and quiet["home"]["unavailable"]

    api = client.get(f"/api/matches/{m.id}/context")
    assert api.status_code == 200
    body = api.json()
    assert body["match_id"] == m.id and body["home"]["team"] == "Arsenal" and body["away"]["team"] == "Brighton & Hove Albion"
    assert isinstance(body["headlines_available"], bool)  # depends on whether a real Guardian cache exists
    assert client.get("/api/matches/987654321/context").status_code == 404


def test_latest_articles_reads_only_the_newest_cached_months(tmp_path: Path) -> None:
    from app.services import guardian_api as g
    import json as _json

    def put(month: str, items: list[tuple[str, str]]) -> None:
        folder = tmp_path / "football_arsenal" / month
        folder.mkdir(parents=True)
        results = [{"id": t, "webTitle": t, "webUrl": f"https://x/{t}", "webPublicationDate": d} for d, t in items]
        (folder / "page-1.json").write_text(_json.dumps({"results": results, "pages": 1}), encoding="utf-8")

    put("2026-10", [("2026-10-05T10:00:00Z", "old")])
    put("2026-12", [("2026-12-01T10:00:00Z", "a"), ("2026-12-05T10:00:00Z", "b"), ("2026-12-20T10:00:00Z", "future")])
    put("2026-11", [("2026-11-30T10:00:00Z", "c")])
    now = datetime(2026, 12, 9, tzinfo=timezone.utc)
    got = g.latest_articles("football/arsenal", 3, directory=tmp_path, now=now)
    assert [a["title"] for a in got] == ["b", "a", "c"]  # newest first; the future one is ignored; October not needed
    assert g.latest_articles("football/chelsea", 3, directory=tmp_path, now=now) == []
