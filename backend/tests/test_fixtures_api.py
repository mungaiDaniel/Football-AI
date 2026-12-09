"""football-data.org client, sync logic and fixture routes — all against a recorded response."""

import copy
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from app.controllers import competition_controller
from app.controllers import fixture_controller as fc
from app.core.database import get_db
from app.main import app
from app.models import AppSetting, Match, Team
from app.routes.fixtures import get_football_data_client
from app.services.footballdata_api import (
    FootballDataApiError,
    FootballDataClient,
    MissingApiKeyError,
)
from app.services.team_names import API_NAMES_2026_27, canonical_name

FIXTURES = Path(__file__).parent / "fixtures"
RECORDED = json.loads((FIXTURES / "fd_org_matches.json").read_text(encoding="utf-8"))
API_TEAM_NAMES = json.loads((FIXTURES / "fd_org_team_names.json").read_text(encoding="utf-8"))
SEASON = "1999-2000"  # no real data uses this label; all DB work is rolled back

# The recording holds real football-data.org match ids. Once a real sync has run, the same
# ids exist in the database (external_id is unique), so shift them to keep tests independent
# of whatever data is loaded.
ID_OFFSET = 900_000_000
for _match in RECORDED["matches"]:
    _match["id"] += ID_OFFSET


def make_client(handler, tmp_path: Path, **kwargs) -> FootballDataClient:
    kwargs.setdefault("api_key", "test-key")
    return FootballDataClient(
        cache_dir=tmp_path / "cache",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        **kwargs,
    )


def recorded_handler(calls: list[httpx.Request] | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        return httpx.Response(200, json=RECORDED)

    return handler


# ------------------------------------------------------------------ API client


def test_request_shape_and_result(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    matches = make_client(recorded_handler(calls), tmp_path).get_matches(2026)
    assert len(matches) == 5
    (req,) = calls
    assert req.url.path == "/v4/competitions/PL/matches"
    assert req.url.params["season"] == "2026"
    assert req.headers["X-Auth-Token"] == "test-key"


def test_responses_are_cached_for_an_hour(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    now = [1_000_000.0]
    client = make_client(recorded_handler(calls), tmp_path, clock=lambda: now[0])

    client.get_matches(2026)
    client.get_matches(2026)
    assert len(calls) == 1  # second call served from data/api_cache

    now[0] += 3599
    client.get_matches(2026)
    assert len(calls) == 1

    now[0] += 2  # cache is now 3601s old
    client.get_matches(2026)
    assert len(calls) == 2

    client.get_matches(2026, refresh=True)  # explicit bypass
    assert len(calls) == 3
    assert list((tmp_path / "cache").glob("*.json"))


def test_different_seasons_are_cached_separately(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    client = make_client(recorded_handler(calls), tmp_path)
    client.get_matches(2025)
    client.get_matches(2026)
    assert [c.url.params["season"] for c in calls] == ["2025", "2026"]


def test_rate_limit_waits_for_a_free_slot(tmp_path: Path) -> None:
    now = [1000.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    calls: list[httpx.Request] = []
    client = make_client(
        recorded_handler(calls), tmp_path, max_per_minute=3, clock=lambda: now[0], sleep=sleep
    )
    for year in (2020, 2021, 2022):
        client.get_matches(year)
    assert sleeps == []  # three requests fit in the window

    client.get_matches(2023)  # the fourth must wait for the first to age out
    assert len(calls) == 4
    assert sum(sleeps) == pytest.approx(60, abs=0.5)


def test_default_limit_is_ten_per_minute(tmp_path: Path) -> None:
    now = [0.0]
    sleeps: list[float] = []
    client = make_client(
        recorded_handler(), tmp_path, clock=lambda: now[0], sleep=lambda s: sleeps.append(s) or now.__setitem__(0, now[0] + s)
    )
    for year in range(2000, 2011):  # 11 distinct requests
        client.get_matches(year)
    assert sleeps and sum(sleeps) == pytest.approx(60, abs=0.5)


def test_missing_key_makes_no_request(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    client = make_client(recorded_handler(calls), tmp_path, api_key="")
    with pytest.raises(MissingApiKeyError):
        client.get_matches(2026)
    assert calls == []


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_error_statuses_raise(tmp_path: Path, status: int) -> None:
    client = make_client(lambda r: httpx.Response(status, json={}), tmp_path)
    with pytest.raises(FootballDataApiError):
        client.get_matches(2026)
    assert not list((tmp_path / "cache").glob("*.json"))  # errors are never cached


def test_network_failure_raises(tmp_path: Path) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(FootballDataApiError):
        make_client(boom, tmp_path).get_matches(2026)


# ------------------------------------------------------------------ team mapping


def test_every_recorded_api_team_name_is_mapped() -> None:
    assert len(API_TEAM_NAMES) == 20
    assert set(API_TEAM_NAMES) == set(API_NAMES_2026_27)
    for name, canonical in API_NAMES_2026_27.items():
        assert canonical_name(name) == canonical


@pytest.mark.parametrize(
    "api_name, canonical",
    [
        ("Arsenal FC", "Arsenal"),
        ("Brighton & Hove Albion FC", "Brighton & Hove Albion"),
        ("Nottingham Forest FC", "Nottingham Forest"),
        ("Wolverhampton Wanderers FC", "Wolverhampton Wanderers"),
        ("Sunderland AFC", "Sunderland"),
        ("Burnley FC", "Burnley"),
    ],
)
def test_api_style_names(api_name: str, canonical: str) -> None:
    assert canonical_name(api_name) == canonical


# ------------------------------------------------------------------ parsing


def _api(**overrides):
    base = copy.deepcopy(RECORDED["matches"][2])  # a scheduled match
    base.update(overrides)
    return base


def test_parse_recorded_response() -> None:
    parsed, skipped = fc.parse_api_matches(RECORDED["matches"])
    assert skipped == []
    assert [p.status for p in parsed] == ["finished", "finished", "scheduled", "scheduled", "scheduled"]
    first = parsed[0]
    assert (first.home_team, first.away_team) == ("Arsenal", "Coventry City")
    assert (first.home_goals, first.away_goals, first.ht_home_goals, first.ht_away_goals) == (3, 0, 2, 0)
    assert first.referee == "Thomas Bramall"
    assert first.home_crest == "https://crests.football-data.org/57.png"
    assert first.away_crest and first.away_crest.startswith("https://crests.football-data.org/")
    assert first.kickoff_utc == datetime(2026, 8, 21, 19, 0, tzinfo=timezone.utc)
    assert first.uk_date == date(2026, 8, 21)
    assert parsed[2].home_goals is None and parsed[2].away_goals is None


def test_parse_uk_date_differs_from_utc_date_near_midnight() -> None:
    parsed, _ = fc.parse_api_matches([_api(utcDate="2026-08-21T23:30:00Z")])
    assert parsed[0].uk_date == date(2026, 8, 22)  # 00:30 BST the next day


def test_parse_statuses_and_gaps() -> None:
    in_play = _api(id=1, status="IN_PLAY", score={"fullTime": {"home": 1, "away": 0}, "halfTime": {}})
    cancelled = _api(id=2, status="CANCELLED")
    undecided = _api(id=3, homeTeam={"id": None, "name": None})
    postponed = _api(id=4, status="POSTPONED")
    parsed, skipped = fc.parse_api_matches([in_play, cancelled, undecided, postponed])
    assert [(p.external_id, p.status, p.home_goals) for p in parsed] == [
        (1, "scheduled", None),  # live score is not a final result
        (4, "scheduled", None),
    ]
    assert len(skipped) == 2
    assert "CANCELLED" in skipped[0] and "team not decided" in skipped[1]


def test_unmatched_teams_are_listed_and_fail_loudly() -> None:
    bad = [
        _api(id=1, homeTeam={"id": 1, "name": "Narnia FC"}),
        _api(id=2, awayTeam={"id": 2, "name": "Atlantis United FC"}),
        _api(id=3, homeTeam={"id": 3, "name": "Narnia FC"}),
    ]
    with pytest.raises(fc.UnmatchedTeamsError) as err:
        fc.parse_api_matches(bad + RECORDED["matches"])
    assert err.value.names == ["Atlantis United FC", "Narnia FC"]
    assert "Narnia FC" in str(err.value) and "Atlantis United FC" in str(err.value)


# ------------------------------------------------------------------ database sync


def _season_matches(db: Session) -> dict[tuple[str, str], Match]:
    names = dict(db.execute(select(Team.id, Team.name)).all())
    return {
        (names[m.home_team_id], names[m.away_team_id]): m
        for m in db.scalars(select(Match).where(Match.season == SEASON))
    }


def test_apply_inserts_then_is_idempotent(db: Session) -> None:
    parsed, _ = fc.parse_api_matches(RECORDED["matches"])
    first = fc.apply_matches(db, SEASON, parsed)
    assert (first.fetched, first.inserted, first.unchanged) == (5, 5, 0)

    rows = _season_matches(db)
    assert len(rows) == 5
    arsenal = rows[("Arsenal", "Coventry City")]
    assert (arsenal.status, arsenal.home_goals, arsenal.ht_home_goals) == ("finished", 3, 2)
    assert arsenal.external_id == RECORDED["matches"][0]["id"]
    assert arsenal.source == "football-data.org"
    scheduled = rows[("Liverpool", "Leeds United")]
    assert scheduled.status == "scheduled" and scheduled.home_goals is None
    assert scheduled.kickoff_utc == datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)

    second = fc.apply_matches(db, SEASON, parsed)
    assert (second.inserted, second.unchanged) == (0, 5)
    assert len(_season_matches(db)) == 5


def test_existing_csv_result_is_never_overwritten(db: Session) -> None:
    parsed, _ = fc.parse_api_matches(RECORDED["matches"][:1])  # Arsenal 3-0 Coventry
    fc.apply_matches(db, SEASON, parsed)
    match = _season_matches(db)[("Arsenal", "Coventry City")]
    # pretend the CSV loaded a (richer, different) result first
    match.home_goals, match.away_goals, match.home_shots = 4, 1, 17
    match.external_id, match.source = None, "football-data.co.uk"
    db.flush()

    report = fc.apply_matches(db, SEASON, parsed)
    db.refresh(match)
    assert (report.linked, report.scores_filled, report.inserted) == (1, 0, 0)
    assert (match.home_goals, match.away_goals, match.home_shots) == (4, 1, 17)
    assert match.source == "football-data.co.uk"
    assert match.external_id == RECORDED["matches"][0]["id"]  # id was linked


def test_score_is_filled_in_before_the_csv_arrives(db: Session) -> None:
    scheduled = [_api(id=900, status="TIMED")]
    scheduled[0]["homeTeam"], scheduled[0]["awayTeam"] = (
        RECORDED["matches"][0]["homeTeam"],
        RECORDED["matches"][0]["awayTeam"],
    )
    fc.apply_matches(db, SEASON, fc.parse_api_matches(scheduled)[0])
    match = _season_matches(db)[("Arsenal", "Coventry City")]
    assert match.status == "scheduled"

    finished = copy.deepcopy(RECORDED["matches"][0])
    report = fc.apply_matches(db, SEASON, fc.parse_api_matches([finished])[0])
    db.refresh(match)
    assert report.scores_filled == 1
    assert (match.status, match.home_goals, match.away_goals) == ("finished", 3, 0)
    assert (match.ht_home_goals, match.referee) == (2, "Thomas Bramall")


def test_rescheduled_fixture_updates_kickoff(db: Session) -> None:
    parsed, _ = fc.parse_api_matches(RECORDED["matches"][2:3])
    fc.apply_matches(db, SEASON, parsed)

    moved = copy.deepcopy(RECORDED["matches"][2])
    moved["utcDate"] = "2026-12-13T16:30:00Z"
    report = fc.apply_matches(db, SEASON, fc.parse_api_matches([moved])[0])
    assert report.rescheduled == 1
    match = next(iter(_season_matches(db).values()))
    assert match.kickoff_utc == datetime(2026, 12, 13, 16, 30, tzinfo=timezone.utc)
    assert match.date == date(2026, 12, 13)


def test_sync_with_unmatched_team_writes_nothing(db: Session, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(fc.fd_csv, "current_season_start", lambda today=None: 1999)
    body = copy.deepcopy(RECORDED)
    body["matches"][0]["homeTeam"]["name"] = "Narnia FC"
    client = make_client(lambda r: httpx.Response(200, json=body), tmp_path)
    with pytest.raises(fc.UnmatchedTeamsError, match="Narnia FC"):
        fc.sync_current_season(db, client)
    assert db.scalar(select(func.count()).select_from(Match).where(Match.season == SEASON)) == 0


def test_crests_are_saved_and_never_cleared(db: Session) -> None:
    # the real DB may already hold these crests from a live sync; start from none
    # (rolled back with the test transaction)
    db.execute(update(Team).values(crest_url=None))
    parsed, _ = fc.parse_api_matches(RECORDED["matches"])
    first = fc.apply_matches(db, SEASON, parsed)
    arsenal = db.scalar(select(Team).where(Team.name == "Arsenal"))
    assert arsenal.crest_url == "https://crests.football-data.org/57.png"
    assert first.crests_updated >= 1

    again = fc.apply_matches(db, SEASON, parsed)
    assert again.crests_updated == 0  # nothing changed the second time

    # a response without a crest must not erase the stored one
    for p in parsed:
        p.home_crest = p.away_crest = None
    fc.apply_matches(db, SEASON, parsed)
    db.refresh(arsenal)
    assert arsenal.crest_url == "https://crests.football-data.org/57.png"


def test_backfill_only_fills_missing_crests(db: Session, tmp_path: Path) -> None:
    parsed, _ = fc.parse_api_matches(RECORDED["matches"])
    fc.apply_matches(db, SEASON, parsed)
    arsenal = db.scalar(select(Team).where(Team.name == "Arsenal"))
    coventry = db.scalar(select(Team).where(Team.name == "Coventry City"))
    arsenal.crest_url = "https://existing.example/arsenal.png"  # must be kept
    coventry.crest_url = None  # must be filled
    db.flush()

    body = copy.deepcopy(RECORDED)
    body["matches"][0]["homeTeam"]["crest"] = "https://old-season.example/arsenal.png"
    body["matches"][0]["awayTeam"]["crest"] = "https://old-season.example/coventry.png"
    body["matches"][1]["homeTeam"]["name"] = "Narnia FC"  # unmappable: counted, skipped
    client = make_client(lambda r: httpx.Response(200, json=body), tmp_path)

    result = fc.backfill_crests(db, client, [2025, 2024])
    assert result["seasons"] == 2 and result["unmapped_names"] == 1 and result["filled"] >= 1
    db.refresh(arsenal)
    db.refresh(coventry)
    assert arsenal.crest_url == "https://existing.example/arsenal.png"
    assert coventry.crest_url == "https://old-season.example/coventry.png"


# ------------------------------------------------------------------ upcoming


def test_upcoming_window_and_order(db: Session) -> None:
    parsed, _ = fc.parse_api_matches(RECORDED["matches"])
    fc.apply_matches(db, SEASON, parsed)
    now = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)

    inside = [f for f in fc.upcoming_fixtures(db, days=14, now=now) if f.season == SEASON]
    assert len(inside) == 3  # the two finished matches are excluded
    assert all(f.kickoff_utc and now <= f.kickoff_utc for f in inside)
    assert [f.kickoff_utc for f in inside] == sorted(f.kickoff_utc for f in inside)

    too_late = [f for f in fc.upcoming_fixtures(db, days=1, now=now) if f.season == SEASON]
    assert too_late == []  # kick-offs are on 12 Dec, more than a day after "now"

    after = now + timedelta(days=5)
    assert [f for f in fc.upcoming_fixtures(db, days=14, now=after) if f.season == SEASON] == []


# ------------------------------------------------------------------ routes


@pytest.fixture
def client(db: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fc.fd_csv, "current_season_start", lambda today=None: 1999)
    state = {"handler": recorded_handler(), "key": "test-key"}
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_football_data_client] = lambda: make_client(
        lambda r: state["handler"](r), tmp_path, api_key=state["key"]
    )
    yield TestClient(app), state
    app.dependency_overrides.clear()


def test_sync_route(client) -> None:
    http, _ = client
    resp = http.post("/api/fixtures/sync")
    assert resp.status_code == 200
    body = resp.json()
    assert (body["season"], body["fetched"], body["inserted"]) == ("1999-2000", 5, 5)
    again = http.post("/api/fixtures/sync", params={"refresh": "true"}).json()
    assert (again["inserted"], again["unchanged"]) == (0, 5)


def test_competition_defaults_then_emblem_after_sync(client, db: Session) -> None:
    http, _ = client
    db.execute(delete(AppSetting))  # pretend no sync has ever run (rolled back by the fixture)
    before = http.get("/api/competition")
    assert before.status_code == 200
    assert before.json() == {
        "name": "Premier League", "code": "PL", "emblem_url": None,
        "current_season": before.json()["current_season"],
    }
    assert before.json()["current_season"].count("-") == 1

    assert http.post("/api/fixtures/sync").status_code == 200
    after = http.get("/api/competition").json()
    assert after["name"] == "Premier League"
    assert after["emblem_url"] == "https://crests.football-data.org/PL.png"


def test_sync_without_emblem_stores_nothing(db: Session) -> None:
    assert competition_controller.save_competition(db, None) is False
    assert competition_controller.save_competition(db, {"name": "Premier League"}) is False
    assert competition_controller.save_competition(
        db, {"name": "Premier League", "code": "PL", "emblem": "https://x.example/e.png"}
    ) is True
    assert competition_controller.get_competition(db).emblem_url == "https://x.example/e.png"


def test_sync_route_unmatched_team_is_422_with_names(client) -> None:
    http, state = client
    body = copy.deepcopy(RECORDED)
    body["matches"][1]["awayTeam"]["name"] = "Narnia FC"
    state["handler"] = lambda r: httpx.Response(200, json=body)
    resp = http.post("/api/fixtures/sync")
    assert resp.status_code == 422
    assert resp.json()["unmatched_teams"] == ["Narnia FC"]
    assert "Narnia FC" in resp.json()["detail"]


def test_sync_route_missing_key_and_upstream_errors(client) -> None:
    http, state = client
    state["key"] = ""
    assert http.post("/api/fixtures/sync").status_code == 503
    state["key"] = "test-key"
    state["handler"] = lambda r: httpx.Response(500, json={})
    assert http.post("/api/fixtures/sync").status_code == 502


def test_upcoming_route(client, db: Session) -> None:
    http, _ = client
    parsed, _ = fc.parse_api_matches(RECORDED["matches"])
    for p in parsed:  # move the recorded kick-offs into the near future
        p.kickoff_utc = datetime.now(timezone.utc) + timedelta(days=2)
    fc.apply_matches(db, SEASON, parsed)

    resp = http.get("/api/fixtures/upcoming", params={"days": 7})
    assert resp.status_code == 200
    ours = [f for f in resp.json() if f["season"] == SEASON]
    assert len(ours) == 3
    assert {"id", "date", "kickoff_utc", "home_team", "away_team"} <= set(ours[0])
    assert http.get("/api/fixtures/upcoming", params={"days": 0}).status_code == 422
    assert http.get("/api/fixtures/upcoming", params={"days": 500}).status_code == 422
