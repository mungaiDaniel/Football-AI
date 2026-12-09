"""Loading xG, weather and European fixtures into the database (recorded data, rolled back)."""

import json
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pandas as pd
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.controllers import feature_data_controller as fdc
from app.models import EuroFixture, Match, MatchWeather, MatchXG, Team
from app.services import understat_xg as ux
from app.services.footballdata_api import FootballDataClient

FIXTURES = Path(__file__).parent / "fixtures"
SEASON = "2099-2100"  # a season that exists nowhere else, so the real data is never touched


def team(db: Session, name: str) -> Team:
    t = db.scalar(select(Team).where(Team.name == name))
    if t is None:
        t = Team(name=name)
        db.add(t)
        db.flush()
    return t


def add_match(db: Session, home: str, away: str, day: date, kickoff=None, season: str = SEASON) -> Match:
    m = Match(season=season, date=day, kickoff_utc=kickoff, status="finished", home_goals=1, away_goals=0,
              home_team_id=team(db, home).id, away_team_id=team(db, away).id)
    db.add(m)
    db.flush()
    return m


# ------------------------------------------------------------------ xG


def understat_frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=ux.COLUMNS).assign(datetime=lambda d: pd.to_datetime(d["datetime"]))


def test_xg_is_stored_linked_and_idempotent(db: Session, tmp_path) -> None:
    a, b = add_match(db, "Arsenal", "Chelsea", date(2100, 8, 9)), add_match(db, "Chelsea", "Arsenal", date(2100, 9, 9))
    rows = [("u1", "2100-08-09 15:00", "Arsenal", "Chelsea", 2, 1, 1.7, 0.9),
            ("u2", "2100-09-09 15:00", "Chelsea", "Arsenal", 0, 0, 0.8, 1.1),
            ("u3", "2100-09-10 15:00", "Atlantis", "Arsenal", 1, 1, 0.5, 0.5)]  # unknown club
    report = fdc.ingest_xg(db, fetch=lambda season: understat_frame(rows), directory=tmp_path, seasons=[SEASON])
    assert report.loaded == {SEASON: 2} and report.failed == {}
    assert len(report.unmapped_teams) == 1 and "Atlantis" in report.unmapped_teams[0]
    stored = {x.match_id: (x.home_xg, x.away_xg) for x in db.scalars(select(MatchXG).where(MatchXG.match_id.in_([a.id, b.id])))}
    assert stored == {a.id: (1.7, 0.9), b.id: (0.8, 1.1)}

    # a corrected value replaces the old one instead of adding a duplicate (cache must be bypassed)
    for f in tmp_path.glob("*.csv"):
        f.unlink()
    rows[0] = ("u1", "2100-08-09 15:00", "Arsenal", "Chelsea", 2, 1, 2.2, 0.9)
    fdc.ingest_xg(db, fetch=lambda season: understat_frame(rows), directory=tmp_path, seasons=[SEASON])
    assert db.get(MatchXG, a.id).home_xg == 2.2
    assert len(list(db.scalars(select(MatchXG).where(MatchXG.match_id == a.id)))) == 1


def test_an_unreachable_understat_is_reported_per_season(db: Session, tmp_path) -> None:
    def down(season: str) -> pd.DataFrame:
        raise ux.UnderstatUnavailableError("Understat did not return data")

    report = fdc.ingest_xg(db, fetch=down, directory=tmp_path, seasons=[SEASON])
    assert report.loaded == {} and "Understat" in report.failed[SEASON]


def test_matches_without_an_understat_row_are_reported(db: Session, tmp_path) -> None:
    add_match(db, "Arsenal", "Chelsea", date(2100, 8, 9))
    rows = [("u9", "2100-08-09 15:00", "Chelsea", "Arsenal", 1, 0, 1.0, 1.0)]  # reversed fixture: not ours
    report = fdc.ingest_xg(db, fetch=lambda season: understat_frame(rows), directory=tmp_path, seasons=[SEASON])
    assert report.loaded[SEASON] == 0 and report.unmatched == [f"{SEASON} Chelsea v Arsenal"]


# ------------------------------------------------------------------ weather


def recorded_hourly() -> dict:
    return json.loads((FIXTURES / "open_meteo_archive.json").read_text(encoding="utf-8"))["hourly"]


def test_weather_is_stored_per_match_and_flags_assumed_kickoffs(db: Session) -> None:
    day = date(2016, 8, 13)
    known = add_match(db, "Arsenal", "Chelsea", day, datetime(2016, 8, 13, 11, 30, tzinfo=timezone.utc))
    unknown = add_match(db, "Arsenal", "Liverpool", day, None)  # no time: 15:00 UK assumed
    calls = []

    def fetch(lat, lon, start, end, **kwargs):
        calls.append((round(lat, 2), round(lon, 2), start, end))
        return recorded_hourly()

    report = fdc.ingest_weather(db, fetch=fetch, seasons=[SEASON])
    assert report.stored == 2 and report.kickoff_assumed == 1 and report.failed == []
    assert calls == [(51.55, -0.11, date(2016, 8, 12), date(2016, 8, 14))]  # one request per stadium-season
    w = db.get(MatchWeather, known.id)
    assert (w.temperature_c, w.wind_kmh, w.kickoff_assumed) == (20.6, 15.5, False)
    assert db.get(MatchWeather, unknown.id).kickoff_assumed is True

    again = fdc.ingest_weather(db, fetch=fetch, seasons=[SEASON])  # nothing new to fetch
    assert again.stored == 0 and again.already == 2 and len(calls) == 1


def test_weather_gaps_are_reported_not_hidden(db: Session) -> None:
    add_match(db, "Atlantis FC", "Arsenal", date(2016, 8, 13))  # no stadium for this club
    add_match(db, "Chelsea", "Arsenal", date(2016, 8, 13))

    def broken(lat, lon, start, end, **kwargs):
        from app.services.weather import WeatherError
        raise WeatherError("Open-Meteo returned 429")

    report = fdc.ingest_weather(db, fetch=broken, seasons=[SEASON])
    assert report.stored == 0 and report.no_stadium == ["Atlantis FC"]
    assert len(report.failed) == 1 and "Chelsea" in report.failed[0] and "429" in report.failed[0]


# ------------------------------------------------------------------ European fixtures


def test_european_fixtures_are_loaded_where_the_plan_allows_and_gaps_listed(db: Session, tmp_path) -> None:
    sample = json.loads((FIXTURES / "footballdata_cl_sample.json").read_text(encoding="utf-8"))
    restricted = (FIXTURES / "footballdata_restricted_403.json").read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/CL/matches") and request.url.params["season"] == "2025":
            return httpx.Response(200, json=sample)
        return httpx.Response(403, text=restricted)

    client = FootballDataClient("key", cache_dir=tmp_path, max_per_minute=10_000,
                                http=httpx.Client(transport=httpx.MockTransport(handler)))
    for name in ("Arsenal", "Liverpool", "Manchester City"):
        team(db, name)
    report = fdc.ingest_european(db, client)
    assert report.loaded[("CL", "2025-2026")] == 3 and report.failed == {}
    assert ("CL", "2015-2016") in report.restricted and ("EL", "2025-2026") in report.restricted
    rows = list(db.scalars(select(EuroFixture).where(EuroFixture.season == "2025-2026", EuroFixture.competition == "CL")
                           .where(EuroFixture.external_id.in_([m["id"] for m in sample["matches"]]))))
    assert len(rows) == 3
    arsenal = next(r for r in rows if r.away_name == "Arsenal FC")
    assert arsenal.away_team_id == team(db, "Arsenal").id and arsenal.home_team_id is None
    assert arsenal.utc_date == datetime(2025, 9, 16, 16, 45, tzinfo=timezone.utc)

    fdc.ingest_european(db, client)  # idempotent
    assert len(list(db.scalars(select(EuroFixture).where(EuroFixture.external_id.in_([m["id"] for m in sample["matches"]]))))) == 3
