"""The extra feature-data services, tested with recorded responses (never a live call).

Fixtures: Open-Meteo and football-data.org responses are real recordings (trimmed). Understat
was down when this was written, so its error page is a real recording and its success shape
is built by hand from what penaltyblog's scraper parses.
"""

import json
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pandas as pd
import pytest
import requests

from app.services import european_matches as euro
from app.services import understat_xg as ux
from app.services import weather as wx
from app.services.footballdata_api import FootballDataClient, PlanRestrictedError
from app.services.head_to_head import head_to_head
from app.services.rest_days import REST_CAP, rest_table
from app.services.stadiums import STADIUMS, stadium
from app.services.team_names import canonical_name

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ Understat xG


class FakeResponse:
    def __init__(self, text: str, status: int = 200) -> None:
        self.text, self.status_code, self.content = text, status, text.encode()

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def fake_requests(monkeypatch: pytest.MonkeyPatch, body: str) -> list[str]:
    calls: list[str] = []

    def get(url, *args, **kwargs):
        calls.append(url)
        return FakeResponse(body)

    monkeypatch.setattr(requests, "get", get)
    return calls


def test_penaltyblog_scraper_parses_a_recorded_understat_response(monkeypatch, tmp_path) -> None:
    fake_requests(monkeypatch, (FIXTURES / "understat_league_data.json").read_text(encoding="utf-8"))
    frame = ux.load_season("2015-2016", directory=tmp_path)
    assert len(frame) == 4  # the unplayed fixture is not a result
    first = frame.sort_values("datetime").iloc[0]
    assert first.team_home == "Manchester United" and first.xg_home == pytest.approx(1.43267)
    assert list(frame.columns) == ux.COLUMNS


def test_season_is_cached_on_disk_and_not_fetched_twice(monkeypatch, tmp_path) -> None:
    calls = fake_requests(monkeypatch, (FIXTURES / "understat_league_data.json").read_text(encoding="utf-8"))
    ux.load_season("2015-2016", directory=tmp_path)
    again = ux.load_season("2015-2016", directory=tmp_path)
    assert len(calls) == 1 and (tmp_path / "2015-2016.csv").exists() and len(again) == 4
    # the current season is refreshed once its cache is old
    ux.load_season("2026-2027", directory=tmp_path, current_season="2026-2027")
    ux.load_season("2026-2027", directory=tmp_path, current_season="2026-2027", now=lambda: 10**12)
    assert len(calls) == 3


def test_understat_html_error_page_is_reported_not_crashed(monkeypatch, tmp_path) -> None:
    """What Understat really returned on 9 Dec 2026: an HTML 'We will come back soon' page."""
    fake_requests(monkeypatch, (FIXTURES / "understat_down_page.html").read_text(encoding="utf-8"))
    with pytest.raises(ux.UnderstatUnavailableError, match="2015-2016"):
        ux.load_season("2015-2016", directory=tmp_path)
    assert not (tmp_path / "2015-2016.csv").exists()  # nothing half-written


def test_xg_rows_link_to_our_matches_by_season_and_canonical_names(monkeypatch, tmp_path) -> None:
    fake_requests(monkeypatch, (FIXTURES / "understat_league_data.json").read_text(encoding="utf-8"))
    frame = ux.load_season("2015-2016", directory=tmp_path)
    matches = pd.DataFrame([
        (1, "2015-2016", "Manchester United", "Tottenham Hotspur"),
        (2, "2015-2016", "Leicester City", "Newcastle United"),
        (3, "2015-2016", "West Ham United", "Wolverhampton Wanderers"),
        (4, "2014-2015", "Manchester United", "Tottenham Hotspur"),  # other season: must not match
    ], columns=["match_id", "season", "home_team", "away_team"])
    report = ux.link_to_matches(frame, matches, "2015-2016")
    assert {r["match_id"]: (r["home_xg"], r["away_xg"]) for r in report.rows} == {
        1: (pytest.approx(1.43267), pytest.approx(0.40152)),
        2: (pytest.approx(2.10504), pytest.approx(1.20331)),
        3: (pytest.approx(0.91011), pytest.approx(1.00221)),
    }
    assert report.unmapped_teams and "Atlantis" in report.unmapped_teams[0]  # reported, not guessed


# ------------------------------------------------------------------ European fixtures


def client_for(status: int, body, tmp_path) -> FootballDataClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body)

    return FootballDataClient("key", cache_dir=tmp_path, max_per_minute=10_000,
                              http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_champions_league_sample_keeps_only_matches_with_a_pl_club(tmp_path) -> None:
    result = euro.fetch_season(client_for(200, load("footballdata_cl_sample.json"), tmp_path), "CL", 2025)
    assert result.status == "ok"
    names = {(f["home_name"], f["away_name"]) for f in result.fixtures}
    assert ("Athletic Club", "Arsenal FC") in names and ("Manchester City FC", "SSC Napoli") in names
    assert not any("PSV" in h for h, _ in names)  # PSV v Union SG has no Premier League club
    arsenal = next(f for f in result.fixtures if f["away_name"] == "Arsenal FC")
    assert arsenal["away_canonical"] == "Arsenal" and arsenal["home_canonical"] is None
    assert arsenal["utc_date"] == datetime(2025, 9, 16, 16, 45, tzinfo=timezone.utc)
    assert arsenal["season"] == "2025-2026"


def test_a_season_outside_the_plan_is_a_reported_gap(tmp_path) -> None:
    body = load("footballdata_restricted_403.json")
    result = euro.fetch_season(client_for(403, body, tmp_path), "CL", 2015)
    assert result.status == "restricted" and result.fixtures == []
    with pytest.raises(PlanRestrictedError):
        client_for(403, body, tmp_path).get_competition_matches("EL", 2019)


# ------------------------------------------------------------------ rest days


def frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["match_id", "date", "home_team_id", "away_team_id"]).assign(
        date=lambda d: pd.to_datetime(d["date"]))


def test_rest_days_count_days_since_the_previous_match_and_ignore_the_future() -> None:
    dom = frame([
        (1, "2020-01-01", 1, 2),
        (2, "2020-01-04", 1, 3),  # team 1: 3 days after match 1
        (3, "2020-01-11", 4, 1),  # team 1: 7 days after match 2; team 4: first match
        (4, "2020-01-05", 2, 3),  # team 2: 4 days after match 1; team 3: 1 day after match 2
    ])
    r = rest_table(dom)
    assert r.loc[2, "home_rest"] == 3 and r.loc[3, "away_rest"] == 7
    assert r.loc[4, "home_rest"] == 4 and r.loc[4, "away_rest"] == 1
    assert r.loc[1, "home_rest"] == REST_CAP  # nothing known before the first match
    assert r.loc[3, "home_rest"] == REST_CAP
    assert not r[["home_euro", "away_euro"]].any().any()  # no European data at all


def test_european_matches_shorten_rest_and_raise_the_midweek_flag() -> None:
    dom = frame([(1, "2020-01-04", 1, 2), (2, "2020-01-18", 1, 2)])
    european = pd.DataFrame({"date": pd.to_datetime(["2020-01-01 20:00", "2020-01-02 19:45"]),
                             "home_team_id": [1, 7], "away_team_id": [None, 1]})  # team 1 plays twice
    r = rest_table(dom, european)
    assert r.loc[1, "home_rest"] == 2  # played in Europe on 2 Jan
    assert bool(r.loc[1, "home_euro"]) and not bool(r.loc[1, "away_euro"])
    assert r.loc[2, "home_rest"] == 14 and not r.loc[2, "home_euro"]  # last match 14 days earlier


def test_european_flag_window_is_four_days() -> None:
    dom = frame([(1, "2020-01-05", 1, 2)])
    inside = pd.DataFrame({"date": pd.to_datetime(["2020-01-01"]), "home_team_id": [1], "away_team_id": [None]})
    outside = pd.DataFrame({"date": pd.to_datetime(["2019-12-31"]), "home_team_id": [1], "away_team_id": [None]})
    assert bool(rest_table(dom, inside).loc[1, "home_euro"])  # 4 days before
    assert not bool(rest_table(dom, outside).loc[1, "home_euro"])  # 5 days before


def test_a_future_european_match_never_counts() -> None:
    dom = frame([(1, "2020-01-05", 1, 2)])
    later = pd.DataFrame({"date": pd.to_datetime(["2020-01-06"]), "home_team_id": [1], "away_team_id": [None]})
    r = rest_table(dom, later)
    assert r.loc[1, "home_rest"] == REST_CAP and not r.loc[1, "home_euro"]


# ------------------------------------------------------------------ weather


def test_every_club_since_2014_has_stadium_coordinates_in_england_or_wales() -> None:
    clubs = {"AFC Bournemouth", "Arsenal", "Aston Villa", "Brentford", "Brighton & Hove Albion", "Burnley",
             "Cardiff City", "Chelsea", "Coventry City", "Crystal Palace", "Everton", "Fulham", "Huddersfield Town",
             "Hull City", "Ipswich Town", "Leeds United", "Leicester City", "Liverpool", "Luton Town",
             "Manchester City", "Manchester United", "Middlesbrough", "Newcastle United", "Norwich City",
             "Nottingham Forest", "Queens Park Rangers", "Sheffield United", "Southampton", "Stoke City",
             "Sunderland", "Swansea City", "Tottenham Hotspur", "Watford", "West Bromwich Albion",
             "West Ham United", "Wolverhampton Wanderers"}
    assert clubs <= set(STADIUMS)
    for club, (lat, lon) in STADIUMS.items():
        assert canonical_name(club) == club  # same names as the rest of the app
        assert 50.5 < lat < 55.1 and -4.3 < lon < 1.8, club
    assert stadium("Nowhere FC") is None


def archive_client() -> httpx.Client:
    body = load("open_meteo_archive.json")
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)))


def test_weather_at_kickoff_from_a_recorded_open_meteo_response(tmp_path) -> None:
    hourly = wx.fetch_hourly(51.5549, -0.1084, date(2016, 8, 13), date(2016, 8, 14),
                             client=archive_client(), directory=tmp_path)
    # Arsenal v Liverpool, 12:30 BST = 11:30 UTC on 13 Aug 2016 -> the 11:00 UTC hour
    kickoff, assumed = wx.kickoff_instant(date(2016, 8, 13), datetime(2016, 8, 13, 11, 30, tzinfo=timezone.utc))
    w = wx.weather_at(hourly, kickoff)
    assert not assumed
    assert w.temperature_c == pytest.approx(20.6) and w.wind_kmh == pytest.approx(15.5)
    assert w.rain_mm == pytest.approx(0.0 + 0.0)  # precipitation stamped 12:00 and 13:00


def test_rain_is_summed_over_the_two_hours_after_kickoff(tmp_path) -> None:
    hourly = wx.fetch_hourly(51.5549, -0.1084, date(2016, 8, 13), date(2016, 8, 14),
                             client=archive_client(), directory=tmp_path)
    w = wx.weather_at(hourly, datetime(2016, 8, 13, 10, 0, tzinfo=timezone.utc))
    assert w.rain_mm == pytest.approx(0.2 + 0.0)  # the 11:00 stamp holds 0.2 mm (10:00-11:00)


def test_missing_kickoff_time_assumes_3pm_uk_in_summer_and_winter() -> None:
    summer, assumed = wx.kickoff_instant(date(2016, 8, 13), None)
    winter, _ = wx.kickoff_instant(date(2016, 12, 3), None)
    assert assumed and summer.hour == 14 and winter.hour == 15  # BST is UTC+1


def test_weather_responses_are_cached_and_errors_are_reported(tmp_path) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=load("open_meteo_archive.json"))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    for _ in range(2):
        wx.fetch_hourly(51.5, -0.1, date(2016, 8, 13), date(2016, 8, 14), client=client, directory=tmp_path)
    assert len(calls) == 1
    broken = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429, text="rate limited")))
    with pytest.raises(wx.WeatherError, match="429"):
        wx.fetch_hourly(52.0, -1.0, date(2016, 8, 13), date(2016, 8, 14), client=broken, directory=tmp_path)


def test_an_hour_outside_the_series_gives_none(tmp_path) -> None:
    hourly = wx.fetch_hourly(51.5, -0.1, date(2016, 8, 13), date(2016, 8, 14), client=archive_client(), directory=tmp_path)
    assert wx.weather_at(hourly, datetime(2016, 8, 14, 23, 30, tzinfo=timezone.utc)) is None  # needs t+1, t+2


# ------------------------------------------------------------------ head to head


def test_head_to_head_uses_only_earlier_meetings_from_each_sides_view() -> None:
    m = pd.DataFrame([
        # match_id, date, home, away, hg, ag
        (1, "2020-01-01", 1, 2, 2, 0),   # 1 beat 2
        (2, "2020-02-01", 2, 1, 1, 1),   # draw
        (3, "2020-03-01", 1, 2, 0, 3),   # 2 beat 1 away
        (4, "2020-04-01", 1, 2, 5, 5),   # the match under study: 3 earlier meetings
        (5, "2020-04-01", 3, 4, 1, 0),   # unrelated pair
    ], columns=["match_id", "date", "home_team_id", "away_team_id", "home_goals", "away_goals"])
    m["date"] = pd.to_datetime(m["date"])
    h = head_to_head(m)
    assert h.loc[1, "h2h_n"] == 0 and pd.isna(h.loc[1, "h2h_ppg_h"])
    assert h.loc[4, "h2h_n"] == 3
    assert h.loc[4, "h2h_ppg_h"] == pytest.approx((3 + 1 + 0) / 3)  # team 1: win, draw, loss
    assert h.loc[4, "h2h_ppg_a"] == pytest.approx((0 + 1 + 3) / 3)
    assert h.loc[4, "h2h_gdpg_h"] == pytest.approx((2 + 0 - 3) / 3) and h.loc[4, "h2h_gdpg_a"] == pytest.approx(1 / 3)
    assert h.loc[5, "h2h_n"] == 0  # other pair
    # the score of match 4 itself never leaks into its own row
    m.loc[m.match_id == 4, ["home_goals", "away_goals"]] = [0, 9]
    assert head_to_head(m).loc[4, "h2h_ppg_h"] == pytest.approx(4 / 3)


def test_head_to_head_keeps_only_the_last_six_meetings() -> None:
    rows = [(i, f"2019-{i:02d}-01", 1, 2, 1, 0) for i in range(1, 9)]  # team 1 wins eight times
    rows.append((9, "2019-12-01", 1, 2, 0, 4))
    m = pd.DataFrame(rows, columns=["match_id", "date", "home_team_id", "away_team_id", "home_goals", "away_goals"])
    m["date"] = pd.to_datetime(m["date"])
    h = head_to_head(m)
    assert h.loc[9, "h2h_n"] == 6 and h.loc[9, "h2h_ppg_h"] == 3.0
    assert h.loc[8, "h2h_n"] == 6
