from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import httpx
import pandas as pd
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.controllers import ingest_controller
from app.models import Match, Odds, Team
from app.services import footballdata_csv as fd
from app.services.team_names import UnknownTeamError, canonical_name

FIXTURES = Path(__file__).parent / "fixtures"
OLD = FIXTURES / "E0_old_format.csv"
NEW = FIXTURES / "E0_new_format.csv"


# ------------------------------------------------------------------ team names


@pytest.mark.parametrize(
    "spelling, expected",
    [
        ("Man United", "Manchester United"),
        ("Manchester United FC", "Manchester United"),
        ("Man City", "Manchester City"),
        ("Nott'm Forest", "Nottingham Forest"),
        ("Nottingham Forest FC", "Nottingham Forest"),
        ("Wolves", "Wolverhampton Wanderers"),
        ("Brighton & Hove Albion FC", "Brighton & Hove Albion"),
        ("brighton", "Brighton & Hove Albion"),
        ("Tottenham", "Tottenham Hotspur"),
        ("QPR", "Queens Park Rangers"),
        ("West Brom", "West Bromwich Albion"),
        ("  Bournemouth ", "AFC Bournemouth"),
        ("AFC Bournemouth", "AFC Bournemouth"),
    ],
)
def test_canonical_names(spelling: str, expected: str) -> None:
    assert canonical_name(spelling) == expected


def test_unknown_team_raises() -> None:
    with pytest.raises(UnknownTeamError):
        canonical_name("Narnia FC")


# ------------------------------------------------------------------ dates / seasons


def test_parse_date_two_and_four_digit_years() -> None:
    assert fd.parse_date("13/08/05") == date(2005, 8, 13)
    assert fd.parse_date("08/08/2015") == date(2015, 8, 8)
    assert fd.parse_date("nonsense") is None
    assert fd.parse_date(float("nan")) is None


def test_season_helpers() -> None:
    assert fd.season_code(2005) == "0506"
    assert fd.season_code(2099) == "9900"
    assert fd.season_label(2025) == "2025-2026"
    assert fd.current_season_start(date(2026, 12, 9)) == 2026
    assert fd.current_season_start(date(2026, 3, 1)) == 2025


# ------------------------------------------------------------------ parsing


def test_parse_old_format_with_bad_rows() -> None:
    matches, skipped = fd.parse_matches(fd.read_csv(OLD), "2005-2006")

    assert [(m.home_team, m.away_team) for m in matches] == [
        ("Aston Villa", "Bolton Wanderers"),
        ("Everton", "Manchester United"),
        ("Fulham", "Birmingham City"),
    ]
    reasons = sorted(s.reason.split(":")[0] for s in skipped)
    assert reasons == ["duplicate fixture in season", "unknown team name", "unparseable date"]

    m = matches[0]
    assert m.date == date(2005, 8, 13)
    assert m.status == "finished"
    assert m.kickoff_utc is None  # no Time column in 2005/06
    assert m.referee == "M Riley"
    assert (m.stats["home_goals"], m.stats["away_goals"]) == (2, 2)
    assert (m.stats["ht_home_goals"], m.stats["ht_away_goals"]) == (2, 2)
    assert (m.stats["home_shots"], m.stats["away_shots"]) == (3, 13)
    assert (m.stats["home_yellow"], m.stats["away_red"]) == (0, 0)

    by_key = {(o.bookmaker, o.market, o.timing): o for o in m.odds}
    assert by_key[("avg", "1x2", "pre")].price_1 == Decimal("2.2")  # BbAvH
    assert by_key[("max", "1x2", "pre")].price_x == Decimal("3.3")  # BbMxD
    assert by_key[("max", "1x2", "pre")].price_2 == Decimal("3.4")  # BbMxA
    assert by_key[("b365", "1x2", "pre")].price_2 == Decimal("3")
    assert by_key[("avg", "ou25", "pre")].line == Decimal("2.5")
    assert by_key[("avg", "ah", "pre")].line == Decimal("-0.25")  # BbAHh
    assert by_key[("avg", "ah", "pre")].price_1 == Decimal("2.01")  # BbAvAHH
    assert not any(k[2] == "closing" for k in by_key)  # old files have no closing odds
    assert not any(k[0] == "pinnacle" for k in by_key)


def test_parse_new_format_has_closing_odds_and_kickoff() -> None:
    matches, skipped = fd.parse_matches(fd.read_csv(NEW), "2024-2025")
    assert skipped == []
    m = matches[0]
    assert (m.home_team, m.away_team) == ("Manchester United", "Fulham")
    # 20:00 UK time in August (BST) is 19:00 UTC
    assert m.kickoff_utc == datetime(2024, 8, 16, 19, 0, tzinfo=timezone.utc)

    by_key = {(o.bookmaker, o.market, o.timing): o for o in m.odds}
    for book in ("avg", "max", "b365", "pinnacle"):
        for market in ("1x2", "ou25", "ah"):
            for timing in ("pre", "closing"):
                assert (book, market, timing) in by_key, (book, market, timing)
    assert by_key[("avg", "1x2", "closing")].price_1 == Decimal("1.66")  # AvgCH
    assert by_key[("pinnacle", "ou25", "closing")].price_1 == Decimal("1.63")  # PC>2.5
    assert by_key[("avg", "ah", "pre")].line == Decimal("-1")  # AHh
    assert by_key[("avg", "ah", "closing")].line == Decimal("-0.75")  # AHCh
    assert by_key[("avg", "ou25", "pre")].price_x is None


def test_missing_columns_are_tolerated() -> None:
    df = pd.DataFrame(
        {
            "Date": ["01/01/10"],
            "HomeTeam": ["Arsenal"],
            "AwayTeam": ["Chelsea"],
            "FTHG": ["1"],
            "FTAG": ["0"],
        }
    )
    matches, skipped = fd.parse_matches(df, "2009-2010")
    assert skipped == []
    assert matches[0].odds == []
    assert matches[0].stats["home_shots"] is None
    assert matches[0].referee is None


def test_unplayed_and_half_scored_rows() -> None:
    df = pd.DataFrame(
        {
            "Date": ["01/01/10", "02/01/10"],
            "HomeTeam": ["Arsenal", "Everton"],
            "AwayTeam": ["Chelsea", "Fulham"],
            "FTHG": [None, "1"],
            "FTAG": [None, None],
        }
    )
    matches, skipped = fd.parse_matches(df, "2009-2010")
    assert [m.status for m in matches] == ["scheduled"]
    assert [s.reason for s in skipped] == ["incomplete full-time score"]
    assert skipped[0].line_number == 3


def test_invalid_prices_are_ignored() -> None:
    df = pd.DataFrame(
        {
            "Date": ["01/01/10"],
            "HomeTeam": ["Arsenal"],
            "AwayTeam": ["Chelsea"],
            "FTHG": ["1"],
            "FTAG": ["0"],
            "B365H": ["1.5"],
            "B365D": ["0"],  # invalid -> the whole 1x2 triple is dropped
            "B365A": ["5"],
        }
    )
    matches, _ = fd.parse_matches(df, "2009-2010")
    assert matches[0].odds == []


def test_latin1_encoded_file(tmp_path: Path) -> None:
    csv = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,Referee\nE0,01/01/10,Arsenal,Chelsea,1,0,Ren\xe9\n"
    path = tmp_path / "latin.csv"
    path.write_bytes(csv.encode("latin-1"))
    matches, skipped = fd.parse_matches(fd.read_csv(path), "2009-2010")
    assert skipped == []
    assert matches[0].referee == "René"


# ------------------------------------------------------------------ download / cache


def _client(calls: list[str], status: int = 200, body: bytes = b"Div,Date\nE0,01/01/10\n"):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(status, content=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_past_season_is_cached(tmp_path: Path) -> None:
    calls: list[str] = []
    client = _client(calls)
    today = date(2026, 12, 9)
    p1 = fd.fetch_season(2005, tmp_path, client=client, today=today)
    p2 = fd.fetch_season(2005, tmp_path, client=client, today=today)
    assert p1 == p2 and p1 is not None and p1.exists()
    assert p1 == tmp_path / "raw" / "E0_0506.csv"
    assert calls == ["https://www.football-data.co.uk/mmz4281/0506/E0.csv"]


def test_current_season_is_refreshed(tmp_path: Path) -> None:
    calls: list[str] = []
    client = _client(calls)
    today = date(2026, 12, 9)
    fd.fetch_season(2026, tmp_path, client=client, today=today)
    fd.fetch_season(2026, tmp_path, client=client, today=today)
    assert len(calls) == 2


def test_missing_season_and_failure_fallbacks(tmp_path: Path) -> None:
    today = date(2026, 12, 9)
    assert fd.fetch_season(2026, tmp_path, client=_client([], status=404), today=today) is None

    html = _client([], body=b"<html>error</html>")
    with pytest.raises(ValueError):
        fd.fetch_season(2026, tmp_path, client=html, today=today)

    good = fd.fetch_season(2026, tmp_path, client=_client([]), today=today)
    assert good is not None
    # now a failing refresh falls back to the cached copy
    assert fd.fetch_season(2026, tmp_path, client=html, today=today) == good


# ------------------------------------------------------------------ database upserts


def _counts(db: Session, season: str) -> tuple[int, int]:
    n_matches = db.scalar(select(func.count()).select_from(Match).where(Match.season == season))
    n_odds = db.scalar(
        select(func.count())
        .select_from(Odds)
        .join(Match, Odds.match_id == Match.id)
        .where(Match.season == season)
    )
    return n_matches, n_odds


def test_ingest_is_idempotent_and_updates(db: Session) -> None:
    season = "1999-2000"  # no real data uses this label
    matches, skipped = fd.parse_matches(fd.read_csv(OLD), season)
    expected_odds = sum(len(m.odds) for m in matches)

    first = ingest_controller.ingest_season(db, season, matches, skipped)
    assert first.matches == 3
    assert len(first.skipped) == 3
    assert sum(first.odds_by_key.values()) == expected_odds
    assert first.odds_by_key[("1x2", "pre")] == 9  # avg, max, b365 for 3 matches
    assert _counts(db, season) == (3, expected_odds)
    teams_before = db.scalar(select(func.count()).select_from(Team))

    ingest_controller.ingest_season(db, season, matches, skipped)
    assert _counts(db, season) == (3, expected_odds)
    assert db.scalar(select(func.count()).select_from(Team)) == teams_before

    # a corrected score and price update rows in place
    matches[0].stats["home_goals"] = 5
    matches[0].odds[0] = fd.ParsedOdds(
        matches[0].odds[0].bookmaker, matches[0].odds[0].market, matches[0].odds[0].timing,
        matches[0].odds[0].line, Decimal("9.99"), matches[0].odds[0].price_x, Decimal("1.5"),
    )
    ingest_controller.ingest_season(db, season, matches, [])
    assert _counts(db, season) == (3, expected_odds)
    updated = db.scalar(
        select(Match).where(Match.season == season, Match.referee == "M Riley")
    )
    assert updated is not None and updated.home_goals == 5
    assert db.scalar(
        select(func.count())
        .select_from(Odds)
        .join(Match, Odds.match_id == Match.id)
        .where(Match.season == season, Odds.price_1 == Decimal("9.99"))
    ) == 1
