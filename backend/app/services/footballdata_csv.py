"""Download and parse Premier League season CSVs from football-data.co.uk.

Column sets differ by season (older files use BbAv.../BbMx... aggregates, newer ones
Avg/Max plus closing "C" columns), so every column is optional and several spellings
are tried in order.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from app.services.team_names import UnknownTeamError, canonical_name

log = logging.getLogger(__name__)

BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"  # upcoming matches with pre-match odds
SOURCE = "football-data.co.uk"
PREMIER_LEAGUE_DIV = "E0"
UK_TZ = ZoneInfo("Europe/London")

# Match column -> CSV column.
STAT_COLUMNS: dict[str, str] = {
    "home_goals": "FTHG",
    "away_goals": "FTAG",
    "ht_home_goals": "HTHG",
    "ht_away_goals": "HTAG",
    "home_shots": "HS",
    "away_shots": "AS",
    "home_shots_on_target": "HST",
    "away_shots_on_target": "AST",
    "home_corners": "HC",
    "away_corners": "AC",
    "home_fouls": "HF",
    "away_fouls": "AF",
    "home_yellow": "HY",
    "away_yellow": "AY",
    "home_red": "HR",
    "away_red": "AR",
}

# bookmaker -> candidate column tuples, tried in order (first complete one wins).
_BOOKS = ("avg", "max", "b365", "pinnacle")
X12_PRE: dict[str, list[tuple[str, ...]]] = {
    "avg": [("AvgH", "AvgD", "AvgA"), ("BbAvH", "BbAvD", "BbAvA")],
    "max": [("MaxH", "MaxD", "MaxA"), ("BbMxH", "BbMxD", "BbMxA")],
    "b365": [("B365H", "B365D", "B365A")],
    "pinnacle": [("PSH", "PSD", "PSA")],
}
X12_CLOSING: dict[str, list[tuple[str, ...]]] = {
    "avg": [("AvgCH", "AvgCD", "AvgCA")],
    "max": [("MaxCH", "MaxCD", "MaxCA")],
    "b365": [("B365CH", "B365CD", "B365CA")],
    "pinnacle": [("PSCH", "PSCD", "PSCA")],
}
OU25_PRE: dict[str, list[tuple[str, ...]]] = {
    "avg": [("Avg>2.5", "Avg<2.5"), ("BbAv>2.5", "BbAv<2.5")],
    "max": [("Max>2.5", "Max<2.5"), ("BbMx>2.5", "BbMx<2.5")],
    "b365": [("B365>2.5", "B365<2.5")],
    "pinnacle": [("P>2.5", "P<2.5")],
}
OU25_CLOSING: dict[str, list[tuple[str, ...]]] = {
    "avg": [("AvgC>2.5", "AvgC<2.5")],
    "max": [("MaxC>2.5", "MaxC<2.5")],
    "b365": [("B365C>2.5", "B365C<2.5")],
    "pinnacle": [("PC>2.5", "PC<2.5")],
}
AH_PRE_LINE = ("AHh", "BbAHh")
AH_PRE: dict[str, list[tuple[str, ...]]] = {
    "avg": [("AvgAHH", "AvgAHA"), ("BbAvAHH", "BbAvAHA")],
    "max": [("MaxAHH", "MaxAHA"), ("BbMxAHH", "BbMxAHA")],
    "b365": [("B365AHH", "B365AHA")],
    "pinnacle": [("PAHH", "PAHA")],
}
AH_CLOSING_LINE = ("AHCh",)
AH_CLOSING: dict[str, list[tuple[str, ...]]] = {
    "avg": [("AvgCAHH", "AvgCAHA")],
    "max": [("MaxCAHH", "MaxCAHA")],
    "b365": [("B365CAHH", "B365CAHA")],
    "pinnacle": [("PCAHH", "PCAHA")],
}


@dataclass(frozen=True)
class ParsedOdds:
    """One odds row. 1x2: home/draw/away. ou25: over->price_1, under->price_2.
    ah: home->price_1, away->price_2, line = home handicap."""

    bookmaker: str
    market: str
    timing: str
    line: Decimal | None
    price_1: Decimal
    price_x: Decimal | None
    price_2: Decimal


@dataclass
class ParsedMatch:
    season: str
    date: date
    kickoff_utc: datetime | None
    home_team: str
    away_team: str
    status: str
    stats: dict[str, int | None]
    referee: str | None
    odds: list[ParsedOdds] = field(default_factory=list)
    source: str = SOURCE


@dataclass(frozen=True)
class SkippedRow:
    season: str
    line_number: int  # line in the CSV file (header is line 1)
    reason: str


# ---------------------------------------------------------------- seasons / download


def season_code(start_year: int) -> str:
    """URL code for a season, e.g. 2005 -> '0506'."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    """Season label used in the database, e.g. 2005 -> '2005-2006'."""
    return f"{start_year}-{start_year + 1}"


def current_season_start(today: date | None = None) -> int:
    """Start year of the season in progress (seasons begin in August)."""
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def csv_path(data_dir: Path, start_year: int) -> Path:
    """Cache location of a season's raw CSV."""
    return Path(data_dir) / "raw" / f"E0_{season_code(start_year)}.csv"


def fetch_season(
    start_year: int,
    data_dir: Path,
    *,
    force: bool = False,
    client: httpx.Client | None = None,
    today: date | None = None,
) -> Path | None:
    """Return the cached CSV path for a season, downloading it when needed.

    Finished seasons are downloaded once and reused; the current season is always
    re-downloaded. If a refresh fails but a cached copy exists, the cache is used.
    Returns None when the season does not exist upstream and nothing is cached.
    """
    path = csv_path(data_dir, start_year)
    is_current = start_year >= current_season_start(today)
    if path.exists() and not force and not is_current:
        return path

    url = BASE_URL.format(code=season_code(start_year))
    own_client = client is None
    http = client or httpx.Client(timeout=30, follow_redirects=True)
    try:
        resp = http.get(url)
        if resp.status_code == 404:
            return path if path.exists() else None
        resp.raise_for_status()
        content = resp.content
        if not content.lstrip(b"\xef\xbb\xbf").startswith(b"Div"):
            raise ValueError(f"{url} did not return a football-data CSV")
    except (httpx.HTTPError, ValueError) as exc:
        if path.exists():
            log.warning("refresh of %s failed (%s); using cached copy", url, exc)
            return path
        raise
    finally:
        if own_client:
            http.close()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)
    return path


def fixtures_path(data_dir: Path) -> Path:
    """Cache location of the upcoming-fixtures CSV."""
    return Path(data_dir) / "raw" / "fixtures.csv"


def fetch_fixtures(data_dir: Path, *, client: httpx.Client | None = None) -> Path:
    """Download the upcoming-fixtures CSV (pre-match odds for the next round or two); falls back to the cached copy.

    Raises if the download fails and nothing is cached. Certificate verification is never turned off.
    """
    path = fixtures_path(data_dir)
    own_client = client is None
    http = client or httpx.Client(timeout=30, follow_redirects=True)
    try:
        resp = http.get(FIXTURES_URL)
        resp.raise_for_status()
        content = resp.content
        if not content.lstrip(b"\xef\xbb\xbf").startswith(b"Div"):
            raise ValueError(f"{FIXTURES_URL} did not return a football-data CSV")
    except (httpx.HTTPError, ValueError) as exc:
        if path.exists():
            log.warning("refresh of %s failed (%s); using cached copy", FIXTURES_URL, exc)
            return path
        raise
    finally:
        if own_client:
            http.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)
    return path


# ---------------------------------------------------------------- parsing


def read_csv(path: Path) -> pd.DataFrame:
    """Read a season CSV as strings, trying UTF-8 first and falling back to latin-1."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    df = pd.read_csv(io.StringIO(text), dtype=str, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df.dropna(how="all")


def parse_date(value: object) -> date | None:
    """Parse dd/mm/yy or dd/mm/yyyy; None if it is neither."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _kickoff_utc(day: date, time_text: object) -> datetime | None:
    """Combine a date with the CSV's UK local 'HH:MM' time into a UTC datetime."""
    if not isinstance(time_text, str):
        return None
    try:
        hh, mm = time_text.strip().split(":")[:2]
        local = datetime(day.year, day.month, day.day, int(hh), int(mm), tzinfo=UK_TZ)
    except ValueError:
        return None
    return local.astimezone(ZoneInfo("UTC"))


def _int(row: dict, col: str) -> int | None:
    value = row.get(col)
    if value is None or pd.isna(value):
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def _price(row: dict, col: str) -> Decimal | None:
    """A decimal price strictly above 1.0, otherwise None."""
    value = row.get(col)
    if value is None or pd.isna(value):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return Decimal(str(round(number, 3))) if number > 1.0 else None


def _line(row: dict, cols: tuple[str, ...]) -> Decimal | None:
    for col in cols:
        value = row.get(col)
        if value is None or pd.isna(value):
            continue
        try:
            return Decimal(str(round(float(value), 2)))
        except ValueError:
            continue
    return None


def _first_complete(row: dict, candidates: list[tuple[str, ...]]) -> tuple[Decimal, ...] | None:
    """Prices from the first candidate column group where every column has a valid price."""
    for cols in candidates:
        prices = [_price(row, c) for c in cols]
        if all(p is not None for p in prices):
            return tuple(prices)  # type: ignore[arg-type]
    return None


def _extract_odds(row: dict) -> list[ParsedOdds]:
    out: list[ParsedOdds] = []
    for timing, x12, ou, ah, ah_line_cols in (
        ("pre", X12_PRE, OU25_PRE, AH_PRE, AH_PRE_LINE),
        ("closing", X12_CLOSING, OU25_CLOSING, AH_CLOSING, AH_CLOSING_LINE),
    ):
        ah_line = _line(row, ah_line_cols)
        for book in _BOOKS:
            p = _first_complete(row, x12[book])
            if p:
                out.append(ParsedOdds(book, "1x2", timing, None, p[0], p[1], p[2]))
            p = _first_complete(row, ou[book])
            if p:
                out.append(ParsedOdds(book, "ou25", timing, Decimal("2.5"), p[0], None, p[1]))
            p = _first_complete(row, ah[book])
            if p and ah_line is not None:
                out.append(ParsedOdds(book, "ah", timing, ah_line, p[0], None, p[1]))
    return out


def parse_matches(df: pd.DataFrame, season: str) -> tuple[list[ParsedMatch], list[SkippedRow]]:
    """Turn a season DataFrame into parsed matches plus the rows that had to be skipped."""
    matches: list[ParsedMatch] = []
    skipped: list[SkippedRow] = []
    seen: set[tuple[str, str]] = set()

    for index, series in df.iterrows():
        line_number = int(index) + 2
        row = series.to_dict()

        def skip(reason: str) -> None:
            skipped.append(SkippedRow(season, line_number, reason))

        day = parse_date(row.get("Date"))
        if day is None:
            skip(f"unparseable date: {row.get('Date')!r}")
            continue
        raw_home, raw_away = row.get("HomeTeam"), row.get("AwayTeam")
        if not isinstance(raw_home, str) or not isinstance(raw_away, str):
            skip("missing team name")
            continue
        try:
            home, away = canonical_name(raw_home), canonical_name(raw_away)
        except UnknownTeamError as exc:
            skip(str(exc))
            continue
        if home == away:
            skip("home and away team are the same")
            continue
        if (home, away) in seen:
            skip(f"duplicate fixture in season: {home} v {away}")
            continue

        stats = {name: _int(row, col) for name, col in STAT_COLUMNS.items()}
        has_home, has_away = stats["home_goals"] is not None, stats["away_goals"] is not None
        if has_home != has_away:
            skip("incomplete full-time score")
            continue

        seen.add((home, away))
        referee = row.get("Referee")
        matches.append(
            ParsedMatch(
                season=season,
                date=day,
                kickoff_utc=_kickoff_utc(day, row.get("Time")),
                home_team=home,
                away_team=away,
                status="finished" if has_home else "scheduled",
                stats=stats,
                referee=referee.strip() if isinstance(referee, str) and referee.strip() else None,
                odds=_extract_odds(row),
            )
        )
    return matches, skipped
