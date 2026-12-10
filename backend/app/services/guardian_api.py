"""The Guardian Open Platform content API: football articles by club tag, cached on disk.

Needs GUARDIAN_API_KEY in backend/.env (free developer key: 60 calls a minute, 500 a day).
Every response page is kept in data/raw/guardian/<club tag>/<unit>/page-<n>.json where the unit is
a season ("2016-2017", crawled) or a month ("2026-12", the recent-headlines refresh). A unit is
marked done when its last page has been stored, so a crawl can stop for the day and resume
tomorrow where it left off. The daily allowance is read from the response headers (the
x-ratelimit-remaining-day header); the crawl stops with some of it left.

Only headline, standfirst, date and link are requested and kept: public text about teams.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from app.core.config import settings

URL = "https://content.guardianapis.com/search"
USER_AGENT = "football-ai-research/1.0 (personal, local, read-only)"
PAGE_SIZE = 200
MINUTE_WAIT_SECONDS = 62  # after a 429 with daily allowance left, wait for the minute window
MINUTE_RETRIES = 3
CONNECTION_RETRIES = 3  # a dropped connection is retried (with a growing pause) before the crawl gives up
LIVE_DAYS = 7  # the live headlines cover the last week
LIVE_LABEL = "live"  # cache folder of the live fetch, rewritten on every run
EXCLUDED_TONES = ("tone/minutebyminute", "tone/matchreports")  # live blogs and match reports are never used
SCHEMA = 2  # cache layout: pages carry type, tone tags and lastModified (schema 1 had only headline and trailText)
MIN_INTERVAL_SECONDS = 1.1  # the developer key allows 60 calls a minute
DAILY_RESERVE = 30  # the historical crawl stops with this many calls unused: the live fetch (about 20 calls) comes first each day

# our canonical club name -> Guardian tag (verified against the live tags endpoint, 2026-12). Checked at crawl time: a tag with no articles in a
# month the club was in the league is reported, not silently treated as "no news".
TAGS: dict[str, str] = {
    "AFC Bournemouth": "football/bournemouth", "Arsenal": "football/arsenal", "Aston Villa": "football/aston-villa",
    "Brentford": "football/brentford", "Brighton & Hove Albion": "football/brightonfootball",
    "Burnley": "football/burnley", "Cardiff City": "football/cardiffcity", "Chelsea": "football/chelsea",
    "Coventry City": "football/coventry", "Crystal Palace": "football/crystalpalace",
    "Everton": "football/everton", "Fulham": "football/fulham", "Huddersfield Town": "football/huddersfield",
    "Hull City": "football/hullcity", "Ipswich Town": "football/ipswichtown", "Leeds United": "football/leedsunited",
    "Leicester City": "football/leicestercity", "Liverpool": "football/liverpool",
    "Luton Town": "football/lutontown", "Manchester City": "football/manchestercity",
    "Manchester United": "football/manchester-united", "Middlesbrough": "football/middlesbrough",
    "Newcastle United": "football/newcastleunited", "Norwich City": "football/norwichcity",
    "Nottingham Forest": "football/nottinghamforest", "Queens Park Rangers": "football/queens-park-rangers",
    "Sheffield United": "football/sheffieldunited", "Southampton": "football/southampton",
    "Stoke City": "football/stokecity", "Sunderland": "football/sunderland", "Swansea City": "football/swansea",
    "Tottenham Hotspur": "football/tottenham-hotspur", "Watford": "football/watford",
    "West Bromwich Albion": "football/westbrom", "West Ham United": "football/westhamunited",
    "Wolverhampton Wanderers": "football/wolves",
}


class GuardianError(Exception):
    """The API could not be reached or returned something unusable."""


class MissingGuardianKeyError(GuardianError):
    """GUARDIAN_API_KEY is not set."""


class AllowanceReached(GuardianError):
    """The day's call allowance is (nearly) used up; resume tomorrow."""


@dataclass
class UnitResult:
    """One (club tag, month) unit of the crawl."""

    tag: str
    month: str
    articles: int
    pages: int
    from_cache: bool


def _slug(tag: str) -> str:
    return tag.replace("/", "_")


def month_start(day: date) -> date:
    return day.replace(day=1)


def next_month(day: date) -> date:
    return (day.replace(day=1) + timedelta(days=32)).replace(day=1)


def months(first: date, last: date) -> list[date]:
    """First days of each month from `first`'s month to `last`'s month, oldest first."""
    out, d = [], month_start(first)
    while d <= last:
        out.append(d)
        d = next_month(d)
    return out


class GuardianClient:
    """Cached, polite crawler for club tags."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        directory: Path | None = None,
        http: httpx.Client | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        reserve: int = DAILY_RESERVE,
    ) -> None:
        self._key = settings.GUARDIAN_API_KEY if api_key is None else api_key
        self._dir = directory or settings.DATA_DIR / "raw" / "guardian"
        self._http = http or httpx.Client(timeout=30)
        self._clock, self._sleep, self._reserve = clock, sleep, reserve
        self._last_call = 0.0
        self.remaining_today: int | None = None  # from the response headers, once known
        self.calls = 0

    # ------------------------------------------------------------------ one request

    def _request(self, tag: str, start: date, end: date, page: int, _retry: int = 0) -> dict[str, Any]:
        if not self._key:
            raise MissingGuardianKeyError("GUARDIAN_API_KEY is not set; add it to backend/.env")
        if self.remaining_today is not None and self.remaining_today <= self._reserve:
            raise AllowanceReached(f"{self.remaining_today} calls of today's allowance left; resume tomorrow")
        wait = MIN_INTERVAL_SECONDS - (self._clock() - self._last_call)
        if wait > 0:
            self._sleep(wait)
        params = {
            "section": "football", "tag": tag, "from-date": start.isoformat(), "to-date": end.isoformat(),
            "page-size": PAGE_SIZE, "page": page, "order-by": "oldest", "show-fields": "headline,trailText,lastModified",
            "show-tags": "tone",
            "api-key": self._key,
        }
        resp = None
        for attempt in range(CONNECTION_RETRIES + 1):
            try:
                resp = self._http.get(URL, params=params, headers={"User-Agent": USER_AGENT})
                break
            except httpx.TransportError as exc:  # disconnects, timeouts: transient
                if attempt == CONNECTION_RETRIES:
                    raise GuardianError(f"could not reach the Guardian API: {exc}") from exc
                self._sleep(5 * 3 ** attempt)
            except httpx.HTTPError as exc:
                raise GuardianError(f"could not reach the Guardian API: {exc}") from exc
        self._last_call = self._clock()
        self.calls += 1
        self._read_allowance(resp)
        if resp.status_code == 429:
            # per-minute limit with the day's allowance left: wait it out; otherwise the day is used up
            if self.remaining_today is not None and self.remaining_today > self._reserve and _retry < MINUTE_RETRIES:
                self._sleep(MINUTE_WAIT_SECONDS)
                return self._request(tag, start, end, page, _retry + 1)
            raise AllowanceReached("the Guardian API answered 429 (rate or daily limit); resume later")
        if resp.status_code in (401, 403):
            raise GuardianError(f"the Guardian API rejected the key ({resp.status_code})")
        if resp.status_code != 200:
            raise GuardianError(f"the Guardian API returned {resp.status_code}")
        try:
            body = resp.json()["response"]
            body["results"], body["pages"]  # noqa: B018 - shape check
        except (ValueError, KeyError, TypeError) as exc:
            raise GuardianError("unexpected response shape from the Guardian API") from exc
        return body

    def _read_allowance(self, resp: httpx.Response) -> None:
        """The remaining daily calls, from whichever header carries them (names vary in case)."""
        for name, value in resp.headers.items():
            if "ratelimit" in name.lower() and "remaining" in name.lower() and "day" in name.lower():
                try:
                    self.remaining_today = int(float(value))
                except ValueError:
                    pass

    # ------------------------------------------------------------------ one unit (tag, month)

    def _fetch_range(self, tag: str, label: str, start: date, end: date, *, final: bool) -> UnitResult:
        """All pages of `tag` articles dated start..end, cached under <tag>/<label>/.

        `final=False` (a period still running) is always re-fetched and never marked done.
        """
        folder = self._dir / _slug(tag) / label
        marker = folder / "done.json"
        info = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else None
        current = info is not None and info.get("schema") == SCHEMA  # an older layout is fetched again
        if final and current:
            return UnitResult(tag, label, info["articles"], info["pages"], True)
        if final and info is not None:
            marker.unlink()  # re-fetching; not done again until every page is stored
        page, total = 1, 0
        while True:
            cached = folder / f"page-{page}.json"
            if final and cached.exists() and current:
                body = json.loads(cached.read_text(encoding="utf-8"))
            else:
                body = self._request(tag, start, end, page)
                folder.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps(body), encoding="utf-8")
            total += len(body["results"])
            if page >= int(body["pages"]):
                break
            page += 1
        for stale in folder.glob("page-*.json"):  # leftovers of an older, longer fetch
            if int(stale.stem.split("-")[1]) > page:
                stale.unlink()
        if final:
            marker.write_text(json.dumps({"articles": total, "pages": page, "schema": SCHEMA,
                                          "finished": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
        return UnitResult(tag, label, total, page, False)

    def fetch_unit(self, tag: str, first_day: date, *, final: bool = True) -> UnitResult:
        """One club tag for one calendar month."""
        return self._fetch_range(tag, first_day.strftime("%Y-%m"), first_day, next_month(first_day) - timedelta(days=1), final=final)

    def fetch_season(self, tag: str, season: str, *, final: bool = True) -> UnitResult:
        """One club tag for one season ("2016-2017"): from late July to early June."""
        start, end = season_window(season)
        return self._fetch_range(tag, season, start, end, final=final)

    def fetch_live(self, tag: str, today: date | None = None) -> UnitResult:
        """The last LIVE_DAYS days of one club tag, cached under <tag>/live/ (rewritten each run, never marked done)."""
        today = today or date.today()
        return self._fetch_range(tag, LIVE_LABEL, today - timedelta(days=LIVE_DAYS), today, final=False)

    def crawl(self, club_seasons: dict[str, list[str]], *, today: date | None = None) -> Iterator[UnitResult]:
        """Every (club, season) unit, oldest season first. Raises AllowanceReached when the day is used up.

        `club_seasons` maps a canonical club name to the seasons it played in the league. Already
        cached seasons cost nothing, so running this daily simply continues the job; the season
        that is still running is refreshed every time.
        """
        today = today or date.today()
        for season in sorted({s for seasons in club_seasons.values() for s in seasons}):
            final = season_window(season)[1] < today
            for club in sorted(club_seasons):
                if season in club_seasons[club]:
                    yield self.fetch_season(TAGS[club], season, final=final)


def season_window(season: str) -> tuple[date, date]:
    """The article window for a season: 25 July of its first year to 5 June of its second."""
    first = int(season[:4])
    return date(first, 7, 25), date(first + 1, 6, 5)


def is_excluded(article: dict[str, Any]) -> bool:
    """A live blog, or a match report / minute-by-minute piece (by its tone tags, when the cache has them)."""
    if article.get("type") == "liveblog":
        return True
    return any(t.get("id") in EXCLUDED_TONES for t in article.get("tags", []))


def _unit_done(marker: Path) -> bool:
    """A unit counts as done only in the current cache layout."""
    return marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("schema") == SCHEMA


def crawl_progress(club_seasons: dict[str, list[str]], directory: Path | None = None) -> dict[str, tuple[int, int]]:
    """Per season: (club-season units cached and finished, units wanted)."""
    root = directory or settings.DATA_DIR / "raw" / "guardian"
    out: dict[str, list[int]] = {}
    for club, seasons in club_seasons.items():
        for season in seasons:
            done, want = out.setdefault(season, [0, 0])
            out[season] = [done + _unit_done(root / _slug(TAGS[club]) / season / "done.json"), want + 1]
    return {s: (v[0], v[1]) for s, v in sorted(out.items())}


# ---------------------------------------------------------------------- reading the cache


def load_articles(directory: Path | None = None, tags: list[str] | None = None) -> pd.DataFrame:
    """Every cached article as a frame: tag, id, date (UTC, naive), title, trail, url, type, tones, modified.

    `tones` is the tuple of tone tags (None in the older cache layout) and `modified` the last-modified time (NaT there). Oldest first.
    """
    root = directory or settings.DATA_DIR / "raw" / "guardian"
    rows = []
    for folder in sorted(root.glob("*/*")) if root.exists() else []:
        tag = folder.parent.name.replace("_", "/", 1)
        if tags is not None and tag not in tags:
            continue
        for page in sorted(folder.glob("page-*.json")):
            for a in json.loads(page.read_text(encoding="utf-8"))["results"]:
                fields = a.get("fields") or {}
                tones = tuple(t["id"] for t in a["tags"] if t["id"].startswith("tone/")) if "tags" in a else None
                rows.append((tag, a["id"], a["webPublicationDate"], a.get("webTitle", ""),
                             fields.get("trailText", "") or "", a.get("webUrl", ""), a.get("type", ""),
                             tones, fields.get("lastModified")))
    frame = pd.DataFrame(rows, columns=["tag", "id", "date", "title", "trail", "url", "type", "tones", "modified"])
    if frame.empty:
        return frame
    frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.tz_localize(None)
    frame["modified"] = pd.to_datetime(frame["modified"], utc=True).dt.tz_localize(None)  # NaT when not cached
    return frame.drop_duplicates(["tag", "id"]).sort_values("date").reset_index(drop=True)


def _cached_articles(root: Path, now: datetime) -> list[dict[str, Any]]:
    """Articles of one club's cache folder published up to `now`, live blogs and match reports removed, unique by URL."""
    found: dict[str, dict[str, Any]] = {}
    for folder in sorted((p for p in root.glob("*") if p.is_dir()), reverse=True) if root.exists() else []:
        for page in sorted(folder.glob("page-*.json")):
            for a in json.loads(page.read_text(encoding="utf-8"))["results"]:
                published = datetime.fromisoformat(a["webPublicationDate"].replace("Z", "+00:00"))
                if published <= now and not is_excluded(a):  # a season folder and a month folder can hold the same article
                    found[a.get("webUrl", "")] = {"title": a.get("webTitle", ""), "url": a.get("webUrl", ""), "published": published}
    return sorted(found.values(), key=lambda a: a["published"], reverse=True)


def latest_articles(tag: str, n: int = 3, directory: Path | None = None, now: datetime | None = None) -> list[dict[str, Any]]:
    """The newest `n` cached articles for a club tag (title, url, published), newest first.

    Live blogs and match reports are left out; articles dated after `now` are ignored.
    Returns [] when nothing is cached for the tag.
    """
    root = (directory or settings.DATA_DIR / "raw" / "guardian") / _slug(tag)
    return _cached_articles(root, now or datetime.now(timezone.utc))[:n]


def refresh_live(client: GuardianClient, clubs: list[str], today: date | None = None) -> int:
    """Fetch the last week of articles for these clubs (about one call each); returns the units fetched."""
    count = 0
    for club in clubs:
        client.fetch_live(TAGS[club], today)
        count += 1
    return count
