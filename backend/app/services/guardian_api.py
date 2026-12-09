"""The Guardian Open Platform content API: football articles by club tag, cached on disk.

Needs GUARDIAN_API_KEY in backend/.env (free developer key). Every response page is kept in
data/raw/guardian/<club tag>/<YYYY-MM>/page-<n>.json, and a month is marked done when its last
page has been stored, so a crawl can stop for the day and resume tomorrow where it left off.
The daily allowance is read from the response headers; the crawl stops with some of it left.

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
MIN_INTERVAL_SECONDS = 0.25  # the developer key allows 12 calls a second; stay far below
DAILY_RESERVE = 25  # stop with this many calls of the day's allowance still unused

# our canonical club name -> Guardian tag. Checked at crawl time: a tag with no articles in a
# month the club was in the league is reported, not silently treated as "no news".
TAGS: dict[str, str] = {
    "AFC Bournemouth": "football/bournemouth", "Arsenal": "football/arsenal", "Aston Villa": "football/aston-villa",
    "Brentford": "football/brentford", "Brighton & Hove Albion": "football/brighton-and-hove-albion",
    "Burnley": "football/burnley", "Cardiff City": "football/cardiff-city", "Chelsea": "football/chelsea",
    "Coventry City": "football/coventry-city", "Crystal Palace": "football/crystal-palace",
    "Everton": "football/everton", "Fulham": "football/fulham", "Huddersfield Town": "football/huddersfield-town",
    "Hull City": "football/hull-city", "Ipswich Town": "football/ipswich-town", "Leeds United": "football/leeds-united",
    "Leicester City": "football/leicester-city", "Liverpool": "football/liverpool",
    "Luton Town": "football/luton-town", "Manchester City": "football/manchester-city",
    "Manchester United": "football/manchester-united", "Middlesbrough": "football/middlesbrough",
    "Newcastle United": "football/newcastle-united", "Norwich City": "football/norwich-city",
    "Nottingham Forest": "football/nottingham-forest", "Queens Park Rangers": "football/queens-park-rangers",
    "Sheffield United": "football/sheffield-united", "Southampton": "football/southampton",
    "Stoke City": "football/stokecity", "Sunderland": "football/sunderland", "Swansea City": "football/swansea-city",
    "Tottenham Hotspur": "football/tottenham-hotspur", "Watford": "football/watford",
    "West Bromwich Albion": "football/west-bromwich-albion", "West Ham United": "football/west-ham-united",
    "Wolverhampton Wanderers": "football/wolverhampton-wanderers",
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

    def _request(self, tag: str, start: date, end: date, page: int) -> dict[str, Any]:
        if not self._key:
            raise MissingGuardianKeyError("GUARDIAN_API_KEY is not set; add it to backend/.env")
        if self.remaining_today is not None and self.remaining_today <= self._reserve:
            raise AllowanceReached(f"{self.remaining_today} calls of today's allowance left; resume tomorrow")
        wait = MIN_INTERVAL_SECONDS - (self._clock() - self._last_call)
        if wait > 0:
            self._sleep(wait)
        params = {
            "section": "football", "tag": tag, "from-date": start.isoformat(), "to-date": end.isoformat(),
            "page-size": PAGE_SIZE, "page": page, "order-by": "oldest", "show-fields": "headline,trailText",
            "api-key": self._key,
        }
        try:
            resp = self._http.get(URL, params=params, headers={"User-Agent": USER_AGENT})
        except httpx.HTTPError as exc:
            raise GuardianError(f"could not reach the Guardian API: {exc}") from exc
        self._last_call = self._clock()
        self.calls += 1
        self._read_allowance(resp)
        if resp.status_code == 429:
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

    def _unit_dir(self, tag: str, first_day: date) -> Path:
        return self._dir / _slug(tag) / first_day.strftime("%Y-%m")

    def fetch_unit(self, tag: str, first_day: date, *, final: bool = True) -> UnitResult:
        """All pages for one club tag in one month. `final=False` (the current month) is never marked done."""
        folder = self._unit_dir(tag, first_day)
        label = first_day.strftime("%Y-%m")
        marker = folder / "done.json"
        if final and marker.exists():
            info = json.loads(marker.read_text(encoding="utf-8"))
            return UnitResult(tag, label, info["articles"], info["pages"], True)
        end = next_month(first_day) - timedelta(days=1)
        page, total = 1, 0
        while True:
            cached = folder / f"page-{page}.json"
            if final and cached.exists():
                body = json.loads(cached.read_text(encoding="utf-8"))
            else:
                body = self._request(tag, first_day, end, page)
                folder.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps(body), encoding="utf-8")
            total += len(body["results"])
            if page >= int(body["pages"]):
                break
            page += 1
        if final:
            marker.write_text(json.dumps({"articles": total, "pages": page, "finished": datetime.now(timezone.utc).isoformat()}),
                              encoding="utf-8")
        return UnitResult(tag, label, total, page, False)

    def crawl(self, clubs: list[str], first: date, last: date, *, today: date | None = None) -> Iterator[UnitResult]:
        """Every (club, month) unit, newest month last. Raises AllowanceReached when the day is used up.

        Already-cached months cost nothing, so running this daily simply continues the job.
        """
        today = today or date.today()
        for first_day in months(first, last):
            for club in clubs:
                final = next_month(first_day) <= today  # a month still running keeps being refreshed
                yield self.fetch_unit(TAGS[club], first_day, final=final)


# ---------------------------------------------------------------------- reading the cache


def load_articles(directory: Path | None = None, tags: list[str] | None = None) -> pd.DataFrame:
    """Every cached article as a frame: tag, id, date (UTC, naive), title, trail, url. Oldest first."""
    root = directory or settings.DATA_DIR / "raw" / "guardian"
    rows = []
    for folder in sorted(root.glob("*/*")) if root.exists() else []:
        tag = folder.parent.name.replace("_", "/", 1)
        if tags is not None and tag not in tags:
            continue
        for page in sorted(folder.glob("page-*.json")):
            for a in json.loads(page.read_text(encoding="utf-8"))["results"]:
                fields = a.get("fields") or {}
                rows.append((tag, a["id"], a["webPublicationDate"], a.get("webTitle", ""),
                             fields.get("trailText", "") or "", a.get("webUrl", "")))
    frame = pd.DataFrame(rows, columns=["tag", "id", "date", "title", "trail", "url"])
    if frame.empty:
        return frame
    frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.tz_localize(None)
    return frame.drop_duplicates(["tag", "id"]).sort_values("date").reset_index(drop=True)


def latest_articles(tag: str, n: int = 3, directory: Path | None = None, now: datetime | None = None) -> list[dict[str, Any]]:
    """The newest `n` cached articles for a club tag (title, url, published), newest first.

    Reads only the most recent month folders, so it stays cheap with years of cache. Articles
    dated after `now` are ignored. Returns [] when nothing is cached for the tag.
    """
    root = (directory or settings.DATA_DIR / "raw" / "guardian") / _slug(tag)
    now = now or datetime.now(timezone.utc)
    found: list[dict[str, Any]] = []
    for folder in sorted((p for p in root.glob("*") if p.is_dir()), reverse=True) if root.exists() else []:
        for page in sorted(folder.glob("page-*.json")):
            for a in json.loads(page.read_text(encoding="utf-8"))["results"]:
                published = datetime.fromisoformat(a["webPublicationDate"].replace("Z", "+00:00"))
                if published <= now:
                    found.append({"title": a.get("webTitle", ""), "url": a.get("webUrl", ""), "published": published})
        if len(found) >= n:
            break
    found.sort(key=lambda a: a["published"], reverse=True)
    return found[:n]


def refresh_recent(client: GuardianClient, clubs: list[str], today: date | None = None) -> int:
    """Re-fetch the current month (and last month during its first days) for these clubs; returns units fetched."""
    today = today or date.today()
    first = month_start(today)
    starts = [first] if today.day > 7 else [month_start(first - timedelta(days=1)), first]
    count = 0
    for start in starts:
        for club in clubs:
            client.fetch_unit(TAGS[club], start, final=False)
            count += 1
    return count
