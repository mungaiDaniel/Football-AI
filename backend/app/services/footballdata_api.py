"""Client for the football-data.org v4 API (Premier League only).

Respects the free tier's 10 requests/minute (a sliding window within this process) and
caches each distinct request as a JSON file in data/api_cache/ for one hour.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from app.core.config import settings

log = logging.getLogger(__name__)

BASE_URL = "https://api.football-data.org/v4"
COMPETITION = "PL"
CACHE_TTL_SECONDS = 3600
MAX_REQUESTS_PER_MINUTE = 10


class FootballDataApiError(Exception):
    """The API could not be reached or returned an error."""


class PlanRestrictedError(FootballDataApiError):
    """The requested competition or season is outside the API plan (HTTP 403 "restricted")."""


class MissingApiKeyError(FootballDataApiError):
    """FOOTBALL_DATA_API_KEY is not set."""


class FootballDataClient:
    """Small cached, rate-limited wrapper around the football-data.org API."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        cache_dir: Path | None = None,
        cache_ttl: float = CACHE_TTL_SECONDS,
        max_per_minute: int = MAX_REQUESTS_PER_MINUTE,
        http: httpx.Client | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = settings.FOOTBALL_DATA_API_KEY if api_key is None else api_key
        self._cache_dir = cache_dir or settings.DATA_DIR / "api_cache"
        self._ttl = cache_ttl
        self._max_per_minute = max_per_minute
        self._http = http or httpx.Client(timeout=30)
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[float] = deque()  # timestamps of requests in the last minute

    # ------------------------------------------------------------------ plumbing

    def _cache_path(self, url: str, params: dict[str, Any]) -> Path:
        raw = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        return self._cache_dir / f"{hashlib.sha256(raw.encode()).hexdigest()[:24]}.json"

    def _read_cache(self, path: Path) -> Any | None:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            if self._clock() - float(entry["fetched_at"]) < self._ttl:
                return entry["data"]
        except (OSError, ValueError, KeyError):
            pass
        return None

    def _write_cache(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fetched_at": self._clock(), "data": data}), encoding="utf-8")
        tmp.replace(path)

    def _wait_for_slot(self) -> None:
        """Block until sending a request keeps us within the per-minute limit."""
        while True:
            now = self._clock()
            while self._sent and now - self._sent[0] >= 60:
                self._sent.popleft()
            if len(self._sent) < self._max_per_minute:
                self._sent.append(now)
                return
            self._sleep(max(60 - (now - self._sent[0]), 0.1))

    def _get(self, path: str, params: dict[str, Any], *, refresh: bool = False) -> Any:
        url = f"{BASE_URL}{path}"
        cache_file = self._cache_path(url, params)
        if not refresh:
            cached = self._read_cache(cache_file)
            if cached is not None:
                return cached

        if not self._api_key:
            raise MissingApiKeyError(
                "FOOTBALL_DATA_API_KEY is not set; add it to backend/.env"
            )
        self._wait_for_slot()
        try:
            resp = self._http.get(url, params=params, headers={"X-Auth-Token": self._api_key})
        except httpx.HTTPError as exc:
            raise FootballDataApiError(f"could not reach football-data.org: {exc}") from exc
        if resp.status_code == 429:
            raise FootballDataApiError("football-data.org rate limit hit (429); try again shortly")
        if resp.status_code == 403 and "restricted" in resp.text.lower():
            # the key is valid but the free plan does not include this competition or season
            raise PlanRestrictedError(f"{path} season {params.get('season')} is not in this API plan")
        if resp.status_code in (401, 403):
            raise FootballDataApiError(
                f"football-data.org rejected the request ({resp.status_code}); check the API key"
            )
        if resp.status_code >= 400:
            raise FootballDataApiError(f"football-data.org returned {resp.status_code}")
        data = resp.json()
        self._write_cache(cache_file, data)
        return data

    # ------------------------------------------------------------------ endpoints

    def get_season(self, season_start_year: int, *, refresh: bool = False) -> dict[str, Any]:
        """Full response for a season: top-level `competition` plus the `matches` list."""
        return self._get(
            f"/competitions/{COMPETITION}/matches",
            {"season": season_start_year},
            refresh=refresh,
        )

    def get_competition_matches(
        self, code: str, season_start_year: int, *, refresh: bool = False
    ) -> list[dict[str, Any]]:
        """All matches of another competition (e.g. "CL") for a season.

        Raises PlanRestrictedError when the free plan does not cover that competition or season.
        """
        data = self._get(f"/competitions/{code}/matches", {"season": season_start_year}, refresh=refresh)
        return list(data.get("matches", []))

    def get_matches(self, season_start_year: int, *, refresh: bool = False) -> list[dict[str, Any]]:
        """All Premier League matches of the season that starts in `season_start_year`."""
        return list(self.get_season(season_start_year, refresh=refresh).get("matches", []))
