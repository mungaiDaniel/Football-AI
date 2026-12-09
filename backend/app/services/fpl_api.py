"""Fantasy Premier League bootstrap-static feed: teams, players and availability.

Public, no key. One request per run, cached on disk for an hour, and sent with a User-Agent
that says who is asking. Only read here; nothing is ever sent to FPL.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from app.core.config import settings

URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
USER_AGENT = "football-ai-research/1.0 (personal, local, read-only; one request per run)"
CACHE_TTL_SECONDS = 3600
POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


class FplApiError(Exception):
    """FPL could not be reached or returned something unusable."""


def _cache_file(directory: Path | None) -> Path:
    return (directory or settings.DATA_DIR / "api_cache") / "fpl_bootstrap.json"


def fetch_bootstrap(
    *,
    client: httpx.Client | None = None,
    directory: Path | None = None,
    clock: Callable[[], float] = time.time,
    ttl: float = CACHE_TTL_SECONDS,
) -> dict[str, Any]:
    """The bootstrap-static response, from the cache if it is under an hour old."""
    path = _cache_file(directory)
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
        if clock() - float(entry["fetched_at"]) < ttl:
            return entry["data"]
    except (OSError, ValueError, KeyError):
        pass
    http = client or httpx.Client(timeout=30)
    try:
        resp = http.get(URL, headers={"User-Agent": USER_AGENT})
    except httpx.HTTPError as exc:
        raise FplApiError(f"could not reach FPL: {exc}") from exc
    if resp.status_code != 200:
        raise FplApiError(f"FPL returned {resp.status_code}")
    try:
        data = resp.json()
        data["teams"], data["elements"]  # noqa: B018 - shape check
    except (ValueError, KeyError, TypeError) as exc:
        # FPL serves a maintenance page during the season rollover, not an error status
        raise FplApiError("FPL did not return the expected data (is it updating?)") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"fetched_at": clock(), "data": data}), encoding="utf-8")
    tmp.replace(path)
    return data
