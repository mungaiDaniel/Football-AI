"""A once-a-day availability check of Understat's league-data endpoint.

Understat moved its data behind an AJAX endpoint and was serving a maintenance page. This makes at most
ONE request per calendar day (a failed attempt also counts, so a down site is never hammered) and remembers
the answer in data/raw/understat/probe.json. When the endpoint finally returns JSON, the response is saved
once as tests/fixtures/understat_league_2024.json for the xG rewrite. It does nothing else.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)

URL = "https://understat.com/getLeagueData/EPL/2024"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json",
    "X-Requested-With": "XMLHttpRequest",
    "Referer": "https://understat.com/league/EPL/2024",
}
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "understat_league_2024.json"
MSG_AVAILABLE = "UNDERSTAT AVAILABLE - ready for xG rewrite"
MSG_UNAVAILABLE = "Understat still unavailable"


@dataclass(frozen=True)
class ProbeResult:
    checked: bool  # False when today's request was already made
    available: bool
    checked_on: str | None  # ISO date of the request this answer comes from
    message: str


def state_path(data_dir: Path) -> Path:
    return Path(data_dir) / "raw" / "understat" / "probe.json"


def read_state(data_dir: Path) -> dict[str, Any]:
    """The remembered answer ({} if there is none or it is unreadable)."""
    try:
        return json.loads(state_path(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_state(data_dir: Path, state: dict[str, Any]) -> None:
    path = state_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")


def _json_body(resp: httpx.Response) -> Any | None:
    """The parsed JSON when the response really is JSON (an object or list), else None (e.g. an HTML maintenance page)."""
    try:
        body = resp.json()
    except ValueError:
        return None
    return body if isinstance(body, (dict, list)) and body else None


def check(
    data_dir: Path, today: date | None = None, client: httpx.Client | None = None, fixture: Path = FIXTURE,
) -> ProbeResult:
    """One GET per day. JSON: save the fixture (never overwritten) and report available. HTML: report unavailable."""
    today = today or datetime.now(timezone.utc).date()
    state = read_state(data_dir)
    if state.get("checked_on") == today.isoformat():
        available = bool(state.get("available"))
        return ProbeResult(False, available, state["checked_on"], "already checked today")

    own = client is None
    http = client or httpx.Client(timeout=30, follow_redirects=True)
    available = False
    try:
        body = _json_body(http.get(URL, headers=HEADERS))
        if body is not None:
            available = True
            if not fixture.exists():
                fixture.parent.mkdir(parents=True, exist_ok=True)
                fixture.write_text(json.dumps(body), encoding="utf-8")
    except httpx.HTTPError as exc:
        log.warning("understat check failed: %s", exc)
    finally:
        if own:
            http.close()
    # remember a once-seen availability: a later maintenance page does not hide it from the banner
    _write_state(data_dir, {"checked_on": today.isoformat(), "available": available or bool(state.get("seen_available")),
                            "seen_available": available or bool(state.get("seen_available")), "last_result": available})
    return ProbeResult(True, available, today.isoformat(), MSG_AVAILABLE if available else MSG_UNAVAILABLE)
