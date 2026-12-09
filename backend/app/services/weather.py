"""Weather at kick-off from the Open-Meteo historical (reanalysis) API: free, no key.

One request per (stadium, date range), cached as JSON in data/raw/weather/. For a match we
read the temperature and wind in the kick-off hour and the rain over the two hours that
follow (Open-Meteo's hourly precipitation is the sum of the PRECEDING hour, so the values
stamped t+1 and t+2 cover the first two hours of play).

These are observed conditions, not forecasts, so a model using them is slightly optimistic
compared with using a forecast at prediction time.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from app.core.config import settings

log = logging.getLogger(__name__)

URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = "temperature_2m,precipitation,wind_speed_10m"
UK = ZoneInfo("Europe/London")
DEFAULT_KICKOFF = time(15, 0)  # UK local time, assumed when the real kick-off is unknown


class WeatherError(RuntimeError):
    """Open-Meteo could not be reached or returned an unusable response."""


@dataclass(frozen=True)
class Weather:
    temperature_c: float
    rain_mm: float
    wind_kmh: float


def cache_dir() -> Path:
    return settings.DATA_DIR / "raw" / "weather"


def kickoff_instant(day: date, kickoff_utc: datetime | None) -> tuple[datetime, bool]:
    """(kick-off as a UTC datetime, assumed?). Missing times default to 15:00 UK local."""
    if kickoff_utc is not None:
        k = kickoff_utc if kickoff_utc.tzinfo else kickoff_utc.replace(tzinfo=timezone.utc)
        return k.astimezone(timezone.utc), False
    local = datetime.combine(day, DEFAULT_KICKOFF, tzinfo=UK)
    return local.astimezone(timezone.utc), True


def fetch_hourly(
    lat: float, lon: float, start: date, end: date, *, client: httpx.Client | None = None,
    directory: Path | None = None,
) -> dict[str, list]:
    """Hourly UTC series for a stadium and date range: keys time, temperature_2m, precipitation, wind_speed_10m."""
    params = {
        "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "start_date": start.isoformat(),
        "end_date": end.isoformat(), "hourly": HOURLY, "timezone": "UTC",
    }
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]
    path = (directory or cache_dir()) / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    http = client or httpx.Client(timeout=60)
    try:
        resp = http.get(URL, params=params)
    except httpx.HTTPError as exc:
        raise WeatherError(f"could not reach Open-Meteo: {exc}") from exc
    finally:
        if client is None:
            http.close()
    if resp.status_code != 200:
        raise WeatherError(f"Open-Meteo returned {resp.status_code}: {resp.text[:200]}")
    hourly = resp.json().get("hourly")
    if not hourly or "time" not in hourly:
        raise WeatherError("Open-Meteo response had no hourly data")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hourly), encoding="utf-8")
    return hourly


def weather_at(hourly: dict[str, list], kickoff: datetime) -> Weather | None:
    """Weather for a kick-off from an hourly series, or None if any needed hour is missing."""
    hour = kickoff.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    index = {t: i for i, t in enumerate(hourly["time"])}

    def at(offset: int, name: str) -> float | None:
        i = index.get((hour + timedelta(hours=offset)).strftime("%Y-%m-%dT%H:%M"))
        return None if i is None else hourly[name][i]

    temp, wind = at(0, "temperature_2m"), at(0, "wind_speed_10m")
    rain = [at(1, "precipitation"), at(2, "precipitation")]
    if temp is None or wind is None or any(r is None for r in rain):
        return None
    return Weather(float(temp), float(sum(rain)), float(wind))
