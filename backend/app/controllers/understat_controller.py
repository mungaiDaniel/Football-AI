"""Whether Understat's xG endpoint has been seen working (for the Backtest page banner)."""

from __future__ import annotations

from typing import Any

from app.core.config import settings
from app.services import understat_probe


def status() -> dict[str, Any]:
    """The remembered result of the daily check. Makes no request."""
    state = understat_probe.read_state(settings.DATA_DIR)
    return {"available": bool(state.get("seen_available")), "checked_on": state.get("checked_on")}
