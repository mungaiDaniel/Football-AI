"""The daily Understat availability check: one request a day, JSON -> fixture saved, HTML -> nothing else."""

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.controllers import understat_controller
from app.main import app
from app.services import understat_probe as up

MAINTENANCE = "<!DOCTYPE html><html><head><title>Understat.com</title></head><body>We will come back soon</body></html>"
DAY1, DAY2 = date(2026, 12, 10), date(2026, 12, 11)


def client(body: str, content_type: str, calls: list) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=body.encode(), headers={"content-type": content_type})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_html_maintenance_page_is_logged_as_unavailable_and_nothing_is_saved(tmp_path: Path) -> None:
    calls: list = []
    fixture = tmp_path / "fx" / "understat_league_2024.json"
    r = up.check(tmp_path, DAY1, client(MAINTENANCE, "text/html", calls), fixture)
    assert (r.checked, r.available, r.message) == (True, False, "Understat still unavailable")
    assert not fixture.exists() and len(calls) == 1
    req = calls[0]
    assert str(req.url) == "https://understat.com/getLeagueData/EPL/2024"
    assert req.headers["x-requested-with"] == "XMLHttpRequest" and req.headers["accept"] == "application/json"
    assert req.headers["referer"] == "https://understat.com/league/EPL/2024" and req.headers["user-agent"].startswith("Mozilla/5.0")


def test_json_response_saves_the_fixture_once_and_reports_available(tmp_path: Path) -> None:
    payload = {"teams": {"1": {"id": "1"}}, "players": [], "dates": [{"id": "1", "xG": {"h": "1.2", "a": "0.4"}}]}
    fixture = tmp_path / "understat_league_2024.json"
    r = up.check(tmp_path, DAY1, client(json.dumps(payload), "application/json", []), fixture)
    assert (r.checked, r.available, r.message) == (True, True, "UNDERSTAT AVAILABLE - ready for xG rewrite")
    assert json.loads(fixture.read_text(encoding="utf-8")) == payload
    up.check(tmp_path, DAY2, client(json.dumps({"other": 1}), "application/json", []), fixture)
    assert json.loads(fixture.read_text(encoding="utf-8")) == payload  # a recorded fixture is never overwritten


def test_never_more_than_one_request_per_day_even_after_a_failure(tmp_path: Path) -> None:
    calls: list = []
    fixture = tmp_path / "f.json"
    http = client(MAINTENANCE, "text/html", calls)
    up.check(tmp_path, DAY1, http, fixture)
    again = up.check(tmp_path, DAY1, http, fixture)
    assert again.checked is False and len(calls) == 1
    up.check(tmp_path, DAY2, http, fixture)
    assert len(calls) == 2

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    failing = tmp_path / "other"
    up.check(failing, DAY1, httpx.Client(transport=httpx.MockTransport(broken)), fixture)  # a failed attempt counts too
    assert up.check(failing, DAY1, http, fixture).checked is False and len(calls) == 2


def test_empty_json_and_json_scalars_do_not_count_as_available(tmp_path: Path) -> None:
    for body in ("{}", "[]", "null", "12"):
        assert up.check(tmp_path / body, DAY1, client(body, "application/json", []), tmp_path / "f.json").available is False


def test_status_endpoint_reads_the_remembered_answer_without_any_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(understat_controller.settings, "DATA_DIR", tmp_path)
    c = TestClient(app)
    assert c.get("/api/understat/status").json() == {"available": False, "checked_on": None}
    up.check(tmp_path, DAY1, client('{"dates": [1]}', "application/json", []), tmp_path / "f.json")
    assert c.get("/api/understat/status").json() == {"available": True, "checked_on": "2026-12-10"}
    up.check(tmp_path, DAY2, client(MAINTENANCE, "text/html", []), tmp_path / "f.json")  # a later outage keeps the banner
    assert c.get("/api/understat/status").json()["available"] is True
