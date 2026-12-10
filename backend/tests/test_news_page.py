"""The News page: live Guardian fetch, injuries per club, headlines per club.

Injuries use the recorded FPL response (fixtures/fpl_bootstrap_sample.json); articles use the
recorded Guardian articles (fixtures/guardian_tagged_recorded.json: a real live blog, match
report and ordinary article). No live calls are made.
"""

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.controllers import availability_controller as ac
from app.controllers import news_controller as nc
from app.core.database import get_db
from app.core.errors import NotFoundError
from app.main import app
from app.models import AvailabilitySnapshot, Player
from app.services import guardian_api as g
from tests.test_availability import T0, clean, element, feed, team_named  # noqa: F401 (clean is a fixture)

RECORDED = json.loads((Path(__file__).parent / "fixtures" / "guardian_tagged_recorded.json").read_text(encoding="utf-8"))["articles"]
TODAY = date(2026, 12, 10)
NOW = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def body(articles: list[dict]) -> dict:
    return {"response": {"status": "ok", "total": len(articles), "pages": 1, "currentPage": 1, "results": articles}}


# ------------------------------------------------------------------ the live fetch


def test_live_fetch_asks_for_the_last_seven_days_once_per_club_and_rewrites_its_cache(tmp_path: Path) -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(dict(request.url.params))
        return httpx.Response(200, headers={"x-ratelimit-remaining-day": "480"}, json=body(list(RECORDED.values())))

    client = g.GuardianClient("k", directory=tmp_path, http=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None)
    assert g.refresh_live(client, ["Arsenal", "Chelsea", "Liverpool"], TODAY) == 3 and len(calls) == 3
    assert (calls[0]["from-date"], calls[0]["to-date"]) == ("2026-12-03", "2026-12-10")
    assert calls[0]["show-tags"] == "tone" and calls[0]["tag"] == "football/arsenal" and calls[0]["section"] == "football"
    assert (tmp_path / "football_arsenal" / "live" / "page-1.json").exists()
    g.refresh_live(client, ["Arsenal"], TODAY)  # a later run fetches again (the week keeps moving) ...
    assert len(calls) == 4
    assert not (tmp_path / "football_arsenal" / "live" / "done.json").exists()  # ... and is never marked done
    assert client.remaining_today == 480


def test_live_blogs_and_match_reports_are_left_out_of_the_headlines(tmp_path: Path) -> None:
    folder = tmp_path / "football_arsenal" / "live"
    folder.mkdir(parents=True)
    (folder / "page-1.json").write_text(json.dumps(body(list(RECORDED.values()))["response"]), encoding="utf-8")
    shown = g.latest_articles("football/arsenal", 10, tmp_path, now=datetime(2026, 12, 31, tzinfo=timezone.utc))
    titles = {a["title"] for a in shown}
    assert RECORDED["other"]["webTitle"] in titles
    assert RECORDED["liveblog"]["webTitle"] not in titles and RECORDED["matchreport"]["webTitle"] not in titles
    assert g.is_excluded(RECORDED["liveblog"]) and g.is_excluded(RECORDED["matchreport"]) and not g.is_excluded(RECORDED["other"])
    # an older cache layout has no tags: a live blog is still caught by its type
    assert g.is_excluded({"type": "liveblog"}) and not g.is_excluded({"type": "article"})


def test_the_historical_crawl_leaves_room_for_the_live_fetch() -> None:
    assert g.DAILY_RESERVE >= 25 and g.LIVE_DAYS == 7


# ------------------------------------------------------------------ injuries


def test_status_changed_at_ignores_the_baseline_and_finds_the_start_of_the_current_status() -> None:
    def snap(hours: int, status: str) -> AvailabilitySnapshot:
        return AvailabilitySnapshot(taken_at=T0 + timedelta(hours=hours), status=status)

    assert nc.status_changed_at([snap(0, "i")]) is None  # first snapshot: tracking began, not a change
    assert nc.status_changed_at([snap(0, "i"), snap(24, "i")]) is None  # a news edit is not a status change
    assert nc.status_changed_at([snap(0, "a"), snap(24, "d"), snap(48, "d")]) == T0 + timedelta(hours=24)
    assert nc.status_changed_at([snap(0, "i"), snap(24, "a"), snap(48, "i")]) == T0 + timedelta(hours=48)


def test_injuries_lists_every_current_club_and_highlights_status_changes_in_the_last_48_hours(clean: Session) -> None:
    ac.take_snapshot(clean, feed(), now=lambda: T0)  # baseline: nobody counts as changed
    later = feed()
    saka = element(later, "Saka")
    saka["status"], saka["chance_of_playing_this_round"], saka["news"] = "d", 50, "Back in training - 50% chance"
    ac.take_snapshot(clean, later, now=lambda: T0 + timedelta(days=1))  # Saka: injured -> doubtful, 1 day later
    clean.flush()

    out = nc.injuries(clean, now=T0 + timedelta(days=2))  # 24 hours after the change
    arsenal = next(c for c in out["clubs"] if c["team"] == "Arsenal")
    saka_row = next(p for p in arsenal["players"] if p["name"] == "Bukayo Saka")
    assert saka_row["status"] == "d" and saka_row["chance_this_round"] == 50 and saka_row["news"].startswith("Back in training")
    assert saka_row["recently_changed"] is True and saka_row["status_changed_at"] == T0 + timedelta(days=1)
    others = [p for c in out["clubs"] for p in c["players"] if p["name"] != "Bukayo Saka"]
    assert others and not any(p["recently_changed"] for p in others)  # baseline rows are never highlighted
    assert out["highlight_hours"] == 48 and len(out["clubs"]) == 20 and out["as_of"] == T0 + timedelta(days=1)

    stale = nc.injuries(clean, now=T0 + timedelta(days=4))  # 72 hours later: no longer highlighted
    assert not any(p["recently_changed"] for c in stale["clubs"] for p in c["players"])
    # injured before doubtful before suspended within a club
    order = [p["status"] for c in out["clubs"] for p in c["players"] if c["team"] == "Arsenal"]
    assert order == sorted(order, key="ids".index if False else ["i", "d", "s"].index)


def test_only_injured_doubtful_and_suspended_players_are_listed(clean: Session) -> None:
    ac.take_snapshot(clean, feed(), now=lambda: T0)
    shown = {p["name"] for c in nc.injuries(clean)["clubs"] for p in c["players"]}
    available = clean.scalars(select(Player).join(AvailabilitySnapshot, AvailabilitySnapshot.player_id == Player.id)
                              .where(AvailabilitySnapshot.status == "a")).all()
    assert not shown & {p.name for p in available}


# ------------------------------------------------------------------ headlines + API


def fake_latest(tag: str, n: int) -> list[dict]:
    base = {"football/arsenal": 0, "football/chelsea": 1}.get(tag, 5)
    return [{"title": f"{tag} story {i}", "url": f"https://www.theguardian.com/{tag}/{i}",
             "published": NOW - timedelta(days=base, hours=i)} for i in range(n)]


def test_headlines_merge_every_club_newest_first_and_can_be_filtered(clean: Session) -> None:
    out = nc.headlines(clean, per_club=2, latest=fake_latest, fetched=lambda: NOW)
    times = [a["published"] for a in out["articles"]]
    assert times == sorted(times, reverse=True) and out["latest_fetch"] == NOW
    assert {a["team"] for a in out["articles"]} >= {"Arsenal", "Chelsea"}
    assert all(a["url"].startswith("https://www.theguardian.com/") for a in out["articles"])
    arsenal = team_named(clean, "Arsenal")
    only = nc.headlines(clean, team_id=arsenal.id, per_club=3, latest=fake_latest, fetched=lambda: None)
    assert [a["team"] for a in only["articles"]] == ["Arsenal"] * 3 and only["latest_fetch"] is None
    with pytest.raises(NotFoundError):
        nc.headlines(clean, team_id=-1, latest=fake_latest)


@pytest.fixture
def client(clean: Session):
    app.dependency_overrides[get_db] = lambda: clean
    yield TestClient(app)
    app.dependency_overrides.pop(get_db, None)


def test_news_api_endpoints(client: TestClient, clean: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    ac.take_snapshot(clean, feed(), now=lambda: T0)
    clean.flush()
    r = client.get("/api/news/injuries")
    assert r.status_code == 200
    body_ = r.json()
    assert set(body_) == {"as_of", "highlight_hours", "clubs", "snapshot"} and len(body_["clubs"]) == 20
    player = next(p for c in body_["clubs"] for p in c["players"])
    assert {"name", "status", "status_label", "chance_this_round", "news", "last_change_at", "recently_changed"} <= set(player)

    monkeypatch.setattr(nc.guardian_api, "latest_articles", fake_latest)
    monkeypatch.setattr(nc, "_latest_fetch", lambda directory=None: NOW)
    h = client.get("/api/news/headlines", params={"per_club": 2})
    assert h.status_code == 200 and len(h.json()["articles"]) == 40
    arsenal = team_named(clean, "Arsenal")
    one = client.get("/api/news/headlines", params={"team_id": arsenal.id})
    assert one.status_code == 200 and {a["team"] for a in one.json()["articles"]} == {"Arsenal"}
    assert client.get("/api/news/headlines", params={"team_id": -5}).status_code == 404


# ------------------------------------------------------------------ FPL snapshot failure warning


def test_a_failed_fpl_snapshot_is_remembered_with_the_date_of_the_last_success(clean: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.models import AppSetting
    from app.services import fpl_api

    clean.execute(AppSetting.__table__.delete().where(AppSetting.key == ac.SNAPSHOT_KEY))
    assert ac.snapshot_status(clean)["ok"] is True and ac.snapshot_status(clean)["last_success"] is None  # nothing recorded

    monkeypatch.setattr(fpl_api, "fetch_bootstrap", lambda **kw: feed())
    ac.run_snapshot(clean)
    good = ac.snapshot_status(clean)
    assert good["ok"] and good["last_success"] is not None

    def broken(**kw):
        raise fpl_api.FplApiError("could not reach FPL: [SSL: CERTIFICATE_VERIFY_FAILED]")

    monkeypatch.setattr(fpl_api, "fetch_bootstrap", broken)
    with pytest.raises(fpl_api.FplApiError):
        ac.run_snapshot(clean)
    bad = ac.snapshot_status(clean)
    assert bad["ok"] is False and "CERTIFICATE_VERIFY_FAILED" in bad["error"]
    assert bad["last_success"] == good["last_success"]  # the failure keeps the date of the last good run
    out = nc.injuries(clean)["snapshot"]
    assert out["ok"] is False and out["last_success"] == good["last_success"]

    monkeypatch.setattr(fpl_api, "fetch_bootstrap", lambda **kw: feed())
    ac.run_snapshot(clean)
    assert ac.snapshot_status(clean)["ok"] is True  # recovers on the next good run


def test_the_snapshot_script_prints_a_stale_data_warning(clean: Session, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    from scripts import snapshot_availability as script
    from app.services import fpl_api

    def broken(**kw):
        raise fpl_api.FplApiError("could not reach FPL: boom")

    monkeypatch.setattr(fpl_api, "fetch_bootstrap", broken)
    monkeypatch.setattr(script, "SessionLocal", lambda: clean)
    monkeypatch.setattr(clean, "close", lambda: None)
    assert script.run() is False
    printed = capsys.readouterr().out
    assert "FAILED" in printed and "STALE" in printed and "Last successful FPL snapshot" in printed
